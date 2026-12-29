"""PickScore v1 scorer for AI-generated image quality and human preference.

Uses ``yuvalkirstain/PickScore_v1`` (fine-tuned CLIP ViT-H/14 trained on the
Pick-a-Pic pairwise human preference dataset) via Hugging Face Transformers.
Scores ``(image, prompt)`` pairs using each asset's embedded generation prompt
(PNGInfo ``parameters`` / EXIF ``UserComment``) or its Florence-2 auto-caption.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    VariantSpec,
    _run_pipelined_batches,
)
from takeout_rater.scoring.shared_decode import open_rgb

_logger = logging.getLogger(__name__)

_PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
_MODEL_ID = "yuvalkirstain/PickScore_v1"
_INFERENCE_BATCH_SIZE = 16


def _extract_feature_tensor(out: Any) -> Any:
    """Extract the projected feature tensor across transformers 4.x and 5.x."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out


class PickScoreScorer(BaseScorer):
    """Scores AI-generated images with PickScore v1 (CLIP ViT-H/14)."""

    requires_prompt: bool = True
    uses_shared_decode: bool = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="pickscore",
            display_name="PickScore (AI Preference)",
            description=(
                "Rates AI-generated image quality and human preference, penalising "
                "typical generation defects, muddiness, and failed compositions. "
                "Automatically uses each image's embedded PNGInfo/EXIF prompt, or "
                "falls back to its Florence-2 caption (images with neither are skipped)."
            ),
            technical_description=(
                "PickScore v1 (yuvalkirstain/PickScore_v1): CLIP ViT-H/14 fine-tuned on "
                "the Pick-a-Pic pairwise human preference dataset. Computes logit-scaled "
                "cosine similarity between the image and its resolved prompt/caption "
                "(typical range ~15–26, higher is better)."
            ),
            version="1.0",
            default_variant_id="v1",
            variants=(
                VariantSpec(
                    variant_id="v1",
                    display_name="PickScore v1 (CLIP ViT-H/14)",
                    description=(
                        "Downloads yuvalkirstain/PickScore_v1 (~3.9 GB) on first run "
                        "and runs batched FP16 inference on CUDA."
                    ),
                    metrics=(
                        MetricSpec(
                            key="pickscore",
                            display_name="PickScore",
                            description=(
                                "Predicted human preference score (typical range 15–26; "
                                "higher indicates cleaner, more appealing generations)."
                            ),
                            higher_is_better=True,
                            min_value=0.0,
                            max_value=35.0,
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        return 2800

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when torch, transformers, and Pillow are installed (no imports)."""
        modules = ("PIL", "torch", "transformers")
        try:
            return all(importlib.util.find_spec(m) is not None for m in modules)
        except (ImportError, ValueError):
            return False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import torch
            from transformers import AutoProcessor, CLIPModel

        from takeout_rater.config import get_performance_settings

        perf = get_performance_settings()
        use_cuda = torch.cuda.is_available()
        use_fp16 = bool(perf.get("clip_fp16", True)) and use_cuda
        self._device = torch.device("cuda" if use_cuda else "cpu")
        self._dtype = torch.float16 if use_fp16 else torch.float32

        self._processor = AutoProcessor.from_pretrained(_PROCESSOR_ID)
        try:
            self._model = CLIPModel.from_pretrained(_MODEL_ID, dtype=self._dtype)
        except TypeError:
            self._model = CLIPModel.from_pretrained(_MODEL_ID, torch_dtype=self._dtype)
        self._model.to(self._device)
        self._model.eval()

    def close(self) -> None:
        """Release the loaded model and free cached CUDA memory."""
        if self._model is not None:
            on_cuda = self._device is not None and self._device.type == "cuda"
            self._model = None
            self._processor = None
            if on_cuda:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:  # noqa: SIM105
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _forward_pairs(self, images: list[Any], prompts: list[str]) -> list[float]:
        """Run batched inference with automatic CUDA OOM batch halving."""
        import torch

        try:
            return self._forward_once(images, prompts)
        except torch.cuda.OutOfMemoryError:
            if len(images) <= 1:
                raise
        torch.cuda.empty_cache()
        half = len(images) // 2
        return self._forward_pairs(images[:half], prompts[:half]) + self._forward_pairs(
            images[half:], prompts[half:]
        )

    def _forward_once(self, images: list[Any], prompts: list[str]) -> list[float]:
        import torch

        img_inputs = self._processor(images=images, return_tensors="pt")
        txt_inputs = self._processor(
            text=prompts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        pixel_values = img_inputs["pixel_values"].to(device=self._device, dtype=self._dtype)
        input_ids = txt_inputs["input_ids"].to(device=self._device)
        attention_mask = txt_inputs["attention_mask"].to(device=self._device)

        with torch.inference_mode():
            img_feats = _extract_feature_tensor(
                self._model.get_image_features(pixel_values=pixel_values)
            ).float()
            txt_feats = _extract_feature_tensor(
                self._model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            ).float()

            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = self._model.logit_scale.exp().float()
            scores = scale * (img_feats * txt_feats).sum(dim=-1)
            return [float(v) for v in scores.cpu().tolist()]

    def score_batch_with_prompts(
        self,
        image_paths: list[Path],
        prompts: list[str],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        if not image_paths:
            return []
        if len(image_paths) != len(prompts):
            raise ValueError("image_paths and prompts must have the same length.")

        self._ensure_loaded()
        prompt_by_pos: dict[int, str] = dict(enumerate(prompts))
        index_chunks = [
            list(range(i, min(i + _INFERENCE_BATCH_SIZE, len(image_paths))))
            for i in range(0, len(image_paths), _INFERENCE_BATCH_SIZE)
        ]
        path_chunks = [[image_paths[idx] for idx in idxs] for idxs in index_chunks]

        chunk_iter = iter(index_chunks)

        def _preprocess(chunk: list[Path]) -> tuple[tuple[list[Any], list[str]], set[int]]:
            idxs = next(chunk_iter)
            imgs: list[Any] = []
            valid_prompts: list[str] = []
            failed: set[int] = set()
            for local_pos, (path, global_idx) in enumerate(zip(chunk, idxs, strict=True)):
                try:
                    imgs.append(open_rgb(path))
                    valid_prompts.append(prompt_by_pos[global_idx])
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("PickScore failed to open %s: %s", path, exc)
                    failed.add(local_pos)
            return (imgs, valid_prompts), failed

        def _infer(
            preprocessed: tuple[list[Any], list[str]],
            failed: set[int],
            chunk: list[Path],
        ) -> list[dict[str, float]]:
            imgs, valid_prompts = preprocessed
            scores = self._forward_pairs(imgs, valid_prompts) if imgs else []
            out: list[dict[str, float]] = []
            si = 0
            for local_pos in range(len(chunk)):
                if local_pos in failed:
                    out.append({})
                else:
                    out.append({"pickscore": round(scores[si], 4)})
                    si += 1
            return out

        return _run_pipelined_batches(path_chunks, _preprocess, _infer)

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        return self.score_batch_with_prompts(
            image_paths, [""] * len(image_paths), variant_id=variant_id
        )
