"""HPS v2.1 (Human Preference Score v2.1) scorer for AI-generated images.

Uses ``xswu/HPSv2`` (``HPS_v2.1_compressed.pt``) loaded directly onto an
OpenCLIP ``ViT-H-14`` backbone (without downloading the redundant 4 GB base
LAION-2B weights first).  Scores ``(image, prompt)`` pairs using each asset's
embedded generation prompt (PNGInfo ``parameters`` / EXIF ``UserComment``) or
its Florence-2 auto-caption.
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

_HF_REPO_ID = "xswu/HPSv2"
_HF_FILENAME = "HPS_v2.1_compressed.pt"
_OPENCLIP_MODEL_NAME = "ViT-H-14"
_INFERENCE_BATCH_SIZE = 16


class HPSv2Scorer(BaseScorer):
    """Scores AI-generated images with HPS v2.1 (OpenCLIP ViT-H/14)."""

    requires_prompt: bool = True
    uses_shared_decode: bool = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self._use_fp16: bool = False

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="hpsv2",
            display_name="HPS v2.1 (AI Preference)",
            description=(
                "Human Preference Score v2.1 trained on HPDv2 to rate AI-generated "
                "images against human judgement, penalising generative artifacts, "
                "distortions, and weak aesthetics. Automatically uses each image's "
                "embedded PNGInfo/EXIF prompt, or falls back to its Florence-2 "
                "caption (images with neither are skipped)."
            ),
            technical_description=(
                "HPS v2.1 (xswu/HPSv2, HPS_v2.1_compressed.pt): OpenCLIP ViT-H/14 "
                "fine-tuned on the Human Preference Dataset v2. Computes L2-normalised "
                "image–prompt cosine similarity (typical range ~0.20–0.36; higher is better)."
            ),
            version="1.0",
            default_variant_id="v2_1",
            variants=(
                VariantSpec(
                    variant_id="v2_1",
                    display_name="HPS v2.1 (OpenCLIP ViT-H/14)",
                    description=(
                        "Downloads HPS_v2.1_compressed.pt (~1.9 GB) from Hugging Face "
                        "on first run and runs batched FP16 inference on CUDA."
                    ),
                    metrics=(
                        MetricSpec(
                            key="hpsv2",
                            display_name="HPS v2.1",
                            description=(
                                "Human Preference Score v2.1 cosine similarity "
                                "(typical range 0.20–0.36; higher is better)."
                            ),
                            higher_is_better=True,
                            min_value=0.0,
                            max_value=1.0,
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        # OpenCLIP ViT-H-14 in FP16 (~2.0 GiB weights + activations); loading
        # state_dict on CPU before moving to CUDA avoids a ~4 GiB FP32 spike.
        return 2800

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when torch, open_clip, huggingface_hub, and Pillow are installed."""
        modules = ("PIL", "huggingface_hub", "open_clip", "torch")
        try:
            return all(importlib.util.find_spec(m) is not None for m in modules)
        except (ImportError, ValueError):
            return False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import open_clip
            import torch
            from huggingface_hub import hf_hub_download

        from takeout_rater.config import get_performance_settings

        perf = get_performance_settings()
        use_cuda = torch.cuda.is_available()
        self._use_fp16 = bool(perf.get("clip_fp16", True)) and use_cuda
        self._device = torch.device("cuda" if use_cuda else "cpu")

        ckpt_path = hf_hub_download(repo_id=_HF_REPO_ID, filename=_HF_FILENAME)
        model, _, preprocess = open_clip.create_model_and_transforms(
            _OPENCLIP_MODEL_NAME,
            pretrained=None,
            precision="fp16" if self._use_fp16 else "fp32",
            device="cpu",
        )
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        )
        model.load_state_dict(state_dict)
        del checkpoint, state_dict
        model.to(self._device)
        model.eval()

        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(_OPENCLIP_MODEL_NAME)

    def close(self) -> None:
        """Release the loaded model and free cached CUDA memory."""
        if self._model is not None:
            on_cuda = self._device is not None and self._device.type == "cuda"
            self._model = None
            self._preprocess = None
            self._tokenizer = None
            if on_cuda:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:  # noqa: SIM105
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _forward_pairs(self, tensors: list[Any], prompts: list[str]) -> list[float]:
        """Run batched inference with automatic CUDA OOM batch halving."""
        import torch

        try:
            return self._forward_once(tensors, prompts)
        except torch.cuda.OutOfMemoryError:
            if len(tensors) <= 1:
                raise
        torch.cuda.empty_cache()
        half = len(tensors) // 2
        return self._forward_pairs(tensors[:half], prompts[:half]) + self._forward_pairs(
            tensors[half:], prompts[half:]
        )

    def _forward_once(self, tensors: list[Any], prompts: list[str]) -> list[float]:
        import torch

        batch_img = torch.stack(tensors).to(
            device=self._device,
            dtype=torch.float16 if self._use_fp16 else torch.float32,
        )
        batch_txt = self._tokenizer(prompts).to(device=self._device)

        with torch.inference_mode():
            img_feats = self._model.encode_image(batch_img).float()
            txt_feats = self._model.encode_text(batch_txt).float()
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            scores = (img_feats * txt_feats).sum(dim=-1)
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
            tensors: list[Any] = []
            valid_prompts: list[str] = []
            failed: set[int] = set()
            for local_pos, (path, global_idx) in enumerate(zip(chunk, idxs, strict=True)):
                try:
                    tensors.append(self._preprocess(open_rgb(path)))
                    valid_prompts.append(prompt_by_pos[global_idx])
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("HPSv2 failed to open %s: %s", path, exc)
                    failed.add(local_pos)
            return (tensors, valid_prompts), failed

        def _infer(
            preprocessed: tuple[list[Any], list[str]],
            failed: set[int],
            chunk: list[Path],
        ) -> list[dict[str, float]]:
            tensors, valid_prompts = preprocessed
            scores = self._forward_pairs(tensors, valid_prompts) if tensors else []
            out: list[dict[str, float]] = []
            si = 0
            for local_pos in range(len(chunk)):
                if local_pos in failed:
                    out.append({})
                else:
                    out.append({"hpsv2": round(scores[si], 4)})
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
