"""ImageReward v1.0 scorer for AI-generated image quality and artifact detection.

Native PyTorch / Transformers / timm loader for ``zai-org/ImageReward``
(``ImageReward.pt``) requiring no legacy ``image-reward`` or ``fairscale``
packages.  Uses a BLIP ViT-L/16 vision encoder fused via cross-attention into a
12-layer BERT multimodal encoder and 5-layer MLP reward head.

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

_HF_REPO_ID = "zai-org/ImageReward"
_HF_FILENAME = "ImageReward.pt"
_TOKENIZER_ID = "bert-base-uncased"
_INFERENCE_BATCH_SIZE = 16

# Pre-computed normalization constants from the official ImageReward v1.0 release.
_REWARD_MEAN = 0.16717362830052426
_REWARD_STD = 1.0333394966054072

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _build_imagereward_modules() -> tuple[Any, Any, Any]:
    """Instantiate ``(visual_encoder, text_encoder, mlp)`` matching ``ImageReward.pt``."""
    from takeout_rater.scoring.scorers.base import ml_import_lock

    with ml_import_lock():
        import timm
        import torch.nn as nn
        from transformers import BlipTextConfig, BlipTextModel

    visual_encoder = timm.create_model(
        "vit_large_patch16_224",
        pretrained=False,
        num_classes=0,
    )
    text_cfg = BlipTextConfig(
        vocab_size=30524,
        hidden_size=768,
        encoder_hidden_size=1024,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512,
        layer_norm_eps=1e-12,
    )
    text_encoder = BlipTextModel(text_cfg, add_pooling_layer=True)
    mlp = nn.Sequential(
        nn.Linear(768, 1024),
        nn.Dropout(0.2),
        nn.Linear(1024, 128),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.Dropout(0.1),
        nn.Linear(64, 16),
        nn.Linear(16, 1),
    )
    return visual_encoder, text_encoder, mlp


def _load_imagereward_weights(
    visual_encoder: Any,
    text_encoder: Any,
    mlp: Any,
    state_dict: dict[str, Any],
) -> None:
    """Load ``ImageReward.pt`` weights into the three sub-modules and validate coverage."""
    vis_sd = {
        k[len("blip.visual_encoder.") :]: v
        for k, v in state_dict.items()
        if k.startswith("blip.visual_encoder.")
    }
    txt_sd = {
        k[len("blip.text_encoder.") :]: v
        for k, v in state_dict.items()
        if k.startswith("blip.text_encoder.")
    }
    mlp_sd = {
        k[len("mlp.layers.") :]: v for k, v in state_dict.items() if k.startswith("mlp.layers.")
    }
    if not vis_sd or not txt_sd or not mlp_sd:
        raise RuntimeError(
            "ImageReward checkpoint is missing expected blip.visual_encoder / "
            "blip.text_encoder / mlp.layers keys."
        )

    visual_encoder.load_state_dict(vis_sd, strict=True)
    missing_txt, _unexpected_txt = text_encoder.load_state_dict(txt_sd, strict=False)
    # Only non-essential buffers (e.g. position_ids) or pooler may differ across versions.
    critical_missing = [
        k for k in missing_txt if not k.endswith("position_ids") and not k.startswith("pooler.")
    ]
    if critical_missing:
        raise RuntimeError(
            f"ImageReward text encoder missing critical weights: {critical_missing[:5]}"
        )
    mlp.load_state_dict(mlp_sd, strict=True)


class ImageRewardScorer(BaseScorer):
    """Scores AI-generated images with ImageReward v1.0 (BLIP ViT-L/16 + cross-attention)."""

    requires_prompt: bool = True
    uses_shared_decode: bool = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        self._visual: Any = None
        self._text: Any = None
        self._mlp: Any = None
        self._tokenizer: Any = None
        self._enc_token_id: int = 30523
        self._preprocess: Any = None
        self._device: Any = None
        self._use_fp16: bool = False

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="imagereward",
            display_name="ImageReward (AI Artifacts & Quality)",
            description=(
                "Human preference reward model trained specifically on AI-generated "
                "images to penalise typical diffusion defects such as distorted hands, "
                "broken anatomy, melted faces, and prompt mismatch. Automatically uses "
                "each image's embedded PNGInfo/EXIF prompt, or falls back to its "
                "Florence-2 caption (images with neither are skipped)."
            ),
            technical_description=(
                "ImageReward v1.0 (zai-org/ImageReward): BLIP ViT-L/16 visual encoder "
                "fused with a 12-layer cross-attention BERT encoder and MLP reward head, "
                "normalised to zero-mean unit-variance (~-2.5 to +2.5; higher is better)."
            ),
            version="1.0",
            default_variant_id="v1_0",
            variants=(
                VariantSpec(
                    variant_id="v1_0",
                    display_name="ImageReward v1.0 (BLIP ViT-L/16)",
                    description=(
                        "Downloads ImageReward.pt (~1.8 GB) from Hugging Face on first "
                        "run and runs batched FP16 inference on CUDA."
                    ),
                    metrics=(
                        MetricSpec(
                            key="imagereward",
                            display_name="ImageReward",
                            description=(
                                "Normalised human preference & fidelity score "
                                "(typical range -2.5 to +2.5; higher is better)."
                            ),
                            higher_is_better=True,
                            min_value=-3.0,
                            max_value=3.0,
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        return 2600

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when torch, torchvision, timm, transformers, and hf_hub are installed."""
        modules = ("PIL", "huggingface_hub", "timm", "torch", "torchvision", "transformers")
        try:
            return all(importlib.util.find_spec(m) is not None for m in modules)
        except (ImportError, ValueError):
            return False

    def _ensure_loaded(self) -> None:
        if self._visual is not None:
            return
        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import torch
            from huggingface_hub import hf_hub_download
            from torchvision import transforms
            from torchvision.transforms import InterpolationMode
            from transformers import AutoTokenizer

        from takeout_rater.config import get_performance_settings

        perf = get_performance_settings()
        use_cuda = torch.cuda.is_available()
        self._use_fp16 = bool(perf.get("clip_fp16", True)) and use_cuda
        self._device = torch.device("cuda" if use_cuda else "cpu")

        ckpt_path = hf_hub_download(repo_id=_HF_REPO_ID, filename=_HF_FILENAME)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        visual, text, mlp = _build_imagereward_modules()
        _load_imagereward_weights(visual, text, mlp, state_dict)

        visual.to(self._device).eval()
        text.to(self._device).eval()
        mlp.to(self._device).eval()

        tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_ID)
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        tokenizer.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
        self._enc_token_id = int(tokenizer.convert_tokens_to_ids("[ENC]"))

        self._visual = visual
        self._text = text
        self._mlp = mlp
        self._tokenizer = tokenizer
        self._preprocess = transforms.Compose(
            [
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(_CLIP_MEAN, _CLIP_STD),
            ]
        )

    def close(self) -> None:
        """Release the loaded sub-modules and free cached CUDA memory."""
        if self._visual is not None:
            on_cuda = self._device is not None and self._device.type == "cuda"
            self._visual = None
            self._text = None
            self._mlp = None
            self._tokenizer = None
            self._preprocess = None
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

        batch_img = torch.stack(tensors).to(device=self._device)
        tok = self._tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device=self._device)
        input_ids[:, 0] = self._enc_token_id
        attention_mask = tok["attention_mask"].to(device=self._device)

        with torch.inference_mode():
            if self._use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    img_embeds = self._visual.forward_features(batch_img)
                    img_atts = torch.ones(
                        img_embeds.size()[:-1], dtype=torch.long, device=self._device
                    )
                    text_out = self._text(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        encoder_hidden_states=img_embeds,
                        encoder_attention_mask=img_atts,
                        return_dict=True,
                    )
            else:
                img_embeds = self._visual.forward_features(batch_img)
                img_atts = torch.ones(img_embeds.size()[:-1], dtype=torch.long, device=self._device)
                text_out = self._text(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    encoder_hidden_states=img_embeds,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )

            pooled = text_out.last_hidden_state[:, 0, :].float()
            raw_rewards = self._mlp(pooled).reshape(-1)
            scores = (raw_rewards - _REWARD_MEAN) / _REWARD_STD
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
                    _logger.warning("ImageReward failed to open %s: %s", path, exc)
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
                    out.append({"imagereward": round(scores[si], 4)})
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
