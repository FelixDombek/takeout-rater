"""NSFW image detector scorer with multiple selectable model variants.

Variants:

- ``falconsai_vit`` (default): ``Falconsai/nsfw_image_detection`` ViT-base
  binary classifier (224x224, ~330 MB).
- ``freepik_eva02``: ``Freepik/nsfw_image_detector`` EVA-02-base classifier
  (448x448, MIT, ~350 MB) trained on both real photos and AI-generated art with
  4 severity tiers (``neutral``, ``low``, ``medium``, ``high``). Outputs a
  weighted severity ``nsfw`` score plus Freepik's cumulative ``nsfw_low``,
  ``nsfw_medium``, and ``nsfw_high`` probabilities.
- ``marqo_384``: ``Marqo/nsfw-image-detection-384`` compact ``timm`` ViT-tiny
  classifier (384x384, Apache-2.0, ~25 MB) trained on real photos, drawings,
  and AI-generated art.
- ``nudenet_640m``: NudeNet v3 YOLOv8m ONNX anatomy object detector
  (640x640, ~104 MB from ``zhangsongbo365/nudenet_onnx``) that detects exposed
  and covered intimate anatomy regions even when subjects are small in frame.

All output metrics are in ``[0, 1]`` where values close to **0** are safe and
values close to **1** indicate mature/explicit content (``higher_is_better=False``).
"""

from __future__ import annotations

import contextlib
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

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model identifiers & batch sizes
# ---------------------------------------------------------------------------

#: HuggingFace model identifier for the legacy Falconsai ViT classifier.
_HF_MODEL = "Falconsai/nsfw_image_detection"

#: HuggingFace model identifier for the Freepik EVA-02 448px 4-tier classifier.
_FREEPIK_HF_MODEL = "Freepik/nsfw_image_detector"
_FREEPIK_TIMM_BACKBONE = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"

#: HuggingFace model identifier for the compact Marqo 384px classifier.
_MARQO_TIMM_MODEL = "hf-hub:Marqo/nsfw-image-detection-384"

#: HuggingFace repository & ONNX filename for NudeNet v3 (YOLOv8m 640px).
_NUDENET_HF_REPO = "zhangsongbo365/nudenet_onnx"
_NUDENET_ONNX_FILE = "640m.onnx"
_NUDENET_TARGET_SIZE = 640

#: Official 18 NudeNet v3 class labels in output-channel order.
NUDENET_LABELS: tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED",  # 0
    "FACE_FEMALE",  # 1
    "BUTTOCKS_EXPOSED",  # 2
    "FEMALE_BREAST_EXPOSED",  # 3
    "FEMALE_GENITALIA_EXPOSED",  # 4
    "MALE_BREAST_EXPOSED",  # 5
    "ANUS_EXPOSED",  # 6
    "FEET_EXPOSED",  # 7
    "BELLY_COVERED",  # 8
    "FEET_COVERED",  # 9
    "ARMPITS_COVERED",  # 10
    "ARMPITS_EXPOSED",  # 11
    "FACE_MALE",  # 12
    "BELLY_EXPOSED",  # 13
    "MALE_GENITALIA_EXPOSED",  # 14
    "ANUS_COVERED",  # 15
    "FEMALE_BREAST_COVERED",  # 16
    "BUTTOCKS_COVERED",  # 17
)

#: Indices of explicit exposed-nudity classes in :data:`NUDENET_LABELS`.
_NUDENET_EXPLICIT_INDICES: tuple[int, ...] = (2, 3, 4, 6, 14)

#: Indices of covered intimate-anatomy (swimwear/lingerie) classes.
_NUDENET_COVERED_INDICES: tuple[int, ...] = (0, 15, 16, 17)

#: Per-variant inference chunk sizes.
_SCORE_BATCH_SIZE = 32
_FREEPIK_BATCH_SIZE = 16
_MARQO_BATCH_SIZE = 64
_NUDENET_BATCH_SIZE = 16

#: Number of preprocessed batches to keep ready ahead of GPU inference.
_PREFETCH_BATCHES = 2


# ---------------------------------------------------------------------------
# Pure helper functions (easily unit-tested without weights)
# ---------------------------------------------------------------------------


def _freepik_probs_to_metrics(probs: list[float] | tuple[float, ...]) -> dict[str, float]:
    """Convert 4-class softmax probabilities ``[neutral, low, medium, high]`` into metrics.

    Returns:
        - ``nsfw``: severity-weighted score ``(p_low + 2*p_med + 3*p_high) / 3`` in ``[0, 1]``.
        - ``nsfw_low``: cumulative ``P(low + medium + high)`` (Freepik ``low`` threshold).
        - ``nsfw_medium``: cumulative ``P(medium + high)`` (Freepik ``medium`` threshold).
        - ``nsfw_high``: ``P(high)`` (Freepik ``high`` threshold).
    """
    p_low = float(probs[1]) if len(probs) > 1 else 0.0
    p_med = float(probs[2]) if len(probs) > 2 else 0.0
    p_high = float(probs[3]) if len(probs) > 3 else 0.0
    cum_high = min(1.0, max(0.0, p_high))
    cum_med = min(1.0, max(0.0, p_med + p_high))
    cum_low = min(1.0, max(0.0, p_low + p_med + p_high))
    severity = min(1.0, max(0.0, (p_low + 2.0 * p_med + 3.0 * p_high) / 3.0))
    return {
        "nsfw": severity,
        "nsfw_low": cum_low,
        "nsfw_medium": cum_med,
        "nsfw_high": cum_high,
    }


def _letterbox_rgb(img: Any, target_size: int = _NUDENET_TARGET_SIZE) -> Any:
    """Letterbox an RGB PIL image to ``(3, target_size, target_size)`` float32 in ``[0, 1]``."""
    import numpy as np
    from PIL import Image

    w, h = img.size
    if w <= 0 or h <= 0:
        return np.zeros((3, target_size, target_size), dtype=np.float32)

    scale = min(target_size / w, target_size / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR) if (nw != w or nh != h) else img

    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _parse_nudenet_output(raw_output: Any) -> list[dict[str, float]]:
    """Extract per-image ``nsfw`` (explicit) and ``nsfw_covered`` scores from YOLOv8 output."""
    import numpy as np

    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        return [{"nsfw": 0.0, "nsfw_covered": 0.0}]

    n_channels = 4 + len(NUDENET_LABELS)
    if arr.shape[1] != n_channels and arr.shape[2] == n_channels:
        arr = np.transpose(arr, (0, 2, 1))

    if arr.shape[1] < n_channels or arr.shape[2] == 0:
        return [{"nsfw": 0.0, "nsfw_covered": 0.0} for _ in range(arr.shape[0])]

    class_scores = arr[:, 4:n_channels, :]  # (B, 18, num_anchors)
    max_per_class = class_scores.max(axis=2)  # (B, 18)

    results: list[dict[str, float]] = []
    for row in max_per_class:
        explicit = float(np.clip(row[list(_NUDENET_EXPLICIT_INDICES)].max(), 0.0, 1.0))
        covered = float(np.clip(row[list(_NUDENET_COVERED_INDICES)].max(), 0.0, 1.0))
        results.append({"nsfw": explicit, "nsfw_covered": covered})
    return results


# ---------------------------------------------------------------------------
# Scorer class
# ---------------------------------------------------------------------------


class NSFWScorer(BaseScorer):
    """NSFW image classifier / detector supporting multiple model variants.

    Predicts NSFW scores on a 0–1 scale where lower scores are safer.
    """

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        # Lazy-loaded state — populated by _ensure_loaded()
        self._pipeline: Any = None
        self._trt: Any = None
        self._torch_model: Any = None
        self._transform: Any = None
        self._device: Any = None
        self._dtype: Any = None
        self._marqo_nsfw_index: int = 0
        self._ort_session: Any = None
        self._ort_input_name: str = "images"
        self._ort_target_size: int = _NUDENET_TARGET_SIZE
        self._ort_fixed_batch1: bool = False

    # ------------------------------------------------------------------
    # Class-level API
    # ------------------------------------------------------------------

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="nsfw",
            display_name="NSFW Detector",
            description=(
                "Classifies whether a photo is safe for work or contains mature content, "
                "using neural models trained for safety detection. Scores close to 0 are safe; "
                "scores close to 1 suggest mature or explicit content. Includes Freepik EVA-02 "
                "(448px, 4 severity tiers, strongest on photos & AI art), Marqo (384px, fast), "
                "NudeNet v3 (640px anatomy detector, lowest false-negative rate on small subjects), "
                "and legacy Falconsai ViT."
            ),
            technical_description=(
                "Multi-variant NSFW image classification and nudity detection: "
                "Freepik/nsfw_image_detector (EVA-02 448px, neutral/low/medium/high), "
                "Marqo/nsfw-image-detection-384 (ViT-tiny 384px), NudeNet v3 640m "
                "(YOLOv8m ONNX 18-class anatomy detector), and Falconsai/nsfw_image_detection "
                "(ViT-base 224px). Lower is safer across all metrics."
            ),
            version="1",
            variants=(
                VariantSpec(
                    variant_id="falconsai_vit",
                    display_name="Falconsai ViT (224px)",
                    description=(
                        "Legacy ViT-base 224px binary NSFW classifier "
                        "(Falconsai/nsfw_image_detection, ~330 MB)."
                    ),
                    primary_metric_key="nsfw",
                    metrics=(
                        MetricSpec(
                            key="nsfw",
                            display_name="NSFW Score",
                            description=(
                                "Probability that the image is NSFW (0 = safe, 1 = NSFW). "
                                "Lower is better / safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="freepik_eva02",
                    display_name="Freepik EVA-02 (448px)",
                    description=(
                        "High-accuracy 448px EVA-02 classifier trained on 100k real & "
                        "AI-generated images with 4 severity levels: neutral, low, medium, high "
                        "(Freepik/nsfw_image_detector, MIT, ~350 MB)."
                    ),
                    primary_metric_key="nsfw",
                    metrics=(
                        MetricSpec(
                            key="nsfw",
                            display_name="NSFW Severity",
                            description=(
                                "Severity-weighted score from Freepik's 4 tiers "
                                "(0 = neutral, ~0.33 = low, ~0.67 = medium, 1 = high). "
                                "Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                        MetricSpec(
                            key="nsfw_low",
                            display_name="NSFW Low+",
                            description=(
                                "Cumulative probability of at least low/suggestive NSFW "
                                "(low + medium + high). Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                        MetricSpec(
                            key="nsfw_medium",
                            display_name="NSFW Medium+",
                            description=(
                                "Cumulative probability of medium/borderline or explicit NSFW "
                                "(medium + high). Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                        MetricSpec(
                            key="nsfw_high",
                            display_name="NSFW High",
                            description=(
                                "Probability of explicit (high) NSFW content. Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="marqo_384",
                    display_name="Marqo ViT-Tiny (384px)",
                    description=(
                        "Fast, compact 384px classifier trained on real photos, drawings, and "
                        "AI-generated art (Marqo/nsfw-image-detection-384, Apache-2.0, ~25 MB)."
                    ),
                    primary_metric_key="nsfw",
                    metrics=(
                        MetricSpec(
                            key="nsfw",
                            display_name="NSFW Score",
                            description=(
                                "Probability that the image is NSFW (0 = SFW, 1 = NSFW). "
                                "Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="nudenet_640m",
                    display_name="NudeNet v3 (640px)",
                    description=(
                        "YOLOv8m 640px anatomy object detector running on ONNX Runtime "
                        "(zhangsongbo365/nudenet_onnx 640m.onnx, ~104 MB). Detects exposed "
                        "nudity even when the subject is small in frame."
                    ),
                    primary_metric_key="nsfw",
                    metrics=(
                        MetricSpec(
                            key="nsfw",
                            display_name="Exposed Nudity",
                            description=(
                                "Max confidence across explicit exposed anatomy detections "
                                "(breasts, genitalia, buttocks, anus). Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                        MetricSpec(
                            key="nsfw_covered",
                            display_name="Covered / Swimwear",
                            description=(
                                "Max confidence across covered intimate anatomy detections "
                                "(swimwear, lingerie). Lower is safer."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=False,
                        ),
                    ),
                ),
            ),
            default_variant_id="falconsai_vit",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        if variant_id == "freepik_eva02":
            return 1200
        if variant_id == "marqo_384":
            return 250
        if variant_id == "nudenet_640m":
            return 600
        return 400  # falconsai_vit

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when required runtime dependencies are installed."""
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("PIL", "torch", "transformers")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Load the selected variant's model weights lazily on first call."""
        vid = self.variant_id or "falconsai_vit"
        if vid == "freepik_eva02":
            self._ensure_freepik_loaded()
        elif vid == "marqo_384":
            self._ensure_marqo_loaded()
        elif vid == "nudenet_640m":
            self._ensure_nudenet_loaded()
        else:
            self._ensure_falconsai_loaded()

    def _ensure_falconsai_loaded(self) -> None:
        if self._pipeline is not None or self._trt is not None:
            return

        from takeout_rater.config import get_model_cache_dir
        from takeout_rater.scoring.scorers.trt_utils import load_hf_classifier_trt, use_fp16

        trt = load_hf_classifier_trt(
            _HF_MODEL,
            get_model_cache_dir("onnxruntime-nsfw"),
            max_batch_size=_SCORE_BATCH_SIZE,
        )
        if trt is not None:
            self._trt = trt
            return

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import torch
            from transformers import pipeline

        use_cuda = torch.cuda.is_available()
        device = 0 if use_cuda else -1
        kwargs: dict[str, Any] = {"model": _HF_MODEL, "device": device}
        if use_cuda and use_fp16():
            kwargs["dtype"] = torch.float16
        try:
            self._pipeline = pipeline("image-classification", **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            self._pipeline = pipeline("image-classification", **kwargs)

    def _ensure_freepik_loaded(self) -> None:
        if self._torch_model is not None and self._transform is not None:
            return

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import timm
            import torch
            from timm.data.config import resolve_data_config
            from timm.data.transforms_factory import create_transform
            from transformers import AutoModelForImageClassification

        from takeout_rater.scoring.scorers.trt_utils import use_fp16

        use_cuda = torch.cuda.is_available()
        self._device = torch.device("cuda" if use_cuda else "cpu")
        if use_cuda and use_fp16():
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._dtype = torch.float32

        try:
            model = AutoModelForImageClassification.from_pretrained(
                _FREEPIK_HF_MODEL, dtype=self._dtype
            )
        except TypeError:
            model = AutoModelForImageClassification.from_pretrained(
                _FREEPIK_HF_MODEL, torch_dtype=self._dtype
            )
        model = model.to(self._device).eval()

        # Build the exact 448x448 squash transform from the model config.
        pretrained_cfg = getattr(model.config, "pretrained_cfg", None)
        if isinstance(pretrained_cfg, dict) and pretrained_cfg.get("input_size"):
            data_cfg = resolve_data_config(pretrained_cfg)
        else:
            cfg = timm.models.get_pretrained_cfg(_FREEPIK_TIMM_BACKBONE)
            data_cfg = resolve_data_config(cfg.__dict__ if cfg is not None else {})
        self._transform = create_transform(**data_cfg, is_training=False)
        self._torch_model = model

    def _ensure_marqo_loaded(self) -> None:
        if self._torch_model is not None and self._transform is not None:
            return

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import timm
            import torch
            from timm.data.config import resolve_model_data_config
            from timm.data.transforms_factory import create_transform

        from takeout_rater.scoring.scorers.trt_utils import use_fp16

        use_cuda = torch.cuda.is_available()
        self._device = torch.device("cuda" if use_cuda else "cpu")
        self._dtype = torch.float16 if (use_cuda and use_fp16()) else torch.float32

        model = timm.create_model(_MARQO_TIMM_MODEL, pretrained=True)
        model = model.to(device=self._device, dtype=self._dtype).eval()

        data_cfg = resolve_model_data_config(model)
        self._transform = create_transform(**data_cfg, is_training=False)

        label_names = (getattr(model, "pretrained_cfg", None) or {}).get("label_names") or []
        nsfw_idx = 0
        for idx, name in enumerate(label_names):
            if str(name).strip().lower() == "nsfw":
                nsfw_idx = idx
                break
        self._marqo_nsfw_index = nsfw_idx
        self._torch_model = model

    def _ensure_nudenet_loaded(self) -> None:
        if self._ort_session is not None:
            return

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            from huggingface_hub import hf_hub_download

        from takeout_rater.scoring.scorers.trt_utils import (
            _ort_log_severity_from_env,
            preload_ort_dlls,
        )

        preload_ort_dlls()
        import onnxruntime as ort

        onnx_path = hf_hub_download(repo_id=_NUDENET_HF_REPO, filename=_NUDENET_ONNX_FILE)
        sess_opts = ort.SessionOptions()
        sev = _ort_log_severity_from_env()
        if sev is not None:
            sess_opts.log_severity_level = sev

        available = ort.get_available_providers()
        providers: list[str] = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        try:
            session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        except Exception:  # noqa: BLE001
            _log.warning(
                "NudeNet CUDAExecutionProvider failed; falling back to CPUExecutionProvider"
            )
            session = ort.InferenceSession(
                onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )

        inp = session.get_inputs()[0]
        self._ort_input_name = inp.name
        shape = list(inp.shape)
        self._ort_fixed_batch1 = isinstance(shape[0], int) and shape[0] == 1
        self._ort_target_size = (
            int(shape[2]) if len(shape) >= 3 and isinstance(shape[2], int) else _NUDENET_TARGET_SIZE
        )
        self._ort_session = session

    def close(self) -> None:
        """Release all loaded model handles and free GPU memory."""
        self._trt = None
        self._pipeline = None
        self._torch_model = None
        self._transform = None
        self._ort_session = None
        with contextlib.suppress(Exception):
            import sys

            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images for NSFW content using the active variant."""
        if not image_paths:
            return []

        vid = variant_id or self.variant_id or "falconsai_vit"
        self._ensure_loaded()

        if vid == "freepik_eva02":
            return self._score_batch_freepik(image_paths)
        if vid == "marqo_384":
            return self._score_batch_marqo(image_paths)
        if vid == "nudenet_640m":
            return self._score_batch_nudenet(image_paths)
        return self._score_batch_falconsai(image_paths)

    def _score_batch_falconsai(self, image_paths: list[Path]) -> list[dict[str, float]]:
        chunks = [
            image_paths[start : start + _SCORE_BATCH_SIZE]
            for start in range(0, len(image_paths), _SCORE_BATCH_SIZE)
        ]

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            images: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                try:
                    images.append(open_rgb(path))
                except (OSError, ValueError, RuntimeError):
                    failed.add(i)
                    images.append(None)
            return images, failed

        def _infer(
            images: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            valid_imgs = [img for img in images if img is not None]
            valid_indices = [i for i, img in enumerate(images) if img is not None]
            nsfw_scores = [0.0] * len(chunk)

            if valid_imgs:
                try:
                    if self._trt is not None:
                        from takeout_rater.scoring.scorers.trt_utils import (
                            predict_hf_classifier_trt,
                        )

                        all_preds: list[list[dict[str, Any]]] = predict_hf_classifier_trt(
                            self._trt, valid_imgs
                        )
                    else:
                        all_preds = self._pipeline(valid_imgs, batch_size=_SCORE_BATCH_SIZE)
                    for j, idx in enumerate(valid_indices):
                        preds = all_preds[j]
                        nsfw_scores[idx] = next(
                            (float(p["score"]) for p in preds if p["label"].lower() == "nsfw"),
                            0.0,
                        )
                except RuntimeError:  # noqa: BLE001
                    for j, idx in enumerate(valid_indices):
                        try:
                            if self._trt is not None:
                                from takeout_rater.scoring.scorers.trt_utils import (
                                    predict_hf_classifier_trt,
                                )

                                preds = predict_hf_classifier_trt(self._trt, [valid_imgs[j]])[0]
                            else:
                                preds = self._pipeline(valid_imgs[j])
                            nsfw_scores[idx] = next(
                                (float(p["score"]) for p in preds if p["label"].lower() == "nsfw"),
                                0.0,
                            )
                        except (OSError, ValueError, RuntimeError):
                            pass

            return [{"nsfw": s} for s in nsfw_scores]

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)

    def _forward_torch_logits(self, tensors: list[Any]) -> Any:
        """Forward preprocessed image tensors with automatic OOM sub-batching."""
        import torch

        batch = torch.stack(tensors).to(device=self._device, dtype=self._dtype)
        with torch.inference_mode():
            out = self._torch_model(batch)
        logits = out.logits if hasattr(out, "logits") else out
        return logits.float().cpu()

    def _forward_torch_logits_safe(self, tensors: list[Any]) -> Any:
        """Forward tensors, halving batch size on CUDA OOM."""
        import torch

        try:
            return self._forward_torch_logits(tensors)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(tensors) <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(tensors) // 2
            left = self._forward_torch_logits_safe(tensors[:mid])
            right = self._forward_torch_logits_safe(tensors[mid:])
            return torch.cat([left, right], dim=0)

    def _score_batch_freepik(self, image_paths: list[Path]) -> list[dict[str, float]]:
        import torch

        chunks = [
            image_paths[start : start + _FREEPIK_BATCH_SIZE]
            for start in range(0, len(image_paths), _FREEPIK_BATCH_SIZE)
        ]

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            tensors: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                try:
                    tensors.append(self._transform(open_rgb(path)))
                except (OSError, ValueError, RuntimeError):
                    failed.add(i)
                    tensors.append(None)
            return tensors, failed

        def _infer(
            tensors: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            out: list[dict[str, float]] = [
                {"nsfw": 0.0, "nsfw_low": 0.0, "nsfw_medium": 0.0, "nsfw_high": 0.0} for _ in chunk
            ]
            valid_tensors = [t for t in tensors if t is not None]
            valid_indices = [i for i, t in enumerate(tensors) if t is not None]
            if not valid_tensors:
                return out

            logits = self._forward_torch_logits_safe(valid_tensors)
            probs = torch.softmax(logits, dim=-1).tolist()
            for j, idx in enumerate(valid_indices):
                out[idx] = _freepik_probs_to_metrics(probs[j])
            return out

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)

    def _score_batch_marqo(self, image_paths: list[Path]) -> list[dict[str, float]]:
        import torch

        chunks = [
            image_paths[start : start + _MARQO_BATCH_SIZE]
            for start in range(0, len(image_paths), _MARQO_BATCH_SIZE)
        ]

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            tensors: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                try:
                    tensors.append(self._transform(open_rgb(path)))
                except (OSError, ValueError, RuntimeError):
                    failed.add(i)
                    tensors.append(None)
            return tensors, failed

        def _infer(
            tensors: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            out: list[dict[str, float]] = [{"nsfw": 0.0} for _ in chunk]
            valid_tensors = [t for t in tensors if t is not None]
            valid_indices = [i for i, t in enumerate(tensors) if t is not None]
            if not valid_tensors:
                return out

            logits = self._forward_torch_logits_safe(valid_tensors)
            probs = torch.softmax(logits, dim=-1).tolist()
            nsfw_idx = self._marqo_nsfw_index
            for j, idx in enumerate(valid_indices):
                row = probs[j]
                val = float(row[nsfw_idx]) if nsfw_idx < len(row) else 0.0
                out[idx] = {"nsfw": min(1.0, max(0.0, val))}
            return out

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)

    def _score_batch_nudenet(self, image_paths: list[Path]) -> list[dict[str, float]]:
        import numpy as np

        chunks = [
            image_paths[start : start + _NUDENET_BATCH_SIZE]
            for start in range(0, len(image_paths), _NUDENET_BATCH_SIZE)
        ]
        target_size = self._ort_target_size

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            arrays: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                try:
                    arrays.append(_letterbox_rgb(open_rgb(path), target_size=target_size))
                except (OSError, ValueError, RuntimeError):
                    failed.add(i)
                    arrays.append(None)
            return arrays, failed

        def _infer(
            arrays: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            out: list[dict[str, float]] = [{"nsfw": 0.0, "nsfw_covered": 0.0} for _ in chunk]
            valid_arrays = [a for a in arrays if a is not None]
            valid_indices = [i for i, a in enumerate(arrays) if a is not None]
            if not valid_arrays:
                return out

            if self._ort_fixed_batch1:
                for arr, idx in zip(valid_arrays, valid_indices, strict=True):
                    raw = self._ort_session.run(None, {self._ort_input_name: arr[None, ...]})[0]
                    out[idx] = _parse_nudenet_output(raw)[0]
                return out

            try:
                batch = np.stack(valid_arrays, axis=0)
                raw = self._ort_session.run(None, {self._ort_input_name: batch})[0]
                parsed = _parse_nudenet_output(raw)
                for j, idx in enumerate(valid_indices):
                    out[idx] = parsed[j]
            except Exception:  # noqa: BLE001
                # Model may only accept batch=1 at runtime; switch permanently and retry.
                self._ort_fixed_batch1 = True
                for arr, idx in zip(valid_arrays, valid_indices, strict=True):
                    raw = self._ort_session.run(None, {self._ort_input_name: arr[None, ...]})[0]
                    out[idx] = _parse_nudenet_output(raw)[0]
            return out

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)
