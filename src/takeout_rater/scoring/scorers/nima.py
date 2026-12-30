"""NIMA scorer: Neural Image Assessment (Google, 2018).

NIMA (Talebi & Milanfar, 2018, IEEE T-IP) trains a CNN to predict the
*distribution* of human aesthetic ratings over the 10-point AVA scale.  The
mean of that distribution gives an overall quality or aesthetic score in [1, 10].

This implementation delegates to the ``pyiqa`` library (IQA-PyTorch), which
ships its own pre-trained NIMA checkpoints and manages weight downloads
automatically via ``~/.cache/pyiqa``.

Four variants are available:

- ``aesthetic`` — ``nima`` (inception_resnet_v2, AVA dataset).
  Outputs a score in [1, 10]; clamped for safety.
- ``aesthetic-vgg16`` — ``nima-vgg16-ava`` (vgg16, AVA dataset).
  Same purpose as ``aesthetic`` with a different backbone; score in [1, 10].
- ``technical`` — ``nima-koniq`` (inception_resnet_v2, KonIQ-10k dataset).
  More sensitive to blur, noise, and compression artefacts.
  Outputs a score in [0, 1]; linearly rescaled to [1, 10].
- ``technical-spaq`` — ``nima-spaq`` (inception_resnet_v2, SPAQ dataset).
  Similar to ``technical`` but trained on the SPAQ in-the-wild dataset.
  Outputs a score in [1, 10].
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    VariantSpec,
    _run_pipelined_batches,
    check_scoring_cancelled,
    group_indices_by_shape,
    is_cuda_oom,
    release_cuda_cache,
)
from takeout_rater.scoring.shared_decode import open_rgb

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

#: pyiqa metric name for each scorer variant.
_VARIANT_PYIQA_METRIC: dict[str, str] = {
    "aesthetic": "nima",  # inception_resnet_v2, AVA dataset, score range [1, 10]
    "aesthetic-vgg16": "nima-vgg16-ava",  # vgg16, AVA dataset, score range [1, 10]
    "technical": "nima-koniq",  # inception_resnet_v2, KonIQ-10k dataset, score range [0, 1]
    "technical-spaq": "nima-spaq",  # inception_resnet_v2, SPAQ dataset, score range [1, 10]
}

#: Native output range (min, max) per variant.  Used to rescale to the
#: common [1, 10] display range before clamping.
#: Aesthetic variants output the expected value E[rating] over a 10-bin
#: distribution with bin labels 1–10, so their native range is [1, 10].
#: nima-koniq (technical) outputs in [0, 1] and is linearly rescaled to [1, 10].
#: nima-spaq (technical-spaq) outputs in [1, 10] (same as the aesthetic variants).
_VARIANT_NATIVE_RANGE: dict[str, tuple[float, float]] = {
    "aesthetic": (1.0, 10.0),
    "aesthetic-vgg16": (1.0, 10.0),
    "technical": (0.0, 1.0),
    "technical-spaq": (1.0, 100.0),
}

#: Number of images to forward through the metric in a single call.
_SCORE_BATCH_SIZE = 32

#: Number of preprocessed batches to keep ready ahead of GPU inference.
_PREFETCH_BATCHES = 2

#: Rating scale bounds used for clamping output.
_MIN_SCORE = 1.0
_MAX_SCORE = 10.0


# ---------------------------------------------------------------------------
# Scorer class
# ---------------------------------------------------------------------------


class NIMAScorer(BaseScorer):
    """NIMA (Neural Image Assessment) scorer — four variants.

    Predicts human aesthetic / technical quality ratings on a 1–10 scale using
    pre-trained NIMA models from the ``pyiqa`` library (IQA-PyTorch).

    Four variants are available:

    - ``aesthetic``: ``nima`` (inception_resnet_v2, AVA dataset) — predicts
      perceived aesthetic quality (composition, colour, subject matter).
      Raw output is in [1, 10]; clamped for safety.
    - ``aesthetic-vgg16``: ``nima-vgg16-ava`` (vgg16, AVA dataset) — same
      purpose as ``aesthetic`` with a VGG-16 backbone.
      Raw output is in [1, 10]; clamped for safety.
    - ``technical``: ``nima-koniq`` (inception_resnet_v2, KonIQ-10k) — more
      sensitive to blur, noise, and compression artefacts.
      Raw output is in [0, 1]; linearly rescaled to [1, 10].
    - ``technical-spaq``: ``nima-spaq`` (inception_resnet_v2, SPAQ) — similar
      to ``technical`` but trained on in-the-wild smartphone photos.
      Raw output is in [1, 10].

    All variants output a single float in [1, 10] stored under the metric
    key ``nima_score``.  A separate scorer run is required for each variant.
    Model weights are downloaded and cached by ``pyiqa`` in ``~/.cache/pyiqa``
    on first use.
    """

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        # Lazy-loaded pyiqa metric — populated by _ensure_loaded()
        self._model: Any = None

    # ------------------------------------------------------------------
    # Class-level API
    # ------------------------------------------------------------------

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="nima",
            display_name="NIMA",
            description=(
                "Neural Image Assessment (NIMA) predicts how human viewers would rate a photo "
                "on a 1–10 scale, using a neural network trained on professional photo ratings. "
                "Four variants: two aesthetic quality models (composition, lighting, colour) and "
                "two technical quality models (sharpness, noise, exposure). "
                "Requires model download on first use (managed by pyiqa)."
            ),
            technical_description=(
                "Neural Image Assessment (NIMA, Google 2018). Predicts the mean "
                "human rating of image quality on a 1–10 scale. Backed by the "
                "pyiqa library. Aesthetic variants: nima (inception_resnet_v2, AVA) and "
                "nima-vgg16-ava (vgg16, AVA) — native output [1, 10]. Technical variants: "
                "nima-koniq (inception_resnet_v2, KonIQ-10k; native output [0, 1], rescaled to "
                "[1, 10]) and nima-spaq (inception_resnet_v2, SPAQ; native output [1, 100], rescaled to [1, 10])."
            ),
            version="4",
            variants=(
                VariantSpec(
                    variant_id="aesthetic",
                    display_name="Aesthetic (AVA, inception_resnet_v2)",
                    description=(
                        "NIMA trained on the AVA dataset (inception_resnet_v2 backbone).  "
                        "Predicts perceived aesthetic quality: composition, colour harmony, "
                        "and subject interest."
                    ),
                    metrics=(
                        MetricSpec(
                            key="nima_score",
                            display_name="Score",
                            description=(
                                "Mean predicted human rating (1–10, higher is better). "
                                "Represents the expected value of the rating distribution."
                            ),
                            min_value=1.0,
                            max_value=10.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="aesthetic-vgg16",
                    display_name="Aesthetic (AVA, VGG-16)",
                    description=(
                        "NIMA trained on the AVA dataset (VGG-16 backbone).  "
                        "Same aesthetic purpose as the inception_resnet_v2 variant "
                        "with a different model architecture."
                    ),
                    metrics=(
                        MetricSpec(
                            key="nima_score",
                            display_name="Score",
                            description=(
                                "Mean predicted human rating (1–10, higher is better). "
                                "Represents the expected value of the rating distribution."
                            ),
                            min_value=1.0,
                            max_value=10.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="technical",
                    display_name="Technical (KonIQ-10k)",
                    description=(
                        "NIMA trained on the KonIQ-10k dataset.  Predicts technical "
                        "quality: sharpness, noise level, and compression artefacts.  "
                        "Native output [0, 1] is rescaled to [1, 10]."
                    ),
                    metrics=(
                        MetricSpec(
                            key="nima_score",
                            display_name="Score",
                            description=(
                                "Mean predicted human rating (1–10, higher is better). "
                                "Represents the expected value of the rating distribution."
                            ),
                            min_value=1.0,
                            max_value=10.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="technical-spaq",
                    display_name="Technical (SPAQ)",
                    description=(
                        "NIMA trained on the SPAQ dataset of in-the-wild smartphone photos.  "
                        "Predicts technical quality with a focus on real-world capture conditions."
                    ),
                    metrics=(
                        MetricSpec(
                            key="nima_score",
                            display_name="Score",
                            description=(
                                "Mean predicted human rating (1–10, higher is better). "
                                "Represents the expected value of the rating distribution."
                            ),
                            min_value=1.0,
                            max_value=10.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
            ),
            default_variant_id="aesthetic",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        # Peak VRAM measured at batch size 32 on 512×512 thumbnails in FP16:
        #   vgg16              ~1,030 MiB
        #   inception_resnet_v2  ~910 MiB
        return 1100 if (variant_id or cls.spec().default_variant_id) == "aesthetic-vgg16" else 950

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when required dependencies are installed."""
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("PIL", "pyiqa", "torch")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Instantiate the pyiqa NIMA metric for the active variant (lazy init).

        Downloads model weights to ``~/.cache/pyiqa`` on first use via
        ``pyiqa.create_metric``.
        """
        if self._model is not None:
            return

        metric_name = _VARIANT_PYIQA_METRIC.get(self.variant_id)
        if metric_name is None:
            raise ValueError(
                f"Unknown NIMA variant '{self.variant_id}'. "
                f"Expected one of: {list(_VARIANT_PYIQA_METRIC)}"
            )

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import pyiqa
            import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = pyiqa.create_metric(metric_name, device=str(device))

    def close(self) -> None:
        """Release the loaded pyiqa NIMA metric and free cached CUDA memory."""
        if self._model is not None:
            self._model = None
            release_cuda_cache()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images using NIMA via pyiqa.

        Images are processed in chunks of :data:`_SCORE_BATCH_SIZE`.  Within
        each chunk, valid images are stacked into a single tensor and passed to
        the pyiqa metric.  If the metric returns a scalar (some metrics only
        support N=1), the chunk falls back to per-image processing.

        CPU preprocessing (PIL decode + ``to_tensor``) and GPU inference are
        **pipelined**: while the GPU processes chunk N, a background thread
        preprocesses chunk N+1 so that neither device sits idle waiting for
        the other.

        A failed image (``OSError``, ``ValueError``) defaults to the minimum
        score (``1.0``).

        Args:
            image_paths: Absolute paths to image files.
            variant_id: Ignored at runtime; the active variant is set at
                construction time via :meth:`create`.

        Returns:
            List (same length as *image_paths*) of dicts with key
            ``"nima_score"`` → float in ``[1.0, 10.0]``.
        """
        if not image_paths:
            return []

        import torch
        from torchvision.transforms.functional import to_tensor

        self._ensure_loaded()

        # Some variants (e.g. nima-koniq) output scores in a range other than
        # [1, 10].  Linearly rescale raw output to [1, 10] before clamping.
        native_min, native_max = _VARIANT_NATIVE_RANGE.get(self.variant_id, (0.0, 10.0))
        native_span = native_max - native_min
        display_span = _MAX_SCORE - _MIN_SCORE

        def _rescale(raw: float) -> float:
            if native_span == 0:
                return _MIN_SCORE
            scaled = (raw - native_min) / native_span * display_span + _MIN_SCORE
            return max(_MIN_SCORE, min(_MAX_SCORE, scaled))

        chunks = [
            image_paths[start : start + _SCORE_BATCH_SIZE]
            for start in range(0, len(image_paths), _SCORE_BATCH_SIZE)
        ]

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            tensors: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                check_scoring_cancelled()
                try:
                    img = open_rgb(path)
                    tensors.append(to_tensor(img))
                except (OSError, ValueError):
                    failed.add(i)
                    tensors.append(None)
            return tensors, failed

        def _infer(
            tensors: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            from takeout_rater.scoring.scorers.trt_utils import use_fp16

            sub_scores: list[float | None] = [
                _MIN_SCORE if i in failed else None for i in range(len(chunk))
            ]
            use_amp = torch.cuda.is_available() and use_fp16()

            def _score_group(indices: list[int], *, amp: bool) -> None:
                check_scoring_cancelled()
                action: str | None = None
                values: list[float] | None = None
                batch: Any = None
                raw_out: Any = None
                try:
                    batch = torch.stack([tensors[i] for i in indices])
                    with (
                        torch.inference_mode(),
                        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp),
                    ):
                        raw_out = self._model(batch)
                    if raw_out.dim() == 0:
                        if len(indices) == 1:
                            values = [float(raw_out.float().item())]
                        else:
                            action = "per_image"
                    else:
                        extracted: list[float] = raw_out.float().reshape(-1).tolist()
                        if len(extracted) != len(indices):
                            if len(indices) == 1:
                                raise RuntimeError(
                                    f"NIMA {self.variant_id!r} returned unexpected output shape "
                                    f"{tuple(raw_out.shape)} for {chunk[indices[0]]}"
                                )
                            action = "per_image"
                        else:
                            values = extracted
                except RuntimeError as exc:
                    if is_cuda_oom(exc):
                        if len(indices) > 1:
                            action = "oom_split"
                        else:
                            release_cuda_cache()
                            _logger.error(
                                "NIMA %r hit CUDA OOM on single image %s: %s",
                                self.variant_id,
                                chunk[indices[0]],
                                exc,
                            )
                            raise
                    else:
                        _logger.error(
                            "NIMA %r inference failed on %d image(s) (first: %s): %s",
                            self.variant_id,
                            len(indices),
                            chunk[indices[0]],
                            exc,
                        )
                        raise
                finally:
                    del batch, raw_out

                if action == "oom_split":
                    release_cuda_cache()
                    mid = len(indices) // 2
                    _logger.warning(
                        "NIMA %r hit CUDA OOM on batch of %d; splitting into %d + %d",
                        self.variant_id,
                        len(indices),
                        mid,
                        len(indices) - mid,
                    )
                    _score_group(indices[:mid], amp=amp)
                    _score_group(indices[mid:], amp=amp)
                    return

                if action == "per_image":
                    for idx in indices:
                        _score_group([idx], amp=amp)
                    return

                assert values is not None
                if any(not math.isfinite(v) for v in values):
                    if amp:
                        _logger.warning(
                            "NIMA %r produced non-finite FP16 output on %d image(s); retrying in FP32",
                            self.variant_id,
                            len(indices),
                        )
                        _score_group(indices, amp=False)
                        return
                    if len(indices) > 1:
                        for idx in indices:
                            _score_group([idx], amp=False)
                        return
                    idx = indices[0]
                    raise RuntimeError(
                        f"NIMA {self.variant_id!r} produced non-finite score "
                        f"{values[0]!r} for {chunk[idx]}"
                    )

                for j, idx in enumerate(indices):
                    sub_scores[idx] = _rescale(float(values[j]))

            # Batch images of equal size together (thumbnails differ in
            # aspect ratio, so one stack over the whole chunk would fail).
            for group in group_indices_by_shape(tensors):
                _score_group(group, amp=use_amp)

            return [{"nima_score": s} if s is not None else {} for s in sub_scores]

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)
