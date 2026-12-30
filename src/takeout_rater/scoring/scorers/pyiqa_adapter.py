"""pyiqa adapter: multi-metric IQA via the IQA-PyTorch library.

This adapter wraps the ``pyiqa`` library (IQA-PyTorch, Chaofeng Chen et al.)
to expose three state-of-the-art no-reference image quality metrics in a
single scorer:

- **MUSIQ** (Multi-Scale Image Quality Transformer, Google 2021): A Vision
  Transformer fine-tuned on multiple IQA datasets (AVA, KonIQ, SPAQ).
  Processes images at native resolution without resizing; ~100 MB weights.

- **TOPIQ** (Top-down Perceptual IQA, 2024): State-of-the-art NR-IQA using
  semantic-aware top-down attention on a CLIP-pretrained backbone.

- **NIQE** (Natural Image Quality Evaluator, 2013): Opinion-free statistical
  quality estimator.  No training data required; uses pre-fitted parameters
  from ``pyiqa``.

Each metric is available as a separate variant.  Scores are normalised to
[0, 1] (higher = better) regardless of each metric's native output range:

- MUSIQ: native [0, 100]; divided by 100.
- TOPIQ: native [0, 1]; used as-is.
- NIQE: native [0, ∞], lower = better; inverted via ``1 / (1 + score)``.

The ``pyiqa`` library manages model weight downloads to its own cache
directory (``~/.cache/pyiqa``).
"""

from __future__ import annotations

import logging
import math
import sys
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
)
from takeout_rater.scoring.shared_decode import open_rgb

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

#: pyiqa metric name for each variant.
_VARIANT_METRIC: dict[str, str] = {
    "musiq": "musiq",
    "topiq_nr": "topiq_nr",
    "niqe": "niqe",
}


def _to_higher_is_better(variant_id: str, raw: float) -> float:
    """Normalise *raw* to a [0, 1] higher-is-better scale.

    Transformations applied per variant:
    - ``musiq``: divide by 100 (native range 0–100).
    - ``topiq_nr``: no change (native range 0–1).
    - ``niqe``: invert via ``1 / (1 + raw)`` (native range 0–∞, lower = better).
    """
    if variant_id == "musiq":
        return max(0.0, min(1.0, raw / 100.0))
    if variant_id == "topiq_nr":
        return max(0.0, min(1.0, raw))
    if variant_id == "niqe":
        # NIQE ≈ 0 is best; map to [0, 1] via monotone inversion.
        return 1.0 / (1.0 + max(0.0, raw))
    return max(0.0, min(1.0, raw))


#: Default number of images to stack into a single metric call per variant.
#: Neural IQA metrics (MUSIQ, TOPIQ-NR) peak around 1.6–2.9 GiB VRAM at batch
#: size 16 on 512×512 thumbnails (vs 3.2–5.6 GiB at 32); automatic CUDA OOM
#: halving handles tighter VRAM budgets.
_VARIANT_BATCH_SIZE: dict[str, int] = {
    "musiq": 16,
    "topiq_nr": 16,
    "niqe": 32,
}

#: Fallback chunk size for any unlisted pyiqa variant.
_SCORE_BATCH_SIZE = 32

#: Number of preprocessed batches to keep ready ahead of GPU inference.
_PREFETCH_BATCHES = 2


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return ``True`` when *exc* represents a CUDA out-of-memory error."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return "out of memory" in str(exc).lower()


def _is_niqe_degenerate_input_error(exc: BaseException) -> bool:
    """Return ``True`` for known NIQE failures on degenerate (solid or tiny) images.

    pyiqa's NIQE raises ``torch.linalg.LinAlgError`` (singular covariance on
    uniform-color images) or a ``RuntimeError`` about zero-sized tensors when an
    image is smaller than NIQE's 96 px block size at 2× downscale.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        linalg_err = getattr(getattr(torch_mod, "linalg", None), "LinAlgError", None)
        if linalg_err is not None and isinstance(exc, linalg_err):
            return True
    if isinstance(exc, ValueError):
        return True
    msg = str(exc).lower()
    return "non-zero dimensions" in msg or "block_size" in msg


def _extract_values(raw_out: Any, expected_len: int) -> list[float] | None:
    """Extract *expected_len* floats from a pyiqa output, or ``None`` on mismatch."""
    if raw_out.dim() == 0:
        if expected_len == 1:
            return [float(raw_out.float().item())]
        return None
    values: list[float] = raw_out.float().reshape(-1).tolist()
    if len(values) != expected_len:
        return None
    return values


# ---------------------------------------------------------------------------
# Scorer class
# ---------------------------------------------------------------------------


class PyIQAScorer(BaseScorer):
    """Multi-metric IQA scorer backed by the IQA-PyTorch (pyiqa) library.

    Exposes MUSIQ, TOPIQ-NR, and NIQE as three variants of a single scorer.
    All output a normalised quality score in [0, 1] (higher = better).

    The active variant is selected at construction time via
    :meth:`~takeout_rater.scoring.scorers.base.BaseScorer.create`.

    Example::

        scorer = PyIQAScorer.create(variant_id="musiq")
        results = scorer.score_batch(paths)
    """

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        # Lazy-loaded state — populated by _ensure_loaded()
        self._metric: Any = None

    # ------------------------------------------------------------------
    # Class-level API
    # ------------------------------------------------------------------

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="pyiqa",
            display_name="IQA-PyTorch Metrics",
            description=(
                "A family of state-of-the-art no-reference image quality metrics. "
                "Three variants: MUSIQ (a transformer model trained on multiple quality "
                "datasets, ~100 MB), TOPIQ (semantic-aware quality via a CLIP backbone), "
                "and NIQE (a statistics-based approach that needs no training data). "
                "All scores are normalised so higher means better."
            ),
            technical_description=(
                "Collection of state-of-the-art no-reference image quality metrics "
                "from the IQA-PyTorch (pyiqa) library. Includes MUSIQ (Google, 2021), "
                "TOPIQ-NR (2024), and NIQE (2013). All scores are normalised to "
                "[0, 1] with higher values indicating better quality."
            ),
            version="1",
            variants=(
                VariantSpec(
                    variant_id="musiq",
                    display_name="MUSIQ (Google, 2021)",
                    description=(
                        "Multi-Scale Image Quality Transformer.  Vision Transformer "
                        "fine-tuned on AVA, KonIQ, and SPAQ datasets.  Processes "
                        "images at native resolution without distorting crops."
                    ),
                    metrics=(
                        MetricSpec(
                            key="iqa_quality",
                            display_name="IQA Quality",
                            description=(
                                "Normalised image quality score (0–1, higher is better). "
                                "Derived from the selected pyiqa metric variant."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="topiq_nr",
                    display_name="TOPIQ-NR (2024)",
                    description=(
                        "Top-down Perceptual IQA.  State-of-the-art no-reference "
                        "scorer using semantic-aware attention on a CLIP backbone."
                    ),
                    metrics=(
                        MetricSpec(
                            key="iqa_quality",
                            display_name="IQA Quality",
                            description=(
                                "Normalised image quality score (0–1, higher is better). "
                                "Derived from the selected pyiqa metric variant."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id="niqe",
                    display_name="NIQE (2013)",
                    description=(
                        "Natural Image Quality Evaluator.  Opinion-free statistical "
                        "quality estimator using pre-fitted multivariate Gaussian "
                        "patch statistics.  No training data required."
                    ),
                    metrics=(
                        MetricSpec(
                            key="iqa_quality",
                            display_name="IQA Quality",
                            description=(
                                "Normalised image quality score (0–1, higher is better). "
                                "Derived from the selected pyiqa metric variant."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
            ),
            default_variant_id="musiq",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        vid = variant_id or cls.spec().default_variant_id
        # Peak reserved VRAM measured on 512×512 thumbnails in FP16 at
        # _VARIANT_BATCH_SIZE (16 for musiq/topiq_nr, 32 for niqe):
        #   musiq    ~2,860 MiB
        #   topiq_nr ~1,590 MiB
        #   niqe       ~200 MiB
        return {"musiq": 2900, "topiq_nr": 1600, "niqe": 200}.get(vid, 1600)

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when ``pyiqa`` and its core dependencies are installed."""
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("PIL", "pyiqa", "torch")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Instantiate the pyiqa metric for the active variant (lazy init).

        Downloads model weights to ``~/.cache/pyiqa`` on first use via
        ``pyiqa.create_metric``.
        """
        if self._metric is not None:
            return

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import pyiqa
            import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        metric_name = _VARIANT_METRIC.get(self.variant_id, self.variant_id)
        self._metric = pyiqa.create_metric(metric_name, device=str(device))

    def close(self) -> None:
        """Release the loaded pyiqa metric and free cached CUDA memory."""
        if self._metric is not None:
            self._metric = None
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
        """Score a batch of images using the selected pyiqa metric.

        Images are processed in variant-sized chunks (:data:`_VARIANT_BATCH_SIZE`).
        Within each chunk, valid images of the same shape are stacked into a
        single ``(N, C, H, W)`` tensor and passed to the pyiqa metric in one
        call, amortising model overhead across many images.

        CPU preprocessing (PIL decode + ``to_tensor``) and GPU inference are
        **pipelined**: while the GPU processes chunk N, a background thread
        preprocesses chunk N+1 so that neither device sits idle waiting for
        the other.

        On CUDA out-of-memory errors, the failing sub-batch is cleared from
        VRAM (``torch.cuda.empty_cache()``), split in half, and retried down to
        batch size 1.  Unrecoverable inference ``RuntimeError``s (including OOM
        at batch size 1 or non-OOM CUDA errors) are logged and re-raised rather
        than silently writing ``0.0`` scores.

        If a pyiqa metric returns a scalar (metrics that only support N=1), the
        group falls back to per-image inference.  Unreadable image files
        (``OSError``, ``ValueError`` during decode) and degenerate ``niqe``
        inputs (tiny or constant-color images) default to ``0.0``.

        Args:
            image_paths: Absolute paths to image files.
            variant_id: Ignored at runtime; the active variant is set at
                construction time via :meth:`create`.

        Returns:
            List (same length as *image_paths*) of dicts with key
            ``"iqa_quality"`` → float in ``[0.0, 1.0]``.
        """
        if not image_paths:
            return []

        import torch
        from torchvision.transforms.functional import to_tensor

        self._ensure_loaded()

        chunk_size = _VARIANT_BATCH_SIZE.get(self.variant_id, _SCORE_BATCH_SIZE)
        chunks = [
            image_paths[start : start + chunk_size]
            for start in range(0, len(image_paths), chunk_size)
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
                0.0 if i in failed else None for i in range(len(chunk))
            ]
            # NIQE is statistical math that requires float32; neural metrics (MUSIQ, TOPIQ)
            # benefit from FP16 autocast on CUDA.
            use_amp = torch.cuda.is_available() and self.variant_id != "niqe" and use_fp16()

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
                        raw_out = self._metric(batch)
                    values = _extract_values(raw_out, len(indices))
                    if values is None:
                        if len(indices) == 1:
                            raise RuntimeError(
                                f"pyiqa {self.variant_id!r} returned unexpected output shape "
                                f"{tuple(raw_out.shape)} for {chunk[indices[0]]}"
                            )
                        action = "per_image"
                except (RuntimeError, ValueError) as exc:
                    if _is_cuda_oom(exc):
                        if len(indices) > 1:
                            action = "oom_split"
                        else:
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            _logger.error(
                                "pyiqa %r hit CUDA OOM on single image %s: %s",
                                self.variant_id,
                                chunk[indices[0]],
                                exc,
                            )
                            raise
                    elif self.variant_id == "niqe" and _is_niqe_degenerate_input_error(exc):
                        if len(indices) > 1:
                            action = "per_image"
                        else:
                            _logger.warning(
                                "pyiqa 'niqe' could not score degenerate image %s: %s",
                                chunk[indices[0]],
                                exc,
                            )
                            sub_scores[indices[0]] = 0.0
                            return
                    else:
                        _logger.error(
                            "pyiqa %r inference failed on %d image(s) (first: %s): %s",
                            self.variant_id,
                            len(indices),
                            chunk[indices[0]],
                            exc,
                        )
                        raise
                finally:
                    del batch, raw_out

                # Handle recovery outside the except block after dropping batch/raw_out
                # so traceback frames release CUDA allocations before retrying.
                if action == "oom_split":
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    mid = len(indices) // 2
                    _logger.warning(
                        "pyiqa %r hit CUDA OOM on batch of %d; splitting into %d + %d",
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
                            "pyiqa %r produced non-finite FP16 output on %d image(s); retrying in FP32",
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
                    if self.variant_id == "niqe":
                        _logger.warning(
                            "pyiqa 'niqe' produced non-finite score %r for %s",
                            values[0],
                            chunk[idx],
                        )
                        sub_scores[idx] = 0.0
                        return
                    raise RuntimeError(
                        f"pyiqa {self.variant_id!r} produced non-finite score "
                        f"{values[0]!r} for {chunk[idx]}"
                    )

                for j, idx in enumerate(indices):
                    sub_scores[idx] = _to_higher_is_better(self.variant_id, float(values[j]))

            # Batch images of equal size together (thumbnails differ in
            # aspect ratio, so one stack over the whole chunk would fail).
            for group in group_indices_by_shape(tensors):
                _score_group(group, amp=use_amp)

            return [{"iqa_quality": s} if s is not None else {} for s in sub_scores]

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)
