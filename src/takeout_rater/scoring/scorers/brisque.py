"""BRISQUE scorer: Blind/Referenceless Image Spatial Quality Evaluator.

BRISQUE (2012, Mittal et al.) computes a no-reference quality score from
local normalised luminance statistics fitted to a multivariate Gaussian model.
Lower raw BRISQUE values indicate higher perceptual quality.

The raw score (0–100, lower = better) is inverted so that the stored metric
``brisque_quality`` is in the range [0, 100] with **higher values being better**,
consistent with the other scorers in this project.

This scorer uses the ``piq`` library (``pip install piq``), which ships the
pre-fitted BRISQUE parameters so no separate model download is needed.
Pillow is required to open images.
"""

from __future__ import annotations

import logging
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

#: Raw BRISQUE scores are in [0, 100] where 0 is best.
#: We clamp at this upper bound before inverting.
_RAW_MAX: float = 100.0

#: Number of images processed per batched ``piq.brisque`` call.
_SCORE_BATCH_SIZE: int = 32

#: Batches decoded ahead on a background thread while the GPU runs BRISQUE.
_PREFETCH_BATCHES: int = 1

#: Minimum width/height (px) required by ``piq.brisque`` (its 2× downscale uses
#: 4-px bicubic reflect padding, so sides < 8 px raise IndexError/AssertionError).
_MIN_SIDE_PX: int = 8


def _invert_raw(raw: float) -> float:
    raw_clamped = max(0.0, min(_RAW_MAX, raw))
    return _RAW_MAX - raw_clamped


class BRISQUEScorer(BaseScorer):
    """BRISQUE image quality scorer — CPU-only, no ML model required.

    Scores images using the Blind/Referenceless Image Spatial Quality Evaluator
    algorithm.  The output metric ``brisque_quality`` ranges from 0 (poor) to
    100 (excellent), derived by inverting the raw BRISQUE score so that higher
    values are always better.
    """

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="brisque",
            display_name="BRISQUE Quality",
            description=(
                "Blind/Referenceless Image Spatial Quality Evaluator. Estimates perceptual image "
                "quality using a statistical model of what natural, undistorted images look like. "
                "Compression artefacts, noise, and blur are detected from local luminance "
                "statistics. Photos that match natural image statistics score higher. "
                "The algorithm parameters are pre-fitted and built in, no ML model required."
            ),
            version="1",
            variants=(
                VariantSpec(
                    variant_id="default",
                    display_name="Default",
                    description=(
                        "Standard BRISQUE with pre-fitted MVG parameters "
                        "from the piq library (no model download required)."
                    ),
                    metrics=(
                        MetricSpec(
                            key="brisque_quality",
                            display_name="BRISQUE Quality",
                            description=(
                                "Perceptual quality score (0–100, higher is better). "
                                "Derived by inverting the raw BRISQUE score so that "
                                "distortion-free images score near 100."
                            ),
                            min_value=0.0,
                            max_value=100.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
            ),
            default_variant_id="default",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        # Peak VRAM measured at batch size 32 on 512×512 thumbnails in FP32 (~1,086 MiB).
        return 1100

    @classmethod
    def is_available(cls) -> bool:
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("PIL", "piq", "torch")

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images with BRISQUE (batched on CUDA when available).

        Images are grouped by equal shape within chunks of
        :data:`_SCORE_BATCH_SIZE` and passed through
        ``piq.brisque(..., reduction="none")`` in float32 on GPU (or CPU when
        CUDA is unavailable).  CPU decoding and tensor conversion are pipelined
        ahead of inference.  If a batched call fails (e.g. a single uniform
        image triggering ``AssertionError`` inside ``piq._aggd_parameters``) or
        returns a scalar, the affected group falls back to per-image scoring so
        valid neighbours still receive accurate scores.

        Args:
            image_paths: Absolute paths to image files.
            variant_id: Ignored; only one variant exists.

        Returns:
            List (same length as *image_paths*) of dicts with key
            ``"brisque_quality"`` → float in ``[0.0, 100.0]``.
        """
        if not image_paths:
            return []

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import piq
            import torch
            from torchvision.transforms.functional import to_tensor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        non_blocking = device.type == "cuda"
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
                    tensor = to_tensor(img)
                    # BRISQUE requires non-zero pixel variance (e.g. all-black or
                    # solid-colour images always trigger an AssertionError inside
                    # piq._ggd_parameters).  Short-circuit them here so they score
                    # 0.0 without forcing the rest of the 32-image GPU batch to
                    # fall back to per-image execution.
                    if min(tensor.shape[1], tensor.shape[2]) < _MIN_SIDE_PX:
                        _logger.debug(
                            "Scorer %r skipping tiny image %s (%dx%d < %d px, score=0.0)",
                            self.spec().scorer_id,
                            path,
                            tensor.shape[2],
                            tensor.shape[1],
                            _MIN_SIDE_PX,
                        )
                        failed.add(i)
                        tensors.append(None)
                    elif float((tensor.amax() - tensor.amin()).item()) < 1e-6:
                        _logger.debug(
                            "Scorer %r skipping constant-colour image %s (score=0.0)",
                            self.spec().scorer_id,
                            path,
                        )
                        failed.add(i)
                        tensors.append(None)
                    else:
                        tensors.append(tensor)
                except (OSError, ValueError) as exc:
                    _logger.warning(
                        "Scorer %r failed on %s: %s",
                        self.spec().scorer_id,
                        path,
                        exc,
                    )
                    failed.add(i)
                    tensors.append(None)
            return tensors, failed

        def _infer(
            tensors: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            sub_scores: list[float | None] = [
                0.0 if i in failed else None for i in range(len(chunk))
            ]

            def _score_group(indices: list[int]) -> None:
                check_scoring_cancelled()
                action: str | None = None
                values: list[float] | None = None
                batch: Any = None
                raw_out: Any = None
                try:
                    batch = torch.stack([tensors[i] for i in indices]).to(
                        device, non_blocking=non_blocking
                    )
                    with torch.inference_mode():
                        if len(indices) == 1:
                            raw_out = piq.brisque(batch, data_range=1.0)
                        else:
                            raw_out = piq.brisque(batch, data_range=1.0, reduction="none")
                    if raw_out.dim() == 0:
                        if len(indices) == 1:
                            values = [float(raw_out.item())]
                        else:
                            action = "per_image"
                    else:
                        extracted: list[float] = raw_out.float().reshape(-1).tolist()
                        if len(extracted) != len(indices):
                            if len(indices) == 1:
                                raise RuntimeError(
                                    f"BRISQUE returned unexpected output shape "
                                    f"{tuple(raw_out.shape)} for {chunk[indices[0]]}"
                                )
                            action = "per_image"
                        else:
                            values = extracted
                except (AssertionError, ValueError, IndexError) as exc:
                    if len(indices) > 1:
                        action = "per_image"
                    else:
                        _logger.warning(
                            "Scorer %r failed on %s: %s",
                            self.spec().scorer_id,
                            chunk[indices[0]],
                            exc,
                        )
                        sub_scores[indices[0]] = 0.0
                        return
                except RuntimeError as exc:
                    if is_cuda_oom(exc):
                        if len(indices) > 1:
                            action = "oom_split"
                        else:
                            release_cuda_cache()
                            _logger.error(
                                "Scorer %r hit CUDA OOM on single image %s: %s",
                                self.spec().scorer_id,
                                chunk[indices[0]],
                                exc,
                            )
                            raise
                    else:
                        _logger.error(
                            "Scorer %r inference failed on %d image(s) (first: %s): %s",
                            self.spec().scorer_id,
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
                        "Scorer %r hit CUDA OOM on batch of %d; splitting into %d + %d",
                        self.spec().scorer_id,
                        len(indices),
                        mid,
                        len(indices) - mid,
                    )
                    _score_group(indices[:mid])
                    _score_group(indices[mid:])
                    return

                if action == "per_image":
                    for idx in indices:
                        _score_group([idx])
                    return

                assert values is not None
                for j, idx in enumerate(indices):
                    sub_scores[idx] = _invert_raw(float(values[j]))

            for group in group_indices_by_shape(tensors):
                _score_group(group)

            return [{"brisque_quality": s} if s is not None else {} for s in sub_scores]

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)
