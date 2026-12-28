"""Simple heuristic scorer: sharpness, luminosity, contrast, and noise in one pass.

Computes four fast Pillow-only metrics from a single greyscale conversion per
image, parallelised across CPU threads:

* ``sharpness``  ("Blur/Sharpness") — edge-filter variance (0–100, higher is better)
* ``brightness`` ("Luminosity")     — mean greyscale intensity (0–100, higher is better)
* ``contrast``   ("Contrast")       — greyscale standard deviation (0–100, higher is better)
* ``noise``      ("Noise Level")    — Gaussian blur-difference RMS (0–100, lower is better)

No ML model download is needed; only Pillow is required.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    ScoringCancelled,
    VariantSpec,
    _current_cancel_check,
    check_scoring_cancelled,
)
from takeout_rater.scoring.shared_decode import open_rgb

# ---------------------------------------------------------------------------
# Algorithm constants
# ---------------------------------------------------------------------------

# Raw edge-filter variance corresponding to a "100" sharpness score.
_MAX_RAW_VAR: float = 2000.0

# Maximum possible greyscale standard deviation (binary image, 50 % each).
_MAX_CONTRAST_STD: float = 127.5

# RMS difference value that maps to a score of 100 (very noisy).
_MAX_NOISE_RMS: float = 25.0

_ZERO_METRICS: dict[str, float] = {
    "sharpness": 0.0,
    "brightness": 0.0,
    "contrast": 0.0,
    "noise": 0.0,
}


def _score_one_image(
    path: Path, cancel_check: Callable[[], bool] | None = None
) -> dict[str, float]:
    from PIL import ImageChops, ImageFilter, ImageStat

    if cancel_check is not None and cancel_check():
        raise ScoringCancelled
    try:
        gray = open_rgb(path).convert("L")

        stat_gray = ImageStat.Stat(gray)
        brightness = stat_gray.mean[0] / 255.0 * 100.0
        contrast = min(stat_gray.stddev[0] / _MAX_CONTRAST_STD, 1.0) * 100.0

        edges = gray.filter(ImageFilter.FIND_EDGES)
        raw_var: float = ImageStat.Stat(edges).var[0]
        sharpness = min(raw_var / _MAX_RAW_VAR, 1.0) * 100.0

        blurred = gray.filter(ImageFilter.GaussianBlur(radius=1))
        diff = ImageChops.difference(gray, blurred)
        rms: float = ImageStat.Stat(diff).rms[0]
        noise = min(rms / _MAX_NOISE_RMS, 1.0) * 100.0

        return {
            "sharpness": sharpness,
            "brightness": brightness,
            "contrast": contrast,
            "noise": noise,
        }
    except (OSError, ValueError):
        return dict(_ZERO_METRICS)


class SimpleScorer(BaseScorer):
    """Pillow-based heuristic scorer computing sharpness, luminosity, contrast, and noise."""

    def __init__(self, variant_id: str | None = None) -> None:
        super().__init__(variant_id)
        self._pool: ThreadPoolExecutor | None = None

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="simple",
            display_name="Simple",
            description=(
                "Four fast, Pillow-only image checks computed in one pass with no model download: "
                "blur/sharpness (how in-focus the image is), luminosity (brightness), "
                "contrast (tonal range), and noise level (graininess from low-light or high-ISO shots)."
            ),
            technical_description=(
                "Single-pass greyscale Pillow metrics (multi-threaded): "
                "(1) Blur/Sharpness — variance of FIND_EDGES filter output; "
                "(2) Luminosity — mean greyscale intensity; "
                "(3) Contrast — greyscale standard deviation; "
                "(4) Noise Level — RMS of Gaussian blur-difference (radius 1). "
                "All metrics are normalised to 0–100."
            ),
            version="1",
            variants=(
                VariantSpec(
                    variant_id="default",
                    display_name="Default",
                    description=(
                        "Computes blur/sharpness, luminosity, contrast, and noise level "
                        "together from a single greyscale pass."
                    ),
                    primary_metric_key="sharpness",
                    metrics=(
                        MetricSpec(
                            key="sharpness",
                            display_name="Blur/Sharpness",
                            description=(
                                "Edge-filter variance normalised to 0–100.  "
                                "Higher values indicate sharper, more in-focus images."
                            ),
                            min_value=0.0,
                            max_value=100.0,
                            higher_is_better=True,
                        ),
                        MetricSpec(
                            key="brightness",
                            display_name="Luminosity",
                            description=(
                                "Mean greyscale intensity normalised to 0–100.  "
                                "50 is mid-grey; higher values indicate brighter images."
                            ),
                            min_value=0.0,
                            max_value=100.0,
                            higher_is_better=True,
                        ),
                        MetricSpec(
                            key="contrast",
                            display_name="Contrast",
                            description=(
                                "Standard deviation of greyscale pixel values normalised to 0–100.  "
                                "Higher values indicate images with a wider tonal range."
                            ),
                            min_value=0.0,
                            max_value=100.0,
                            higher_is_better=True,
                        ),
                        MetricSpec(
                            key="noise",
                            display_name="Noise Level",
                            description=(
                                "RMS of the blur-difference image, normalised to 0–100.  "
                                "Lower values indicate less noise / a cleaner image."
                            ),
                            min_value=0.0,
                            max_value=100.0,
                            higher_is_better=False,
                        ),
                    ),
                ),
            ),
            default_variant_id="default",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        return 0  # CPU only (Pillow)

    @classmethod
    def is_available(cls) -> bool:
        try:
            from PIL import Image, ImageChops, ImageFilter, ImageStat  # noqa: F401

            return True
        except ImportError:
            return False

    def close(self) -> None:
        """Shut down the worker thread pool if created."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images, returning all four simple metrics per image."""
        vid = variant_id or self.variant_id
        if vid != "default":
            raise ValueError(f"Unknown SimpleScorer variant: {vid!r}")
        if not image_paths:
            return []

        check_scoring_cancelled()
        cancel_check = _current_cancel_check()

        if len(image_paths) == 1:
            return [_score_one_image(image_paths[0], cancel_check)]

        if self._pool is None:
            max_workers = max(1, min(8, os.cpu_count() or 4))
            self._pool = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="simple-score"
            )

        futures = [self._pool.submit(_score_one_image, p, cancel_check) for p in image_paths]
        results: list[dict[str, float]] = []
        try:
            for fut in futures:
                check_scoring_cancelled()
                results.append(fut.result())
        except ScoringCancelled:
            for fut in futures:
                fut.cancel()
            raise
        return results
