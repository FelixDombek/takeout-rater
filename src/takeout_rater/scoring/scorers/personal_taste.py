"""Personal taste scorer: how much a photo looks like your favourites.

Learns one direction in embedding space that separates the photos marked as
favourites in Google Photos (the ``favorited`` flag from the Takeout sidecars)
from the rest of the library, then ranks every photo along it.  High scores
are photos that resemble your favourites but may not be marked yet, which is
the point: it surfaces candidates you would probably like.

Uses the image embeddings already stored for search (CLIP ViT-L/14 from
indexing, or SigLIP 2 when that pass has run), so it needs no download and
fits in seconds.  See :mod:`takeout_rater.clustering.taste` for the method.

Metrics:

- ``taste`` — percentile rank 0–1 within the library (1 = most like the
  favourites).
- ``taste_z`` — the raw projection, z-scored over the library.

The fit depends on the whole library, so this is a :class:`LibraryScorer`:
re-run it after marking more favourites or indexing new photos.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from typing import Any

from takeout_rater.scoring.scorers.base import (
    LibraryScorer,
    MetricSpec,
    ScorerSpec,
    VariantSpec,
)

_logger = logging.getLogger(__name__)

#: variant_id → embedding model key (see ``db.queries.load_embedding_matrix``).
_VARIANT_MODEL_KEYS: dict[str, str] = {
    "clip_l14": "clip-vit-l-14",
    "siglip2": "siglip2-so400m-16-256",
}

_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        key="taste",
        display_name="Personal taste",
        description=(
            "How much the photo looks like the photos you marked as favourites, as a "
            "percentile (0.99 = more favourite-like than 99 % of the library)."
        ),
    ),
    MetricSpec(
        key="taste_z",
        display_name="Taste score (z)",
        description=(
            "Raw position along the learned favourites direction, in standard "
            "deviations from the library average."
        ),
        min_value=-5.0,
        max_value=5.0,
    ),
)


class PersonalTasteScorer(LibraryScorer):
    """Ridge-regression direction separating favourites from the rest."""

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        #: Fit statistics from the last :meth:`score_library` call, merged into
        #: the scoring diagnostics shown on the Scoring page.
        self.last_diagnostics: dict[str, object] = {}

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="personal_taste",
            display_name="Personal taste",
            description=(
                "Learns what your Google Photos favourites have in common and ranks every "
                "photo by how much it resembles them. Great for finding photos you would "
                "like but never starred. Needs at least 10 favourites; uses the search "
                "embeddings, so it needs no download and runs in seconds. Re-run after "
                "indexing new photos."
            ),
            technical_description=(
                "Class-balanced ridge regression (favourite vs. not) on frozen, "
                "L2-normalised image embeddings; score = projection onto the single "
                "learned direction (cf. arXiv 2612.19151, 'Is One Direction Enough?'). "
                "Ridge strength chosen by 5-fold cross-validated ROC AUC with folds made "
                "of contiguous asset-id runs to limit burst leakage."
            ),
            version="1",
            variants=(
                VariantSpec(
                    variant_id="clip_l14",
                    display_name="CLIP ViT-L/14",
                    description=(
                        "Reuses the stored CLIP embeddings from indexing (no new model "
                        "download) for a fast comparison against your favourites."
                    ),
                    primary_metric_key="taste",
                    metrics=_METRICS,
                ),
                VariantSpec(
                    variant_id="siglip2",
                    display_name="SigLIP 2",
                    description=(
                        "Reuses the stored SigLIP 2 embeddings from indexing/rescan "
                        "(no new model download) for a fast comparison against your favourites."
                    ),
                    primary_metric_key="taste",
                    metrics=_METRICS,
                ),
            ),
            default_variant_id="clip_l14",
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        return 0  # CPU only (numpy/scipy ridge regression on stored embeddings)

    @classmethod
    def is_available(cls) -> bool:
        return True  # numpy only

    @property
    def model_key(self) -> str:
        return _VARIANT_MODEL_KEYS[self.variant_id]

    def _embedding_source(self) -> tuple[str, tuple[Any, ...]]:
        if self.variant_id == "clip_l14":
            return "SELECT asset_id FROM clip_embeddings", ()
        return "SELECT asset_id FROM image_embeddings WHERE model_key = ?", (self.model_key,)

    def check_applicable(self, conn: sqlite3.Connection) -> str | None:
        from takeout_rater.clustering.taste import MIN_POSITIVES

        source_sql, params = self._embedding_source()
        row = conn.execute(
            f"SELECT COUNT(*), SUM(CASE WHEN a.favorited = 1 THEN 1 ELSE 0 END)"
            f" FROM ({source_sql}) e JOIN assets a ON a.id = e.asset_id",
            params,
        ).fetchone()
        total = int(row[0] or 0) if row else 0
        n_pos = int(row[1] or 0) if row else 0
        if total == 0:
            return None
        if n_pos < MIN_POSITIVES:
            return (
                f"Personal taste needs at least {MIN_POSITIVES} favourite photos with "
                f"embeddings; found {n_pos}. Mark favourites in Google Photos before "
                "exporting your Takeout, then re-index."
            )
        if total - n_pos == 0:
            return "Personal taste needs some photos that are not favourites."
        return None

    def pending_count(self, conn: sqlite3.Connection, *, scorer_version: str) -> int:
        source_sql, params = self._embedding_source()
        row = conn.execute(
            f"SELECT COUNT(*) FROM ({source_sql}) e"
            " WHERE NOT EXISTS ("
            "   SELECT 1 FROM asset_scores s"
            "   WHERE s.asset_id = e.asset_id AND s.scorer_id = ? AND s.variant_id = ?"
            "     AND s.metric_key = 'taste' AND s.scorer_version = ?"
            " )",
            (*params, self.spec().scorer_id, self.variant_id, scorer_version),
        ).fetchone()
        return int(row[0]) if row else 0

    def score_library(
        self,
        conn: sqlite3.Connection,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[tuple[int, dict[str, float]]] | None:
        import numpy as np

        from takeout_rater.clustering.taste import fit_taste_direction, percentile_ranks
        from takeout_rater.db.queries import load_embedding_matrix

        self.last_diagnostics = {}
        asset_ids, matrix = load_embedding_matrix(conn, self.model_key)
        if len(asset_ids) == 0:
            return []
        favourite_ids = {
            int(r[0]) for r in conn.execute("SELECT id FROM assets WHERE favorited = 1")
        }
        positive = np.fromiter(
            (int(a) in favourite_ids for a in asset_ids), dtype=bool, count=len(asset_ids)
        )
        fit = fit_taste_direction(
            matrix, positive, on_progress=on_progress, cancel_check=cancel_check
        )
        if fit is None:
            return None
        self.last_diagnostics = {
            "taste_positives": fit.n_positive,
            "taste_negatives": fit.n_negative,
            "taste_cv_auc": "n/a" if fit.cv_auc is None else f"{fit.cv_auc:.3f}",
            "taste_lambda": fit.lam,
        }
        _logger.info(
            "Personal taste (%s): %d favourites, %d others, held-out AUC %s, lambda %g",
            self.variant_id,
            fit.n_positive,
            fit.n_negative,
            self.last_diagnostics["taste_cv_auc"],
            fit.lam,
        )
        ranks = percentile_ranks(fit.scores)
        return [
            (int(aid), {"taste": float(r), "taste_z": float(z)})
            for aid, r, z in zip(asset_ids, ranks, fit.scores, strict=True)
        ]
