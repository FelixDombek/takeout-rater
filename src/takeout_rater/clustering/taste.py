"""Personal taste model: one linear direction in embedding space.

Fits a ridge regression that separates the photos the user marked as
favourites from the rest of the library, using the image embeddings already
stored for search.  Projecting every photo onto that single direction gives a
"looks like my favourites" score.  The idea follows "Is One Direction Enough?
Visual Embedding Rankability for Image Quality Assessment" (arXiv 2612.19151),
which found a single ridge direction on frozen features about as good as a
trained head for ranking.

The fit only needs the weighted Gram matrix of the embeddings (``dim x dim``),
so 200k photos x 1152 dims takes seconds on a CPU and no GPU or download.

Classes are balanced with sample weights (favourites are typically 1-5 % of a
library).  The regularisation strength is chosen by cross-validated ROC AUC.
Folds are built from contiguous runs of asset ids (assigned round-robin), so
bursts and near-duplicates of one favourite, which are indexed next to each
other, mostly land in the same fold and do not inflate the held-out AUC.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from takeout_rater.scoring.scorers.base import ScorerNotApplicableError

#: Regularisation strengths, relative to the mean feature variance.
DEFAULT_LAMBDAS: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)

#: Cross-validation folds.
DEFAULT_FOLDS = 5

#: Contiguous chunks per fold (chunk ``i`` goes to fold ``i % folds``).
_CHUNKS_PER_FOLD = 10

#: Rows per block when accumulating Gram matrices (bounds the float64 copy).
_BLOCK_ROWS = 16_384

#: Minimum favourites needed for a meaningful fit.
MIN_POSITIVES = 10


@dataclass(frozen=True)
class TasteFit:
    """Result of :func:`fit_taste_direction`.

    Attributes:
        scores: Projection of every row onto the fitted direction, z-scored
            (mean 0, std 1 over the library).  Higher = more like the favourites.
        direction: The unit-length direction in embedding space.
        cv_auc: Held-out ROC AUC of the chosen model (0.5 = no better than
            chance, 1.0 = perfect), or ``None`` when too few favourites exist
            to cross-validate.
        lam: The chosen relative regularisation strength.
        n_positive: Number of favourites used.
        n_negative: Number of other photos used.
    """

    scores: np.ndarray
    direction: np.ndarray
    cv_auc: float | None
    lam: float
    n_positive: int
    n_negative: int


@dataclass
class _Moments:
    """Weighted sufficient statistics for ridge regression."""

    gram: np.ndarray  # sum w x x^T
    xsum: np.ndarray  # sum w x
    xy: np.ndarray  # sum w y x
    wsum: float  # sum w
    ysum: float  # sum w y

    def __sub__(self, other: _Moments) -> _Moments:
        return _Moments(
            self.gram - other.gram,
            self.xsum - other.xsum,
            self.xy - other.xy,
            self.wsum - other.wsum,
            self.ysum - other.ysum,
        )


def _moments(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> _Moments:
    dim = x.shape[1]
    gram = np.zeros((dim, dim), dtype=np.float64)
    xsum = np.zeros(dim, dtype=np.float64)
    xy = np.zeros(dim, dtype=np.float64)
    for start in range(0, x.shape[0], _BLOCK_ROWS):
        xb = x[start : start + _BLOCK_ROWS].astype(np.float64)
        wb = w[start : start + _BLOCK_ROWS]
        yb = y[start : start + _BLOCK_ROWS]
        gram += xb.T @ (xb * wb[:, None])
        xsum += wb @ xb
        xy += (wb * yb) @ xb
    return _Moments(gram, xsum, xy, float(w.sum()), float((w * y).sum()))


def _solve(m: _Moments, lam: float) -> np.ndarray:
    """Centred weighted ridge regression; returns the (unnormalised) weights."""
    mean = m.xsum / m.wsum
    cov = m.gram / m.wsum - np.outer(mean, mean)
    cross = m.xy / m.wsum - mean * (m.ysum / m.wsum)
    scale = max(float(np.trace(cov)) / cov.shape[0], 1e-12)
    cov[np.diag_indices_from(cov)] += lam * scale
    return np.linalg.solve(cov, cross)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """ROC AUC via the Mann-Whitney U statistic (ties count half)."""
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    first = np.searchsorted(sorted_scores, sorted_scores, side="left")
    last = np.searchsorted(sorted_scores, sorted_scores, side="right") - 1
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = (first + last) / 2.0 + 1.0
    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _fold_ids(n: int, folds: int) -> np.ndarray:
    chunks = folds * _CHUNKS_PER_FOLD
    chunk = (np.arange(n) * chunks) // max(n, 1)
    return chunk % folds


def fit_taste_direction(
    matrix: np.ndarray,
    positive: np.ndarray,
    *,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    folds: int = DEFAULT_FOLDS,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TasteFit | None:
    """Fit the favourites direction and score every row of *matrix*.

    Args:
        matrix: ``(N, dim)`` embeddings, ordered by asset id (row order is used
            to build contiguous cross-validation folds).  Rows are
            L2-normalised here.
        positive: ``(N,)`` booleans, ``True`` for favourites.
        lambdas: Candidate relative ridge strengths; the best by held-out AUC
            is used for the final fit.
        folds: Number of cross-validation folds.
        on_progress: Called with ``(done, total)`` steps.
        cancel_check: Returns ``True`` to abort; the function then returns ``None``.

    Raises:
        ScorerNotApplicableError: When there are fewer than :data:`MIN_POSITIVES` favourites
            or no non-favourite photos.
    """
    x = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    y = np.asarray(positive, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos < MIN_POSITIVES:
        raise ScorerNotApplicableError(
            f"Personal taste needs at least {MIN_POSITIVES} favourite photos with "
            f"embeddings; found {n_pos}. Mark favourites in Google Photos before "
            "exporting your Takeout, then re-index."
        )
    if n_neg == 0:
        raise ScorerNotApplicableError("Personal taste needs some photos that are not favourites.")

    yf = y.astype(np.float64)
    w = np.where(y, 0.5 / n_pos, 0.5 / n_neg)

    fold = _fold_ids(y.size, folds)
    can_validate = all(y[fold != f].sum() >= 2 and y[fold == f].any() for f in range(folds))
    total_steps = (folds + 1) if can_validate else 1
    step = 0

    def _tick() -> bool:
        nonlocal step
        step += 1
        if on_progress is not None:
            on_progress(step, total_steps)
        return cancel_check is not None and cancel_check()

    full = _moments(x, yf, w)
    best_lam = lambdas[len(lambdas) // 2]
    best_auc: float | None = None
    if can_validate:
        fold_moments = []
        for f in range(folds):
            mask = fold == f
            fold_moments.append(_moments(x[mask], yf[mask], w[mask]))
            if _tick():
                return None
        oof = {lam: np.empty(y.size, dtype=np.float64) for lam in lambdas}
        for f in range(folds):
            mask = fold == f
            train = full - fold_moments[f]
            for lam in lambdas:
                oof[lam][mask] = x[mask] @ _solve(train, lam).astype(np.float32)
        for lam in lambdas:
            auc = roc_auc(oof[lam], y)
            if auc is not None and (best_auc is None or auc > best_auc):
                best_auc, best_lam = auc, lam

    direction = _solve(full, best_lam)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    raw = (x @ direction.astype(np.float32)).astype(np.float64)
    std = float(raw.std())
    scores = (raw - raw.mean()) / (std if std > 0 else 1.0)
    if _tick():
        return None
    return TasteFit(
        scores=scores.astype(np.float32),
        direction=direction.astype(np.float32),
        cv_auc=best_auc,
        lam=best_lam,
        n_positive=n_pos,
        n_negative=n_neg,
    )


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    """0-1 rank where 1 = highest score (fraction of rows scoring lower)."""
    n = int(scores.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="stable")
    sorted_s = s[order]
    first = np.searchsorted(sorted_s, sorted_s, side="left")
    last = np.searchsorted(sorted_s, sorted_s, side="right") - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (first + last) / 2.0
    return (ranks / (n - 1)).astype(np.float32)
