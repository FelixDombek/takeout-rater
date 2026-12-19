"""Tests for the personal taste direction and its library scorer."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest

from takeout_rater.clustering.taste import (
    MIN_POSITIVES,
    fit_taste_direction,
    percentile_ranks,
    roc_auc,
)
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    get_asset_scores,
    upsert_asset,
)
from takeout_rater.db.schema import migrate
from takeout_rater.scoring.pipeline import run_scorer
from takeout_rater.scoring.scorers.personal_taste import PersonalTasteScorer
from takeout_rater.scoring.scorers.registry import list_scorers

# ── Helpers ───────────────────────────────────────────────────────────────────


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _library(n: int = 1500, dim: int = 24, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random embeddings where favourites lean along a hidden 'taste' axis."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    taste = x[:, 0] + 0.5 * rng.standard_normal(n)
    fav = taste > np.quantile(taste, 0.95)
    return x, fav


def _store(conn: sqlite3.Connection, matrix: np.ndarray, fav: np.ndarray) -> list[int]:
    ids = [
        upsert_asset(
            conn,
            {
                "relpath": f"Photos/img{i}.jpg",
                "filename": f"img{i}.jpg",
                "ext": ".jpg",
                "size_bytes": 512,
                "mime": "image/jpeg",
                "indexed_at": int(time.time()),
                "favorited": int(f),
            },
        )
        for i, f in enumerate(fav)
    ]
    bulk_upsert_clip_embeddings(
        conn, [(aid, row.astype("<f4").tobytes()) for aid, row in zip(ids, matrix, strict=True)]
    )
    return ids


# ── Pure functions ────────────────────────────────────────────────────────────


def test_roc_auc_matches_definition() -> None:
    assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert roc_auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
    assert roc_auc(np.array([0.5, 0.6]), np.array([1, 1])) is None


def test_percentile_ranks_order_and_range() -> None:
    r = percentile_ranks(np.array([3.0, 1.0, 2.0]))
    assert r.tolist() == [1.0, 0.0, 0.5]


def test_fit_recovers_hidden_taste_axis() -> None:
    x, fav = _library()
    fit = fit_taste_direction(x, fav)
    assert fit is not None
    assert fit.n_positive == int(fav.sum())
    assert fit.cv_auc is not None and fit.cv_auc > 0.9
    # The learned direction should point along the hidden axis (dimension 0).
    assert int(np.argmax(np.abs(fit.direction))) == 0
    assert fit.direction[0] > 0
    # Non-favourites far along the axis rank above the median: these are the
    # "you would probably like this" candidates.
    candidates = (~fav) & (x[:, 0] > 2.0)
    assert candidates.any()
    assert float(np.median(percentile_ranks(fit.scores)[candidates])) > 0.9


def test_fit_on_random_labels_is_near_chance() -> None:
    x, _ = _library(seed=1)
    rng = np.random.default_rng(2)
    fav = rng.random(len(x)) < 0.05
    fit = fit_taste_direction(x, fav)
    assert fit is not None and fit.cv_auc is not None
    assert fit.cv_auc < 0.65


def test_too_few_favourites_raise_clear_error() -> None:
    x, _ = _library(n=200)
    fav = np.zeros(len(x), dtype=bool)
    fav[: MIN_POSITIVES - 1] = True
    with pytest.raises(ValueError, match="at least"):
        fit_taste_direction(x, fav)


def test_cancel_returns_none() -> None:
    x, fav = _library(n=300)
    assert fit_taste_direction(x, fav, cancel_check=lambda: True) is None


# ── Scorer through the pipeline ───────────────────────────────────────────────


def test_scorer_is_registered() -> None:
    assert PersonalTasteScorer in list_scorers()


def test_run_scorer_writes_taste_rows_and_diagnostics(tmp_path: Path) -> None:
    conn = _conn()
    x, fav = _library(n=600)
    ids = _store(conn, x, fav)
    diags: list[dict[str, object]] = []

    written = run_scorer(conn, PersonalTasteScorer(), tmp_path, on_diagnostics=diags.append)
    assert written == len(ids)

    taste = {
        aid: next(s["value"] for s in get_asset_scores(conn, aid) if s["metric_key"] == "taste")
        for aid in ids
    }
    fav_ranks = [taste[aid] for aid, f in zip(ids, fav, strict=True) if f]
    other_ranks = [taste[aid] for aid, f in zip(ids, fav, strict=True) if not f]
    assert np.mean(fav_ranks) > np.mean(other_ranks) + 0.3
    assert diags and diags[-1]["taste_positives"] == int(fav.sum())
    assert diags[-1]["taste_cv_auc"] != "n/a"

    # Nothing pending: a skip_existing re-run writes nothing.
    assert run_scorer(conn, PersonalTasteScorer(), tmp_path) == 0


# ── "Score all" skips the scorer when there are too few favourites ───────────


def _run_score_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: dict) -> object:
    import threading

    from fastapi.testclient import TestClient

    import takeout_rater.api.jobs as jobs_mod
    import takeout_rater.scoring.scorers.registry as registry
    from takeout_rater.db.connection import open_library_db
    from takeout_rater.scoring.scorers.semantic_outlier import SemanticOutlierScorer
    from takeout_rater.ui.app import create_app

    conn = open_library_db(tmp_path)
    x, _ = _library(n=60)
    fav = np.zeros(len(x), dtype=bool)
    fav[:3] = True  # fewer than MIN_POSITIVES
    _store(conn, x, fav)
    conn.commit()

    classes = [PersonalTasteScorer, SemanticOutlierScorer]
    monkeypatch.setattr(registry, "list_scorers", lambda available_only=False: classes)
    threads: list[threading.Thread] = []

    class _TrackingThread(threading.Thread):
        def start(self) -> None:
            threads.append(self)
            super().start()

    monkeypatch.setattr(jobs_mod.threading, "Thread", _TrackingThread)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    assert client.post("/api/jobs/score/start", json=body).status_code == 200
    assert len(threads) == 1
    threads[0].join(timeout=10)
    return app.state.jobs["score"]


def test_score_all_skips_taste_without_enough_favourites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    progress = _run_score_job(tmp_path, monkeypatch, {})
    assert progress.done is True
    assert progress.error is None
    assert "Personal taste" in str(progress.diagnostics["score_skipped"])
    # The other scorer still ran after the skipped one.
    assert progress.diagnostics["score_variants_completed"] == 4


def test_explicit_taste_run_reports_why_it_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    progress = _run_score_job(tmp_path, monkeypatch, {"scorer_id": "personal_taste"})
    assert progress.done is True
    assert progress.error is not None and "at least" in progress.error
