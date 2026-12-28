"""Tests for the scoring pipeline."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from takeout_rater.db.queries import (
    get_asset_scores,
    list_assets_by_score,
    upsert_asset,
)
from takeout_rater.db.schema import migrate
from takeout_rater.scoring.pipeline import run_scorer, run_scorer_by_id
from takeout_rater.scoring.scorers.simple import SimpleScorer

FIXTURE_TAKEOUT = Path(__file__).resolve().parents[1] / "fixtures" / "takeout_tree" / "Takeout"

# ── Helpers ───────────────────────────────────────────────────────────────────


def _open_in_memory() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _add_asset(conn: sqlite3.Connection, relpath: str = "Photos/img.jpg") -> int:
    return upsert_asset(
        conn,
        {
            "relpath": relpath,
            "filename": Path(relpath).name,
            "ext": Path(relpath).suffix.lower(),
            "size_bytes": 512,
            "mime": "image/jpeg",
            "indexed_at": int(time.time()),
        },
    )


def _make_thumbnail(thumbs_dir: Path, asset_id: int) -> Path:
    """Create a minimal JPEG thumbnail file and return its path."""
    from PIL import Image

    from takeout_rater.indexing.thumbnailer import thumb_path_for_id

    thumb = thumb_path_for_id(thumbs_dir, asset_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(100, 150, 200)).save(thumb, "JPEG")
    return thumb


# ── run_scorer ────────────────────────────────────────────────────────────────


def test_run_scorer_returns_int(tmp_path: Path) -> None:
    conn = _open_in_memory()
    _add_asset(conn)
    scorer = SimpleScorer.create()
    num_scored = run_scorer(conn, scorer, tmp_path / "thumbs")
    assert isinstance(num_scored, int)
    assert num_scored >= 0


def test_run_scorer_writes_scores_when_thumb_present(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    run_scorer(conn, scorer, thumbs_dir)

    scores = get_asset_scores(conn, asset_id)
    assert {s["metric_key"] for s in scores} == {"sharpness", "brightness", "contrast", "noise"}
    for s in scores:
        assert 0.0 <= s["value"] <= 100.0


def test_run_scorer_skips_missing_thumbnails(tmp_path: Path) -> None:
    conn = _open_in_memory()
    asset_id = _add_asset(conn)
    # No thumbnail created

    scorer = SimpleScorer.create()
    run_scorer(conn, scorer, tmp_path / "thumbs")

    scores = get_asset_scores(conn, asset_id)
    assert scores == []


def test_run_scorer_skip_existing_true(tmp_path: Path) -> None:
    """Second run with skip_existing=True should not re-score already-scored assets."""
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    num1 = run_scorer(conn, scorer, thumbs_dir, skip_existing=True)
    num2 = run_scorer(conn, scorer, thumbs_dir, skip_existing=True)

    # Second run should score 0 new assets (all already scored)
    assert num1 == 1
    assert num2 == 0

    # Four metric rows (sharpness, brightness, contrast, noise) should exist
    count = conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    assert count == 4


def test_skip_existing_does_not_hide_scores_from_browse(tmp_path: Path) -> None:
    """Regression: re-running with skip_existing=True must not hide existing scores.

    This was the original bug: the old scorer_runs model created an empty
    "latest finished run" that shadowed real scores.  With the new flat model,
    scores are always directly visible.
    """
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    spec = scorer.spec()
    scorer_id = spec.scorer_id
    metric_key = spec.all_metrics()[0].key
    run_scorer(conn, scorer, thumbs_dir, skip_existing=True)
    # Second run — simulates clicking "Score" again from the UI
    run_scorer(conn, scorer, thumbs_dir, skip_existing=True)

    results = list_assets_by_score(conn, scorer_id, metric_key, variant_id="default")
    assert len(results) == 1, "Scores should still be visible after a second skip_existing=True run"


def test_run_scorer_rerun(tmp_path: Path) -> None:
    """skip_existing=False should re-score even existing assets."""
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    run_scorer(conn, scorer, thumbs_dir, skip_existing=False)
    num2 = run_scorer(conn, scorer, thumbs_dir, skip_existing=False)

    # Second run should have re-scored the asset
    assert num2 == 1
    count = conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    assert count == 4  # overwritten, not duplicated


def test_run_scorer_progress_callback(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    for i in range(3):
        aid = _add_asset(conn, f"p/{i}.jpg")
        _make_thumbnail(thumbs_dir, aid)

    calls: list[tuple[int, int]] = []
    scorer = SimpleScorer.create()
    run_scorer(
        conn, scorer, thumbs_dir, batch_size=2, on_progress=lambda d, t: calls.append((d, t))
    )

    assert len(calls) > 0
    # Last call should report all processed
    assert calls[-1][0] == calls[-1][1]


def test_run_scorer_diagnostics_callback(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    for i in range(3):
        aid = _add_asset(conn, f"p/{i}.jpg")
        _make_thumbnail(thumbs_dir, aid)

    calls: list[dict[str, object]] = []
    scorer = SimpleScorer.create()
    run_scorer(
        conn,
        scorer,
        thumbs_dir,
        batch_size=2,
        on_diagnostics=lambda d: calls.append(d),
    )

    assert calls
    latest = calls[-1]
    assert latest["scorer_id"] == "simple"
    assert latest["variant_id"] == "default"
    assert latest["score_assets_total"] == 3
    assert latest["score_assets_seen"] == 3
    assert latest["score_assets_with_thumbnails"] == 3
    assert latest["score_batches"] == 2
    assert latest["score_rows_written"] == 12
    assert "score_batch_ms_per_asset" in latest


def test_run_scorer_explicit_asset_ids(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(3)]
    for aid in ids:
        _make_thumbnail(thumbs_dir, aid)

    scorer = SimpleScorer.create()
    # Only score the first asset
    run_scorer(conn, scorer, thumbs_dir, asset_ids=[ids[0]])

    count = conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    assert count == 4


# ── run_scorer_by_id ──────────────────────────────────────────────────────────


def test_run_scorer_by_id_unknown_raises_key_error(tmp_path: Path) -> None:
    conn = _open_in_memory()
    with pytest.raises(KeyError):
        run_scorer_by_id(conn, "nonexistent_scorer", tmp_path / "thumbs")


def test_run_scorer_by_id_simple_default_variant(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    num_scored = run_scorer_by_id(conn, "simple", thumbs_dir, variant_id="default")
    assert isinstance(num_scored, int)

    scores = get_asset_scores(conn, asset_id)
    assert len(scores) == 4
    assert all(s["scorer_id"] == "simple" for s in scores)


# ── error context ─────────────────────────────────────────────────────────────


def test_run_scorer_error_includes_scorer_id(tmp_path: Path) -> None:
    """When score_batch raises, the re-raised RuntimeError includes the scorer id."""
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    with (
        patch.object(scorer, "score_batch", side_effect=RuntimeError("inner boom")),
        pytest.raises(RuntimeError, match="simple"),
    ):
        run_scorer(conn, scorer, thumbs_dir)


def test_run_scorer_error_includes_asset_path(tmp_path: Path) -> None:
    """When score_batch raises, the error message includes the affected asset path."""
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    thumb = _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    with (
        patch.object(scorer, "score_batch", side_effect=RuntimeError("inner boom")),
        pytest.raises(RuntimeError, match=re.escape(str(thumb))),
    ):
        run_scorer(conn, scorer, thumbs_dir)


def test_run_scorer_error_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """When score_batch raises, an ERROR log record is emitted with scorer and asset info."""
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    asset_id = _add_asset(conn)
    _make_thumbnail(thumbs_dir, asset_id)

    scorer = SimpleScorer.create()
    with (
        caplog.at_level(logging.ERROR, logger="takeout_rater.scoring.pipeline"),
        patch.object(scorer, "score_batch", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError),
    ):
        run_scorer(conn, scorer, thumbs_dir)

    assert any("default" in r.message and r.levelno == logging.ERROR for r in caplog.records)


# ── end-to-end: index then score ──────────────────────────────────────────────


def test_index_then_score_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from takeout_rater.cli import main
    from takeout_rater.db.connection import open_library_db

    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)

    photos_root = tmp_path / "photos"
    photos_root.symlink_to(FIXTURE_TAKEOUT.resolve(), target_is_directory=True)

    rc = main(["index", str(photos_root), "--db-root", str(tmp_path)])
    assert rc == 0

    conn = open_library_db(tmp_path)
    thumbs_dir = tmp_path / "takeout-rater" / "thumbs"

    scorer = SimpleScorer.create()
    run_scorer(conn, scorer, thumbs_dir)

    thumbs = list(thumbs_dir.rglob("*.jpg"))
    assert len(thumbs) >= 1, "Indexer should have generated at least one thumbnail"

    scored = conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    conn.close()
    assert scored == len(thumbs) * 4, (
        f"Expected {len(thumbs) * 4} score rows (4 metrics per thumbnail), got {scored}"
    )


# ── mid-batch cooperative cancellation ────────────────────────────────────────


def test_run_pipelined_batches_cancels_mid_batch(tmp_path: Path) -> None:
    """_run_pipelined_batches stops after the active chunk when cancelled."""
    from takeout_rater.scoring.scorers.base import (
        ScoringCancelled,
        _run_pipelined_batches,
        scoring_cancel_scope,
    )

    chunks = [[tmp_path / f"{i}.jpg"] for i in range(6)]
    cancelled = False
    inferred: list[Path] = []

    def _preprocess(chunk: list[Path]) -> tuple[list[Path], set[int]]:
        return chunk, set()

    def _infer(data: list[Path], _failed: set[int], chunk: list[Path]) -> list[dict[str, float]]:
        nonlocal cancelled
        inferred.extend(chunk)
        if len(inferred) >= 2:
            cancelled = True
        return [{"score": 1.0} for _ in data]

    with (
        scoring_cancel_scope(lambda: cancelled),
        pytest.raises(ScoringCancelled),
    ):
        _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=2)

    assert len(inferred) == 2


def test_run_scorer_cancels_mid_batch_cleanly(tmp_path: Path) -> None:
    """run_scorer catches mid-batch ScoringCancelled instead of wrapping in RuntimeError."""
    from takeout_rater.scoring.scorers.base import check_scoring_cancelled

    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(4)]
    for aid in ids:
        _make_thumbnail(thumbs_dir, aid)

    scorer = SimpleScorer.create()
    cancelled = False
    visited = 0

    def _cancellable_batch(paths: list[Path]) -> list[dict[str, float]]:
        nonlocal cancelled, visited
        out: list[dict[str, float]] = []
        for _ in paths:
            check_scoring_cancelled()
            visited += 1
            if visited == 2:
                cancelled = True
            out.append({"sharpness": 50.0})
        return out

    with patch.object(scorer, "score_batch", side_effect=_cancellable_batch):
        scored = run_scorer(
            conn,
            scorer,
            thumbs_dir,
            batch_size=10,
            cancel_check=lambda: cancelled,
        )

    assert scored == 0
    assert visited == 2
    assert conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0] == 0


def test_run_scorer_group_cancels_between_scorers(tmp_path: Path) -> None:
    """run_scorer_group stops between scorers within a shared batch when cancelled."""
    from takeout_rater.scoring.pipeline import run_scorer_group
    from takeout_rater.scoring.scorers.base import BaseScorer, MetricSpec, ScorerSpec, VariantSpec

    class _DummySecondScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="dummy2",
                display_name="Dummy 2",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="m", display_name="m"),),
                    ),
                ),
                default_variant_id="default",
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"m": 1.0} for _ in image_paths]

    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(3)]
    for aid in ids:
        _make_thumbnail(thumbs_dir, aid)

    s1 = SimpleScorer.create()
    s2 = _DummySecondScorer.create()
    cancelled = False
    s2_calls = 0
    orig_s1 = s1.score_batch

    def _s1_then_cancel(paths: list[Path]) -> list[dict[str, float]]:
        nonlocal cancelled
        res = orig_s1(paths)
        cancelled = True
        return res

    def _s2_should_not_run(paths: list[Path]) -> list[dict[str, float]]:
        nonlocal s2_calls
        s2_calls += 1
        return [{"m": 1.0} for _ in paths]

    with (
        patch.object(s1, "score_batch", side_effect=_s1_then_cancel),
        patch.object(s2, "score_batch", side_effect=_s2_should_not_run),
    ):
        counts = run_scorer_group(
            conn,
            [s1, s2],
            thumbs_dir,
            batch_size=10,
            cancel_check=lambda: cancelled,
        )

    assert counts[("simple", "default")] == 3
    assert counts[("dummy2", "default")] == 0
    assert s2_calls == 0


def test_run_scorer_group_cancels_mid_scorer(tmp_path: Path) -> None:
    """run_scorer_group exits cleanly when a scorer raises ScoringCancelled mid-batch."""
    from takeout_rater.scoring.pipeline import run_scorer_group
    from takeout_rater.scoring.scorers.base import check_scoring_cancelled

    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(4)]
    for aid in ids:
        _make_thumbnail(thumbs_dir, aid)

    scorer = SimpleScorer.create()
    cancelled = False
    visited = 0

    def _mid_batch_cancel(paths: list[Path]) -> list[dict[str, float]]:
        nonlocal cancelled, visited
        for _ in paths:
            check_scoring_cancelled()
            visited += 1
            if visited == 1:
                cancelled = True
        return [{"sharpness": 10.0} for _ in paths]

    with patch.object(scorer, "score_batch", side_effect=_mid_batch_cancel):
        counts = run_scorer_group(
            conn,
            [scorer],
            thumbs_dir,
            batch_size=10,
            cancel_check=lambda: cancelled,
        )

    assert visited == 1
    assert counts[("simple", "default")] == 0
    assert conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0] == 0
