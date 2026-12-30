"""Tests for scoring and pHash DB query helpers."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from takeout_rater.db.queries import (
    count_assets_with_score,
    get_asset_scores,
    get_phash,
    has_scores_for,
    list_asset_ids_without_phash,
    list_asset_ids_without_score,
    list_assets_by_score,
    upsert_asset,
    upsert_asset_scores,
    upsert_phash,
)
from takeout_rater.db.schema import migrate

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


# ── Asset scores CRUD ─────────────────────────────────────────────────────────


def test_upsert_get_and_has_asset_scores() -> None:
    conn = _open_in_memory()
    a1 = _add_asset(conn, "p/1.jpg")
    a2 = _add_asset(conn, "p/2.jpg")
    assert get_asset_scores(conn, a1) == []
    assert has_scores_for(conn, "blur", "default") is False

    before = int(time.time())
    upsert_asset_scores(
        conn,
        "blur",
        "default",
        [(a1, "sharpness", 10.0), (a2, "sharpness", 55.0)],
        scorer_version="1.0",
    )
    after = int(time.time())
    assert has_scores_for(conn, "blur", "default") is True

    # Overwriting same key replaces value and version without duplicating rows
    upsert_asset_scores(conn, "blur", "default", [(a1, "sharpness", 99.0)], scorer_version="2.0")
    assert conn.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0] == 2

    row = conn.execute(
        "SELECT value, scorer_version, scored_at FROM asset_scores WHERE asset_id = ?", (a1,)
    ).fetchone()
    assert row["value"] == pytest.approx(99.0)
    assert row["scorer_version"] == "2.0"
    assert before <= row["scored_at"] <= after

    # Multiple metrics on the same asset are all returned by get_asset_scores
    upsert_asset_scores(conn, "multi", "default", [(a1, "alpha", 1.0), (a1, "beta", 2.0)])
    scores = get_asset_scores(conn, a1)
    assert {(s["scorer_id"], s["metric_key"]) for s in scores} == {
        ("blur", "sharpness"),
        ("multi", "alpha"),
        ("multi", "beta"),
    }


def test_list_and_count_assets_by_score_ordering_pagination_and_bounds() -> None:
    conn = _open_in_memory()
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(5)]
    assert list_assets_by_score(conn, "blur", "sharpness", "default") == []
    assert count_assets_with_score(conn, "blur", "sharpness", "default") == 0

    # Scores: 0, 10, 20, 30, 40
    upsert_asset_scores(
        conn,
        "blur",
        "default",
        [(aid, "sharpness", float(i * 10)) for i, aid in enumerate(ids)],
        scorer_version="1",
    )

    desc = [s for _, s in list_assets_by_score(conn, "blur", "sharpness", "default")]
    asc = [
        s for _, s in list_assets_by_score(conn, "blur", "sharpness", "default", descending=False)
    ]
    assert desc == [40.0, 30.0, 20.0, 10.0, 0.0]
    assert asc == [0.0, 10.0, 20.0, 30.0, 40.0]

    # Pagination
    p1 = list_assets_by_score(conn, "blur", "sharpness", "default", limit=3, offset=0)
    p2 = list_assets_by_score(conn, "blur", "sharpness", "default", limit=3, offset=3)
    assert len(p1) == 3 and len(p2) == 2

    # min_score / max_score / range filtering for both count and list
    assert count_assets_with_score(conn, "blur", "sharpness", "default") == 5
    assert count_assets_with_score(conn, "blur", "sharpness", "default", min_score=20.0) == 3
    assert count_assets_with_score(conn, "blur", "sharpness", "default", max_score=20.0) == 3
    assert (
        count_assets_with_score(
            conn, "blur", "sharpness", "default", min_score=10.0, max_score=30.0
        )
        == 3
    )

    assert [
        s for _, s in list_assets_by_score(conn, "blur", "sharpness", "default", min_score=30.0)
    ] == [40.0, 30.0]
    assert [
        s for _, s in list_assets_by_score(conn, "blur", "sharpness", "default", max_score=10.0)
    ] == [10.0, 0.0]
    assert [
        s
        for _, s in list_assets_by_score(
            conn, "blur", "sharpness", "default", min_score=10.0, max_score=30.0
        )
    ] == [30.0, 20.0, 10.0]


def test_list_and_count_assets_by_score_non_default_variant() -> None:
    conn = _open_in_memory()
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(3)]
    upsert_asset_scores(
        conn,
        "simple",
        "custom_variant",
        [(ids[0], "sharpness", 10.0), (ids[1], "sharpness", 80.0), (ids[2], "sharpness", 50.0)],
        scorer_version="1",
    )

    assert count_assets_with_score(conn, "simple", "sharpness", "custom_variant") == 3
    scores = [s for _, s in list_assets_by_score(conn, "simple", "sharpness", "custom_variant")]
    assert scores == [80.0, 50.0, 10.0]


def test_list_asset_ids_without_score_version_filtering() -> None:
    conn = _open_in_memory()
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(3)]

    # All unscored initially
    assert set(list_asset_ids_without_score(conn, "blur", "default", "sharpness", "1")) == set(ids)

    # Scoring ids[0] with version "1" excludes it for version "1"
    upsert_asset_scores(conn, "blur", "default", [(ids[0], "sharpness", 5.0)], scorer_version="1")
    missing_v1 = list_asset_ids_without_score(conn, "blur", "default", "sharpness", "1")
    assert set(missing_v1) == {ids[1], ids[2]}

    # Bumping required version to "2" re-queues stale v1 rows alongside unscored ones
    missing_v2 = list_asset_ids_without_score(conn, "blur", "default", "sharpness", "2")
    assert set(missing_v2) == set(ids)

    # Scoring ids[0] with version "2" satisfies version "2"
    upsert_asset_scores(conn, "blur", "default", [(ids[0], "sharpness", 6.0)], scorer_version="2")
    assert set(list_asset_ids_without_score(conn, "blur", "default", "sharpness", "2")) == {
        ids[1],
        ids[2],
    }


# ── pHash DB helpers ──────────────────────────────────────────────────────────


def test_phash_upsert_get_and_missing_list() -> None:
    conn = _open_in_memory()
    assert get_phash(conn, 99999) is None

    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(3)]
    assert set(list_asset_ids_without_phash(conn)) == set(ids)

    upsert_phash(conn, ids[1], "deadbeef12345678")
    row = get_phash(conn, ids[1])
    assert row is not None
    assert row["phash_hex"] == "deadbeef12345678"
    assert row["algo"] == "dhash16"

    # Idempotent update
    upsert_phash(conn, ids[1], "bbbb")
    assert get_phash(conn, ids[1])["phash_hex"] == "bbbb"  # type: ignore[index]

    assert set(list_asset_ids_without_phash(conn)) == {ids[0], ids[2]}
