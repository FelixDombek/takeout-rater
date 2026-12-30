"""Tests for the database schema, connection, and core asset/preset query helpers."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from takeout_rater.db.connection import library_state_dir, open_library_db
from takeout_rater.db.queries import (
    AssetRow,
    PageCursor,
    ViewPreset,
    count_assets,
    count_assets_deduped,
    delete_view_preset,
    get_asset_alias_paths,
    get_asset_by_id,
    get_asset_by_relpath,
    get_duplicate_assets,
    get_view_preset,
    list_asset_ids_without_sha256,
    list_assets,
    list_assets_by_score,
    list_assets_deduped,
    list_view_presets,
    update_asset_sha256,
    upsert_asset,
    upsert_view_preset,
)
from takeout_rater.db.schema import CURRENT_SCHEMA_VERSION, SchemaMismatchError, migrate

# ── Helpers ───────────────────────────────────────────────────────────────────


def _minimal_asset(relpath: str = "Photos/img.jpg") -> dict:
    """Return a minimal valid asset dict for upsert_asset."""
    return {
        "relpath": relpath,
        "filename": Path(relpath).name,
        "ext": Path(relpath).suffix.lower(),
        "size_bytes": 1024,
        "mime": "image/jpeg",
        "indexed_at": int(time.time()),
    }


def _open_in_memory() -> sqlite3.Connection:
    """Create an in-memory SQLite DB with the full schema applied."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _insert_raw(
    conn: sqlite3.Connection,
    asset_id: int,
    sha: str | None,
    taken_at: int | None,
    favorited: int = 0,
) -> None:
    """Insert an assets row directly, bypassing write-time SHA-256 dedup."""
    conn.execute(
        "INSERT INTO assets (id, relpath, filename, ext, sha256, taken_at, favorited, indexed_at)"
        " VALUES (?, ?, ?, '.jpg', ?, ?, ?, 0)",
        (asset_id, f"p/{asset_id}.jpg", f"{asset_id}.jpg", sha, taken_at, favorited),
    )


# ── Schema & connection ───────────────────────────────────────────────────────


def test_schema_creation_idempotency_and_mismatch() -> None:
    conn = _open_in_memory()
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION

    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert {
        "assets",
        "albums",
        "asset_scores",
        "view_presets",
        "face_detection_runs",
        "face_embeddings",
        "face_attributes",
        "face_cluster_runs",
        "face_clusters",
        "face_cluster_members",
    } <= tables

    plan = " ".join(
        str(r[3])
        for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT s.asset_id FROM asset_scores s"
            " WHERE s.scorer_id = 'x' AND s.variant_id = 'y' AND s.metric_key = 'z'"
            " ORDER BY s.value DESC, s.asset_id DESC LIMIT 5"
        )
    )
    assert "idx_asset_scores_metric_value" in plan
    assert "TEMP B-TREE" not in plan

    # Idempotent on current schema version
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
    conn.close()

    # Any other non-zero version raises SchemaMismatchError
    for bad_version in (1, 12, CURRENT_SCHEMA_VERSION - 1, CURRENT_SCHEMA_VERSION + 1):
        bad_conn = sqlite3.connect(":memory:", check_same_thread=False)
        bad_conn.execute(f"PRAGMA user_version = {bad_version}")
        with pytest.raises(SchemaMismatchError) as exc_info:
            migrate(bad_conn)
        assert exc_info.value.found_version == bad_version
        bad_conn.close()


def test_library_state_dir_and_open_library_db(tmp_path: Path) -> None:
    state = library_state_dir(tmp_path)
    assert state.exists()
    assert state.name == "takeout-rater"
    assert library_state_dir(tmp_path) == state  # idempotent

    conn = open_library_db(tmp_path)
    assert isinstance(conn, sqlite3.Connection)
    conn.close()
    assert (tmp_path / "takeout-rater" / "library.sqlite").exists()


# ── Asset CRUD, filtering, and pagination ─────────────────────────────────────


def test_upsert_and_get_asset() -> None:
    conn = _open_in_memory()

    # Auto-sets indexed_at when omitted
    asset = _minimal_asset("foo/bar.jpg")
    del asset["indexed_at"]
    aid = upsert_asset(conn, asset)
    assert isinstance(aid, int)
    assert upsert_asset(conn, _minimal_asset("foo/bar.jpg")) == aid  # idempotent

    row = get_asset_by_id(conn, aid)
    assert isinstance(row, AssetRow)
    assert row.relpath == "foo/bar.jpg"
    assert row.indexed_at > 0
    assert row.favorited is None
    assert row.sha256 is None

    by_rel = get_asset_by_relpath(conn, "foo/bar.jpg")
    assert by_rel is not None and by_rel.id == aid
    assert get_asset_by_id(conn, 999999) is None
    assert get_asset_by_relpath(conn, "no/such.jpg") is None

    # favorited tri-state mapping (1 -> True, 0 -> False, None -> None)
    fav_id = upsert_asset(conn, {**_minimal_asset("p/fav.jpg"), "favorited": 1})
    unfav_id = upsert_asset(conn, {**_minimal_asset("p/unfav.jpg"), "favorited": 0})
    assert get_asset_by_id(conn, fav_id).favorited is True  # type: ignore[union-attr]
    assert get_asset_by_id(conn, unfav_id).favorited is False  # type: ignore[union-attr]
    assert count_assets(conn) == 3


def test_list_and_count_assets_filters_and_pagination() -> None:
    conn = _open_in_memory()
    assert list_assets(conn) == []
    assert count_assets(conn) == 0

    upsert_asset(conn, {**_minimal_asset("a.jpg"), "favorited": 1})
    upsert_asset(conn, {**_minimal_asset("b.jpg"), "favorited": 0})
    upsert_asset(conn, {**_minimal_asset("c.png"), "ext": ".png", "mime": "image/png"})
    upsert_asset(conn, _minimal_asset("d.jpg"))
    upsert_asset(conn, _minimal_asset("e.jpg"))

    assert count_assets(conn) == 5
    assert count_assets(conn, favorited=True) == 1
    assert count_assets(conn, favorited=False) == 1
    assert [a.relpath for a in list_assets(conn, favorited=True)] == ["a.jpg"]
    assert [a.relpath for a in list_assets(conn, ext=".png")] == ["c.png"]

    page1 = list_assets(conn, limit=3, offset=0)
    page2 = list_assets(conn, limit=3, offset=3)
    assert len(page1) == 3
    assert len(page2) == 2


def test_list_assets_orders_equal_timestamps_by_id() -> None:
    conn = _open_in_memory()
    for i in range(1, 11):
        _insert_raw(conn, i, f"s{i}", 1_700_000_000)
    conn.commit()
    pages = [list_assets(conn, limit=3, offset=o) for o in range(0, 12, 3)]
    ids = [a.id for page in pages for a in page]
    assert ids == list(range(10, 0, -1))


# ── SHA-256 & deduplication ───────────────────────────────────────────────────


def test_sha256_updates_and_missing_lookup() -> None:
    conn = _open_in_memory()
    id_unhashed = upsert_asset(conn, _minimal_asset("p/a.jpg"))
    id_hashed = upsert_asset(conn, {**_minimal_asset("p/b.jpg"), "sha256": "abc123"})

    assert get_asset_by_id(conn, id_hashed).sha256 == "abc123"  # type: ignore[union-attr]
    assert list_asset_ids_without_sha256(conn) == [id_unhashed]

    update_asset_sha256(conn, id_unhashed, "deadbeef")
    assert get_asset_by_id(conn, id_unhashed).sha256 == "deadbeef"  # type: ignore[union-attr]
    assert list_asset_ids_without_sha256(conn) == []


def test_upsert_asset_sha256_write_time_dedup_and_aliases() -> None:
    conn = _open_in_memory()
    canonical_id = upsert_asset(conn, {**_minimal_asset("photos/img.jpg"), "sha256": "cafebabe"})
    alias_id1 = upsert_asset(conn, {**_minimal_asset("album1/img.jpg"), "sha256": "cafebabe"})
    alias_id2 = upsert_asset(conn, {**_minimal_asset("album2/img.jpg"), "sha256": "cafebabe"})
    other_id = upsert_asset(conn, {**_minimal_asset("other/x.jpg"), "sha256": "deadbeef"})
    no_hash_1 = upsert_asset(conn, _minimal_asset("nohash/1.jpg"))
    no_hash_2 = upsert_asset(conn, _minimal_asset("nohash/2.jpg"))

    assert alias_id1 == canonical_id
    assert alias_id2 == canonical_id
    assert len({canonical_id, other_id, no_hash_1, no_hash_2}) == 4
    assert conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 4
    assert sorted(get_asset_alias_paths(conn, canonical_id)) == [
        "album1/img.jpg",
        "album2/img.jpg",
    ]

    # Alias relpath resolves to canonical asset; re-indexing canonical updates in place
    aliased = get_asset_by_relpath(conn, "album1/img.jpg")
    assert (
        aliased is not None and aliased.id == canonical_id and aliased.relpath == "photos/img.jpg"
    )

    assert (
        upsert_asset(
            conn, {**_minimal_asset("photos/img.jpg"), "sha256": "cafebabe", "title": "Updated"}
        )
        == canonical_id
    )
    assert (
        conn.execute("SELECT title FROM assets WHERE id = ?", (canonical_id,)).fetchone()["title"]
        == "Updated"
    )

    dups = get_duplicate_assets(conn, "cafebabe")
    assert [d.relpath for d in dups] == ["photos/img.jpg"]
    assert get_duplicate_assets(conn, "unknown") == []


def test_deduped_listing_and_counts() -> None:
    conn = _open_in_memory()
    upsert_asset(conn, {**_minimal_asset("a/fav.jpg"), "sha256": "aaa", "favorited": 1})
    upsert_asset(conn, {**_minimal_asset("b/fav.jpg"), "sha256": "aaa", "favorited": 1})
    upsert_asset(conn, {**_minimal_asset("c/other.jpg"), "sha256": "bbb", "favorited": 0})
    upsert_asset(conn, _minimal_asset("d/nohash1.jpg"))
    upsert_asset(conn, _minimal_asset("e/nohash2.jpg"))

    assert count_assets_deduped(conn) == 4
    assert count_assets_deduped(conn, favorited=True) == 1
    assert count_assets_deduped(conn, favorited=False) == 1
    relpaths = {r.relpath for r in list_assets_deduped(conn)}
    assert relpaths == {"a/fav.jpg", "c/other.jpg", "d/nohash1.jpg", "e/nohash2.jpg"}


# ── Browse paging: dedup + cursor parity ──────────────────────────────────────


def _window_dedup_reference(conn: sqlite3.Connection, where: str = "") -> list[int]:
    rows = conn.execute(
        "SELECT id FROM (SELECT id, taken_at, ROW_NUMBER() OVER ("
        " PARTITION BY COALESCE(sha256, CAST(id AS TEXT)) ORDER BY id) AS rn"
        f" FROM assets {where}) WHERE rn = 1 ORDER BY taken_at DESC, id DESC"
    ).fetchall()
    return [r[0] for r in rows]


def test_list_assets_deduped_matches_window_reference_across_pages() -> None:
    conn = _open_in_memory()
    for i in range(1, 121):
        sha = None if i % 11 == 0 else f"dup{i % 7}" if i % 5 == 0 else f"s{i}"
        taken = None if i % 13 == 0 else 1_700_000_000 - (i // 4)
        _insert_raw(conn, i, sha, taken, favorited=1 if i % 3 == 0 else 0)
    conn.commit()

    for fav, where in ((None, ""), (True, "WHERE favorited = 1")):
        expected = _window_dedup_reference(conn, where)
        paged: list[int] = []
        for offset in range(0, 200, 7):
            paged += [
                a.id for a in list_assets_deduped(conn, limit=7, offset=offset, favorited=fav)
            ]
        assert paged == expected
        assert len(paged) == count_assets_deduped(conn, favorited=fav)


def _cursor_library() -> sqlite3.Connection:
    conn = _open_in_memory()
    for i in range(1, 61):
        sha = f"dup{i % 4}" if i % 9 == 0 else f"s{i}"
        taken = None if i % 6 == 0 else 1_700_000_000 - (i // 3)
        _insert_raw(conn, i, sha, taken)
        conn.execute(
            "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value)"
            " VALUES (?, 'sc', 'v', 'm', ?)",
            (i, float(i % 5)),
        )
    conn.commit()
    return conn


@pytest.mark.parametrize("deduped", [True, False])
def test_date_cursor_pages_match_offset_pages(deduped: bool) -> None:
    conn = _cursor_library()
    fn = list_assets_deduped if deduped else list_assets
    size = 7
    pages = []
    offset = 0
    while page := fn(conn, limit=size, offset=offset):
        pages.append(page)
        offset += size
    assert len(pages) > 4
    for prev, cur in zip(pages, pages[1:], strict=False):
        last, first = prev[-1], cur[0]
        after = fn(conn, limit=size, cursor=PageCursor("after", last.taken_at, last.id))
        assert [a.id for a in after] == [a.id for a in cur]
        before = fn(conn, limit=size, cursor=PageCursor("before", first.taken_at, first.id))
        assert [a.id for a in before] == [a.id for a in prev]


@pytest.mark.parametrize("descending", [True, False])
def test_score_cursor_pages_match_offset_pages(descending: bool) -> None:
    conn = _cursor_library()

    def fetch(**kw):  # noqa: ANN003, ANN202
        return list_assets_by_score(conn, "sc", "m", variant_id="v", descending=descending, **kw)

    size = 6
    pages = [fetch(limit=size, offset=o) for o in range(0, 60, size)]
    for prev, cur in zip(pages, pages[1:], strict=False):
        (last, last_v), (first, first_v) = prev[-1], cur[0]
        after = fetch(limit=size, cursor=PageCursor("after", last_v, last.id))
        assert [a.id for a, _ in after] == [a.id for a, _ in cur]
        before = fetch(limit=size, cursor=PageCursor("before", first_v, first.id))
        assert [a.id for a, _ in before] == [a.id for a, _ in prev]


# ── View presets CRUD ─────────────────────────────────────────────────────────


def test_view_presets_crud() -> None:
    conn = _open_in_memory()
    assert list_view_presets(conn) == []
    assert get_view_preset(conn, 99999) is None
    assert delete_view_preset(conn, 99999) is False

    before = int(time.time())
    pid = upsert_view_preset(
        conn,
        "Zed",
        sort_by="aesthetic:aesthetic",
        favorited=1,
        min_score=7.0,
        max_score=None,
    )
    after = int(time.time())
    assert isinstance(pid, int) and pid > 0

    preset = get_view_preset(conn, pid)
    assert isinstance(preset, ViewPreset)
    assert preset.sort_by == "aesthetic:aesthetic"
    assert preset.favorited == 1
    assert preset.min_score == pytest.approx(7.0)
    assert preset.max_score is None
    assert before <= preset.created_at <= after
    assert before <= preset.updated_at <= after

    # Upsert on same name updates in place and keeps ID
    assert upsert_view_preset(conn, "Zed", sort_by="simple:default:sharpness") == pid
    assert get_view_preset(conn, pid).sort_by == "simple:default:sharpness"  # type: ignore[union-attr]

    # Listing is ordered alphabetically by name
    upsert_view_preset(conn, "Alpha")
    upsert_view_preset(conn, "Middle")
    assert [p.name for p in list_view_presets(conn)] == ["Alpha", "Middle", "Zed"]

    assert delete_view_preset(conn, pid) is True
    assert get_view_preset(conn, pid) is None
    assert [p.name for p in list_view_presets(conn)] == ["Alpha", "Middle"]
