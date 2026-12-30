"""Tests for the pHash-based cluster builder."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from takeout_rater.clustering.builder import build_clusters, hamming_distance_int
from takeout_rater.db.queries import (
    count_clusters,
    get_cluster_info,
    get_cluster_members,
    list_clustering_runs,
    list_clusters_with_representatives,
    upsert_asset,
    upsert_phash,
)
from takeout_rater.db.schema import migrate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _add_asset_with_phash(conn: sqlite3.Connection, relpath: str, phash_hex: str) -> int:
    asset_id = _add_asset(conn, relpath)
    upsert_phash(conn, asset_id, phash_hex)
    return asset_id


# ---------------------------------------------------------------------------
# hamming_distance_int
# ---------------------------------------------------------------------------


def test_hamming_distance_int() -> None:
    assert hamming_distance_int(0, 0) == 0
    assert hamming_distance_int(0xDEADBEEF, 0xDEADBEEF) == 0
    assert hamming_distance_int(0, 1) == 1
    assert hamming_distance_int(0, 2) == 1
    assert hamming_distance_int(0, 0xFFFFFFFFFFFFFFFF) == 64
    a, b = 0xABCDEF0123456789, 0x123456789ABCDEF0
    assert hamming_distance_int(a, b) == hamming_distance_int(b, a)


# ---------------------------------------------------------------------------
# build_clusters
# ---------------------------------------------------------------------------


def test_build_clusters_empty_and_threshold_boundaries() -> None:
    # No phashes
    conn = _open_in_memory()
    _add_asset(conn, "p/a.jpg")
    assert build_clusters(conn) == (0, 0)
    assert count_clusters(conn) == 0

    # Maximally different hashes -> no cluster
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", "ffffffffffffffff")
    assert build_clusters(conn, threshold=10) == (0, 0)

    # 11-bit difference (0x7FF) -> excluded at threshold=10, included at threshold=11
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", f"{0x7FF:016x}")
    assert build_clusters(conn, threshold=10) == (0, 0)
    assert build_clusters(conn, threshold=11) == (1, 0)

    # Two near-duplicates + one unrelated -> 1 cluster of size 2
    conn = _open_in_memory()
    a1 = _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    a2 = _add_asset_with_phash(conn, "p/b.jpg", "0000000000000001")
    _add_asset_with_phash(conn, "p/c.jpg", "ffffffffffffffff")
    assert build_clusters(conn, threshold=5) == (1, 0)
    assert {a.id for a, _d, _r in get_cluster_members(conn, 1)} == {a1, a2}


def test_build_clusters_members_representative_diameter_and_independence() -> None:
    # Identical hashes -> diameter 0.0
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "aabbccdd11223344")
    _add_asset_with_phash(conn, "p/b.jpg", "aabbccdd11223344")
    assert build_clusters(conn, threshold=10) == (1, 0)
    assert get_cluster_info(conn, 1)["diameter"] == 0.0  # type: ignore[index]

    # 1-bit difference -> diameter 1.0, lowest asset_id is representative, runs independent
    conn = _open_in_memory()
    id_a = _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    id_b = _add_asset_with_phash(conn, "p/b.jpg", "0000000000000001")
    assert id_a < id_b

    assert build_clusters(conn, threshold=5) == (1, 0)
    assert get_cluster_info(conn, 1)["diameter"] == 1.0  # type: ignore[index]

    members = get_cluster_members(conn, 1)
    assert len(members) == 2
    reps = [a for a, _d, is_rep in members if is_rep]
    assert len(reps) == 1 and reps[0].id == id_a

    rows = list_clusters_with_representatives(conn)
    assert len(rows) == 1
    assert rows[0]["member_count"] == 2
    assert rows[0]["rep_filename"] == "a.jpg"
    assert rows[0]["diameter"] == 1.0

    # Running again creates a second independent run
    assert build_clusters(conn, threshold=5) == (1, 0)
    assert count_clusters(conn) == 2


def test_build_clusters_complete_linkage_prevents_chaining() -> None:
    """A-B (10 bits) and A-C (10 bits) are within threshold=10, but B-C (20 bits) is not."""
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", f"{0x3FF:016x}")
    _add_asset_with_phash(conn, "p/c.jpg", f"{0xFFC00:016x}")

    assert build_clusters(conn, threshold=10) == (1, 0)
    assert count_clusters(conn) == 1
    assert len(get_cluster_members(conn, 1)) == 2


def test_build_clusters_size_bounds_and_n_skipped() -> None:
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", "0000000000000000")

    assert build_clusters(conn, threshold=5, min_cluster_size=3) == (0, 0)
    assert build_clusters(conn, threshold=5, max_cluster_size=2) == (1, 0)

    # 3 identical hashes -> component of size 3 skipped when max_cluster_size=2
    _add_asset_with_phash(conn, "p/c.jpg", "0000000000000000")
    assert build_clusters(conn, threshold=5, max_cluster_size=2) == (0, 1)
    assert list_clustering_runs(conn)[0]["n_skipped"] == 1


def test_build_clusters_progress_callbacks() -> None:
    conn = _open_in_memory()
    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", "0000000000000001")

    prog: list[tuple[int, int]] = []
    post: list[tuple[int, int]] = []
    save: list[tuple[int, int]] = []
    build_clusters(
        conn,
        threshold=5,
        on_progress=lambda d, t: prog.append((d, t)),
        on_post_progress=lambda d, t: post.append((d, t)),
        on_save_progress=lambda d, t: save.append((d, t)),
    )
    for calls in (prog, post, save):
        assert len(calls) > 0
        assert calls[-1][0] == calls[-1][1]

    # When no multi-member components exist, on_post_progress is not called
    conn_none = _open_in_memory()
    _add_asset_with_phash(conn_none, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn_none, "p/b.jpg", "ffffffffffffffff")
    post_none: list[tuple[int, int]] = []
    build_clusters(conn_none, threshold=5, on_post_progress=lambda d, t: post_none.append((d, t)))
    assert post_none == []


def test_list_clusters_with_representatives_empty_and_pagination() -> None:
    conn = _open_in_memory()
    assert list_clusters_with_representatives(conn) == []

    _add_asset_with_phash(conn, "p/a.jpg", "0000000000000000")
    _add_asset_with_phash(conn, "p/b.jpg", "0000000000000001")
    _add_asset_with_phash(conn, "p/c.jpg", "7777777777777777")
    _add_asset_with_phash(conn, "p/d.jpg", "7777777777777778")
    build_clusters(conn, threshold=5)

    p1 = list_clusters_with_representatives(conn, limit=1, offset=0)
    p2 = list_clusters_with_representatives(conn, limit=1, offset=1)
    assert len(p1) == 1 and len(p2) == 1
    assert p1[0]["cluster_id"] != p2[0]["cluster_id"]
