"""Tests for cluster-related DB query helpers."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from takeout_rater.db.queries import (
    bulk_insert_cluster_members,
    count_clusters,
    delete_clustering_run,
    delete_clusters_by_method_params,
    get_cluster_info,
    get_cluster_member_hashes,
    get_cluster_members,
    get_clustering_run,
    insert_cluster,
    insert_clustering_run,
    list_all_phashes,
    list_clustering_runs,
    list_clusters_for_run,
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


# ---------------------------------------------------------------------------
# list_all_phashes
# ---------------------------------------------------------------------------


def test_list_all_phashes_ordering_and_algo_filter() -> None:
    conn = _open_in_memory()
    assert list_all_phashes(conn) == []

    id1 = _add_asset(conn, "p/a.jpg")
    id2 = _add_asset(conn, "p/b.jpg")
    id3 = _add_asset(conn, "p/c.jpg")
    # Insert out of asset_id order with mixed algorithms
    upsert_phash(conn, id3, "ccdd000000000000", algo="dhash16")
    upsert_phash(conn, id1, "aabb000000000000", algo="dhash")
    upsert_phash(conn, id2, "eeff000000000000", algo="dhash16")

    all_rows = list_all_phashes(conn)
    assert [r[0] for r in all_rows] == [id1, id2, id3]
    assert [r[1] for r in all_rows] == [
        "aabb000000000000",
        "eeff000000000000",
        "ccdd000000000000",
    ]
    assert [r[0] for r in list_all_phashes(conn, algo="dhash")] == [id1]
    assert [r[0] for r in list_all_phashes(conn, algo="dhash16")] == [id2, id3]


# ---------------------------------------------------------------------------
# Clusters, members, info, and member hashes
# ---------------------------------------------------------------------------


def test_cluster_insert_members_info_and_member_hashes() -> None:
    conn = _open_in_memory()
    assert count_clusters(conn) == 0
    assert get_cluster_info(conn, 999) is None
    assert get_cluster_members(conn, 999) == []
    assert get_cluster_member_hashes(conn, 999) == {}

    id_a = _add_asset(conn, "p/a.jpg")
    id_b = _add_asset(conn, "p/b.jpg")
    upsert_phash(conn, id_a, "aabb000000000000")  # id_b intentionally unhashed

    rid = insert_clustering_run(conn, "dhash_hamming", '{"threshold":20}')
    cid1 = insert_cluster(conn, "dhash_hamming", '{"threshold":20}', diameter=5.0, run_id=rid)
    cid2 = insert_cluster(conn, "dhash_hamming", None, run_id=rid)
    assert isinstance(cid1, int) and cid1 > 0 and cid1 != cid2
    assert count_clusters(conn) == 2

    info1 = get_cluster_info(conn, cid1)
    assert info1 is not None
    assert info1["cluster_id"] == cid1
    assert info1["method"] == "dhash_hamming"
    assert info1["params_json"] == '{"threshold":20}'
    assert info1["diameter"] == 5.0
    assert info1["run_id"] == rid
    assert isinstance(info1["created_at"], int)
    assert get_cluster_info(conn, cid2)["diameter"] is None  # type: ignore[index]

    # Insert non-representative before representative, and duplicate rows
    bulk_insert_cluster_members(conn, cid1, [(id_b, 2.5, 0), (id_a, 0.0, 1)])
    bulk_insert_cluster_members(conn, cid1, [(id_a, 0.0, 1)])  # duplicate ignored

    members = get_cluster_members(conn, cid1)
    assert len(members) == 2
    assert members[0][0].id == id_a and members[0][2] is True
    assert members[1][0].id == id_b and members[1][2] is False

    hashes = get_cluster_member_hashes(conn, cid1)
    assert hashes == {id_a: "aabb000000000000", id_b: None}


def test_list_clusters_with_representatives_sorted_by_size() -> None:
    conn = _open_in_memory()
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(5)]
    rid = insert_clustering_run(conn, "m", None)

    cid_small = insert_cluster(conn, "m", None, run_id=rid)
    bulk_insert_cluster_members(conn, cid_small, [(ids[3], None, 1), (ids[4], None, 0)])

    cid_large = insert_cluster(conn, "m", None, run_id=rid)
    bulk_insert_cluster_members(
        conn, cid_large, [(ids[0], None, 1), (ids[1], None, 0), (ids[2], None, 0)]
    )

    result = list_clusters_with_representatives(conn)
    assert [r["member_count"] for r in result] == [3, 2]


def test_delete_clusters_by_method_params() -> None:
    conn = _open_in_memory()
    id1 = _add_asset(conn, "p/a.jpg")
    id2 = _add_asset(conn, "p/b.jpg")
    id3 = _add_asset(conn, "p/c.jpg")
    rid = insert_clustering_run(conn, "dhash_hamming", None)

    cid_10 = insert_cluster(conn, "dhash_hamming", '{"threshold":10}', run_id=rid)
    cid_5 = insert_cluster(conn, "dhash_hamming", '{"threshold":5}', run_id=rid)
    cid_none = insert_cluster(conn, "test_method", None, run_id=rid)
    bulk_insert_cluster_members(conn, cid_10, [(id1, None, 1)])
    bulk_insert_cluster_members(conn, cid_5, [(id2, None, 1)])
    bulk_insert_cluster_members(conn, cid_none, [(id3, None, 1)])

    assert delete_clusters_by_method_params(conn, "dhash_hamming", '{"threshold":10}') == 1
    assert get_cluster_members(conn, cid_10) == []
    assert count_clusters(conn) == 2

    assert delete_clusters_by_method_params(conn, "test_method", None) == 1
    assert count_clusters(conn) == 1
    assert len(get_cluster_members(conn, cid_5)) == 1


# ---------------------------------------------------------------------------
# Clustering runs lifecycle
# ---------------------------------------------------------------------------


def test_clustering_runs_lifecycle() -> None:
    conn = _open_in_memory()
    assert list_clustering_runs(conn) == []
    assert get_clustering_run(conn, 999) is None
    assert delete_clustering_run(conn, 999) is False

    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(4)]
    rid1 = insert_clustering_run(conn, "dhash_hamming", '{"threshold":10}')
    rid2 = insert_clustering_run(conn, "dhash_hamming", '{"threshold":20}')
    assert rid1 > 0 and rid2 > 0 and rid1 != rid2
    assert list_clusters_for_run(conn, rid2) == []

    run1 = get_clustering_run(conn, rid1)
    assert run1 is not None
    assert run1["run_id"] == rid1
    assert run1["method"] == "dhash_hamming"
    assert run1["params_json"] == '{"threshold":10}'
    assert isinstance(run1["created_at"], int)

    cid1 = insert_cluster(conn, "dhash_hamming", '{"threshold":10}', run_id=rid1)
    bulk_insert_cluster_members(
        conn, cid1, [(ids[0], None, 1), (ids[1], None, 0), (ids[2], None, 0)]
    )
    cid2 = insert_cluster(conn, "dhash_hamming", '{"threshold":20}', run_id=rid2)
    bulk_insert_cluster_members(conn, cid2, [(ids[3], None, 1)])

    # Runs are listed most-recent first and include cluster counts
    runs = list_clustering_runs(conn)
    assert [r["run_id"] for r in runs] == [rid2, rid1]
    assert all(r["n_clusters"] == 1 for r in runs)

    # list_clusters_for_run is scoped to the requested run
    r1_clusters = list_clusters_for_run(conn, rid1)
    assert len(r1_clusters) == 1
    assert r1_clusters[0]["cluster_id"] == cid1
    assert r1_clusters[0]["member_count"] == 3

    # Deleting rid1 cascades its clusters/members while leaving rid2 untouched
    assert delete_clustering_run(conn, rid1) is True
    assert get_clustering_run(conn, rid1) is None
    assert get_cluster_members(conn, cid1) == []
    assert count_clusters(conn) == 1
    assert len(get_cluster_members(conn, cid2)) == 1
