"""Tests for CLIP and SigLIP 2 embedding cluster builders."""

from __future__ import annotations

import math
import sqlite3
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import takeout_rater.api.jobs as jobs_mod
from takeout_rater.clustering.clip_builder import build_clip_clusters, build_siglip2_clusters
from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    bulk_upsert_image_embeddings,
    count_clusters,
    get_cluster_info,
    get_cluster_members,
    list_clustering_runs,
    upsert_asset,
)
from takeout_rater.db.schema import migrate
from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY
from takeout_rater.ui.app import create_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DIM = 768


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


def _pack(vec: np.ndarray) -> bytes:
    vec = vec.astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return struct.pack(f"{len(vec)}f", *vec)


def _make_embedding(seed: int = 0, dim: int = _DIM) -> bytes:
    rng = np.random.RandomState(seed)
    return _pack(rng.randn(dim))


def _make_similar_embedding(base_blob: bytes, noise_scale: float = 0.01) -> bytes:
    base = np.array(struct.unpack(f"{_DIM}f", base_blob), dtype=np.float32)
    rng = np.random.RandomState(42)
    return _pack(base + rng.randn(_DIM).astype(np.float32) * noise_scale)


def _add_asset_with_embedding(conn: sqlite3.Connection, relpath: str, embedding: bytes) -> int:
    asset_id = _add_asset(conn, relpath)
    bulk_upsert_clip_embeddings(conn, [(asset_id, embedding)])
    return asset_id


# ---------------------------------------------------------------------------
# build_clip_clusters
# ---------------------------------------------------------------------------


def test_build_clip_empty_and_invalid_metric() -> None:
    conn = _open_in_memory()
    _add_asset(conn, "p/a.jpg")
    assert build_clip_clusters(conn) == (0, 0)
    assert count_clusters(conn) == 0

    with pytest.raises(ValueError, match="Unsupported metric"):
        build_clip_clusters(conn, metric="unknown")


def test_build_clip_grouping_metadata_and_run_independence() -> None:
    conn = _open_in_memory()
    blob_a = _make_embedding(0)
    blob_a_sim = _make_similar_embedding(blob_a, noise_scale=0.01)
    blob_diff = _make_embedding(100)

    a1 = _add_asset_with_embedding(conn, "p/a.jpg", blob_a)
    a2 = _add_asset_with_embedding(conn, "p/b.jpg", blob_a_sim)
    _add_asset_with_embedding(conn, "p/c.jpg", blob_diff)

    n_clusters, n_skipped = build_clip_clusters(conn, metric="cosine", threshold=0.90)
    assert (n_clusters, n_skipped) == (1, 0)
    assert count_clusters(conn) == 1

    info = get_cluster_info(conn, 1)
    assert info is not None
    assert info["method"] == "clip_embedding"
    assert info["diameter"] is not None and 0.0 <= info["diameter"] < 0.1

    members = get_cluster_members(conn, 1)
    assert {a.id for a, _d, _r in members} == {a1, a2}
    assert all(dist is not None for _a, dist, _r in members)

    # Second run creates an independent cluster run
    assert build_clip_clusters(conn, metric="cosine", threshold=0.90) == (1, 0)
    assert count_clusters(conn) == 2


@pytest.mark.parametrize(
    ("metric", "threshold"),
    [("cosine", 0.90), ("euclidean", 0.45), ("combined", 0.46)],
)
def test_build_clip_supported_metrics(metric: str, threshold: float) -> None:
    conn = _open_in_memory()
    base = _make_embedding(0)
    sim = _make_similar_embedding(base, noise_scale=0.01)
    _add_asset_with_embedding(conn, "p/a.jpg", base)
    _add_asset_with_embedding(conn, "p/b.jpg", sim)
    _add_asset_with_embedding(conn, "p/c.jpg", _make_embedding(100))

    n_clusters, n_skipped = build_clip_clusters(conn, metric=metric, threshold=threshold)
    assert (n_clusters, n_skipped) == (1, 0)
    assert len(get_cluster_members(conn, 1)) == 2


def test_build_clip_size_bounds_and_n_skipped() -> None:
    conn = _open_in_memory()
    blob = _make_embedding(0)
    _add_asset_with_embedding(conn, "p/a.jpg", blob)
    _add_asset_with_embedding(conn, "p/b.jpg", blob)

    # Pair filtered by min_cluster_size=3; allowed by max_cluster_size=2
    assert build_clip_clusters(conn, metric="cosine", threshold=0.90, min_cluster_size=3) == (0, 0)
    assert build_clip_clusters(conn, metric="cosine", threshold=0.90, max_cluster_size=2) == (1, 0)

    # Adding a 3rd identical item creates a size-3 component skipped by max_cluster_size=2
    _add_asset_with_embedding(conn, "p/c.jpg", blob)
    assert build_clip_clusters(conn, metric="cosine", threshold=0.90, max_cluster_size=2) == (0, 1)
    assert list_clustering_runs(conn)[0]["n_skipped"] == 1


def test_build_clip_progress_callbacks() -> None:
    # With a cluster: all three progress callbacks fire and finish at done == total
    conn = _open_in_memory()
    blob = _make_embedding(0)
    _add_asset_with_embedding(conn, "p/a.jpg", blob)
    _add_asset_with_embedding(conn, "p/b.jpg", blob)

    prog: list[tuple[int, int]] = []
    post: list[tuple[int, int]] = []
    save: list[tuple[int, int]] = []
    build_clip_clusters(
        conn,
        metric="cosine",
        threshold=0.90,
        on_progress=lambda d, t: prog.append((d, t)),
        on_post_progress=lambda d, t: post.append((d, t)),
        on_save_progress=lambda d, t: save.append((d, t)),
    )
    for calls in (prog, post, save):
        assert len(calls) > 0
        assert calls[-1][0] == calls[-1][1]

    # Without multi-member components: on_post_progress is not called
    conn_empty = _open_in_memory()
    _add_asset_with_embedding(conn_empty, "p/a.jpg", _make_embedding(0))
    _add_asset_with_embedding(conn_empty, "p/b.jpg", _make_embedding(100))
    post_empty: list[tuple[int, int]] = []
    build_clip_clusters(
        conn_empty,
        metric="cosine",
        threshold=0.9999,
        on_post_progress=lambda d, t: post_empty.append((d, t)),
    )
    assert post_empty == []


def test_build_clip_single_linkage_vs_complete_linkage() -> None:
    """Single-linkage chains A-B-C; complete-linkage splits A-C when cos(A,C) < threshold."""

    def _unit_at_angle(deg: float) -> bytes:
        vec = np.zeros(_DIM, dtype=np.float32)
        rad = math.radians(deg)
        vec[0] = math.cos(rad)
        vec[1] = math.sin(rad)
        return _pack(vec)

    # cos(A,B) = cos(B,C) = cos(20°) ≈ 0.9397 >= 0.90; cos(A,C) = cos(40°) ≈ 0.7660 < 0.90
    blobs = [_unit_at_angle(0.0), _unit_at_angle(20.0), _unit_at_angle(40.0)]

    conn_sl = _open_in_memory()
    for i, blob in enumerate(blobs):
        _add_asset_with_embedding(conn_sl, f"p/{i}.jpg", blob)
    assert build_clip_clusters(conn_sl, metric="cosine", threshold=0.90, single_linkage=True) == (
        1,
        0,
    )
    assert len(get_cluster_members(conn_sl, 1)) == 3

    conn_cl = _open_in_memory()
    for i, blob in enumerate(blobs):
        _add_asset_with_embedding(conn_cl, f"p/{i}.jpg", blob)
    assert build_clip_clusters(conn_cl, metric="cosine", threshold=0.90, single_linkage=False) == (
        1,
        0,
    )
    assert len(get_cluster_members(conn_cl, 1)) == 2


# ---------------------------------------------------------------------------
# SigLIP 2 embedding clustering
# ---------------------------------------------------------------------------


def test_build_siglip2_clusters_empty_and_grouping() -> None:
    conn = _open_in_memory()
    assert build_siglip2_clusters(conn) == (0, 0)

    a1 = _add_asset(conn, "p/a1.jpg")
    a2 = _add_asset(conn, "p/a2.jpg")
    a3 = _add_asset(conn, "p/a3.jpg")
    emb_same = _make_embedding(42, dim=1152)
    emb_diff = _make_embedding(999, dim=1152)
    bulk_upsert_image_embeddings(
        conn, SIGLIP2_MODEL_KEY, [(a1, emb_same), (a2, emb_same), (a3, emb_diff)]
    )

    assert build_siglip2_clusters(conn, metric="cosine", threshold=0.85) == (1, 0)

    runs = list_clustering_runs(conn)
    assert len(runs) == 1 and runs[0]["method"] == "siglip2_embedding"
    info = get_cluster_info(conn, 1)
    assert info is not None
    assert info["method"] == "siglip2_embedding"
    assert abs(info["diameter"]) < 1e-4
    assert {a.id for a, _d, _r in get_cluster_members(conn, 1)} == {a1, a2}


def test_siglip2_cluster_job_api_and_ui_rendering(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    ids = [_add_asset(conn, f"p/img{i}.jpg") for i in range(2)]
    emb = _make_embedding(7, dim=1152)
    bulk_upsert_image_embeddings(conn, SIGLIP2_MODEL_KEY, [(aid, emb) for aid in ids])
    conn.commit()

    app = create_app(photos_dir, conn, db_root=db_root)
    client = TestClient(app, follow_redirects=False)

    page = client.get("/clusterings")
    assert page.status_code == 200
    assert 'id="cluster-method-siglip2"' in page.text

    threads: list[threading.Thread] = []
    orig_thread = threading.Thread

    class _Track(orig_thread):
        def start(self) -> None:
            threads.append(self)
            super().start()

    jobs_mod.threading.Thread = _Track  # type: ignore[assignment]
    try:
        resp = client.post(
            "/api/jobs/cluster/start",
            json={"method": "siglip2", "clip_metric": "cosine", "clip_threshold": 0.85},
        )
        assert resp.status_code == 200
    finally:
        jobs_mod.threading.Thread = orig_thread  # type: ignore[assignment]

    threads[0].join(timeout=10)
    job = app.state.jobs["cluster"]  # type: ignore[union-attr]
    assert job.error is None and job.done is True
    assert "SigLIP 2 clustering complete" in job.message

    assert "SigLIP 2" in client.get("/clusterings").text
    assert "SigLIP 2" in client.get("/clusterings/1").text
    detail_html = client.get("/clusters/1").text
    assert "cos-dist" in detail_html and "sim=" in detail_html
    conn.close()
