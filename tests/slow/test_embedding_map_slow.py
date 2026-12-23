"""Slow embedding-map tests.

Excluded from the default test run (--ignore=tests/slow) because these tests
exercise the full UMAP pipeline.
"""

from __future__ import annotations

import struct
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.queries import bulk_upsert_clip_embeddings
from takeout_rater.ui.app import create_app

_DIM = 768


def _make_embedding(seed: int = 0) -> bytes:
    """Create a deterministic normalised 768-dim float32 embedding blob."""
    import numpy as np

    rng = np.random.RandomState(seed)
    vec = rng.randn(_DIM).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return struct.pack(f"{_DIM}f", *vec)


def _insert_asset(conn, relpath: str = "photo.jpg") -> int:
    now = int(time.time())
    cur = conn.execute(
        "INSERT INTO assets (relpath, filename, ext, indexed_at) VALUES (?, ?, ?, ?)",
        (relpath, relpath, ".jpg", now),
    )
    conn.commit()
    return cur.lastrowid


def test_single_point() -> None:
    from takeout_rater.clustering.embedding_map import build_embedding_map

    blob = _make_embedding(0)
    rows = [(1, blob, "a.jpg")]
    result = build_embedding_map(rows)
    assert result["total"] == 1
    assert len(result["points"]) == 1
    pt = result["points"][0]
    assert pt["asset_id"] == 1
    assert pt["relpath"] == "a.jpg"
    assert "x" in pt and "y" in pt and "z" in pt
    assert "cluster_id" in pt
    assert len(result["clusters"]) >= 1


def test_few_points_skips_umap() -> None:
    from takeout_rater.clustering.embedding_map import build_embedding_map

    n = 5
    rows = [(i + 1, _make_embedding(i), f"img{i}.jpg") for i in range(n)]
    result = build_embedding_map(rows)
    assert result["total"] == n
    for pt in result["points"]:
        assert "x" in pt and "y" in pt and "z" in pt


def test_many_points_full_pipeline() -> None:
    """With enough points UMAP runs; output shape and keys are correct."""
    from takeout_rater.clustering.embedding_map import build_embedding_map

    n = 30
    rows = [(i + 1, _make_embedding(i), f"img{i}.jpg") for i in range(n)]
    result = build_embedding_map(rows)
    assert result["total"] == n
    assert len(result["points"]) == n
    for pt in result["points"]:
        assert {"asset_id", "x", "y", "z", "cluster_id", "relpath"} <= pt.keys()
    for cl in result["clusters"]:
        assert cl["representative_asset_id"] is not None
        assert cl["size"] > 0


def test_max_clusters_caps_kmeans() -> None:
    from takeout_rater.clustering.embedding_map import build_embedding_map

    n = 25
    rows = [(i + 1, _make_embedding(i), f"img{i}.jpg") for i in range(n)]
    result = build_embedding_map(rows, max_clusters=3)
    assert result["params"]["max_clusters"] == 3
    assert len(result["clusters"]) <= 3


def test_hdbscan_method() -> None:
    from takeout_rater.clustering.embedding_map import build_embedding_map

    n = 25
    rows = [(i + 1, _make_embedding(i), f"img{i}.jpg") for i in range(n)]
    result = build_embedding_map(rows, clustering_method="hdbscan", max_clusters=4)
    assert result["params"] == {
        "clustering_method": "hdbscan",
        "max_clusters": 4,
    }
    assert result["total"] == n
    assert len(result["points"]) == n
    non_noise = [cl for cl in result["clusters"] if cl["cluster_id"] >= 0]
    assert len(non_noise) <= 4


def test_umap_reports_every_epoch_and_can_be_cancelled() -> None:
    from takeout_rater.clustering.embedding_map import build_embedding_map
    from takeout_rater.clustering.embedding_map_progress import BuildCancelled, BuildProgress

    epochs: list[tuple[int, int]] = []

    class _Recorder(BuildProgress):
        def epoch(self, done: int, total: int) -> None:
            epochs.append((done, total))
            super().epoch(done, total)

    rows = [(i, _make_embedding(i), f"{i}.jpg") for i in range(30)]
    build_embedding_map(rows, _Recorder(n=30))
    total = epochs[0][1]
    assert epochs == [(i, total) for i in range(1, total + 1)]

    epochs.clear()
    with pytest.raises(BuildCancelled):
        build_embedding_map(rows, _Recorder(n=30, should_cancel=lambda: len(epochs) >= 5))
    assert len(epochs) == 5


def test_overlapping_builds_keep_their_own_epoch_tracking() -> None:
    """A build that ends must not stop the tracking of one that still runs."""
    import umap.layouts as layouts

    from takeout_rater.clustering.embedding_map import _track_umap_epochs

    old_entered, new_entered, old_left = (threading.Event() for _ in range(3))
    seen: dict[str, list[int]] = {"old": [], "new": []}

    def _old() -> None:
        with _track_umap_epochs(lambda done, _total: seen["old"].append(done)):
            old_entered.set()
            assert new_entered.wait(5)
            list(layouts.tqdm(range(2)))
        old_left.set()

    def _new() -> None:
        assert old_entered.wait(5)
        with _track_umap_epochs(lambda done, _total: seen["new"].append(done)):
            new_entered.set()
            assert old_left.wait(5)
            list(layouts.tqdm(range(3)))

    threads = [threading.Thread(target=target) for target in (_old, _new)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert seen == {"old": [1, 2], "new": [1, 2, 3]}


@pytest.mark.parametrize("method", ["kmeans", "hdbscan"])
def test_recluster_matches_full_build(method: str) -> None:
    from takeout_rater.clustering.embedding_map import (
        build_embedding_map,
        recluster_embedding_map,
    )

    rows = [(i, _make_embedding(i), f"{i}.jpg") for i in range(40)]
    first = build_embedding_map(rows)
    full = build_embedding_map(rows, clustering_method=method, max_clusters=4)
    assert recluster_embedding_map(first, None, method, 4) == full


def _client_with_photos(tmp_path: Path, n: int) -> TestClient:
    from takeout_rater.db.connection import open_library_db

    conn = open_library_db(tmp_path)
    rows = [(_insert_asset(conn, f"img{i}.jpg"), _make_embedding(i)) for i in range(n)]
    bulk_upsert_clip_embeddings(conn, rows)
    return TestClient(create_app(tmp_path, conn, db_root=tmp_path), follow_redirects=False)


def _build(client: TestClient, **body) -> dict:
    assert client.post("/api/clip/embedding-map/build", json=body).status_code == 202
    deadline = time.monotonic() + 120
    while (state := client.get("/api/clip/embedding-map/progress").json())["active"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert state["error"] is None
    return client.get("/api/clip/embedding-map").json()


def test_build_endpoint_returns_points(tmp_path: Path) -> None:
    client = _client_with_photos(tmp_path, 20)
    data = _build(client)
    assert data["total"] == len(data["points"]) == 20
    assert len(data["clusters"]) >= 1
    assert data["params"] == {"clustering_method": "kmeans", "max_clusters": 24}
    assert (tmp_path / "takeout-rater" / "embedding-map-timings.json").exists()


def test_only_changed_photos_trigger_a_new_projection(tmp_path: Path, monkeypatch) -> None:
    from takeout_rater.api import clip_routes

    client = _client_with_photos(tmp_path, 20)
    full_builds = []
    original = clip_routes.build_embedding_map

    def _counted(*args, **kwargs):
        full_builds.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(clip_routes, "build_embedding_map", _counted)
    _build(client)
    data = _build(client, clustering_method="hdbscan", max_clusters=3)
    assert len(full_builds) == 1
    assert data["params"] == {"clustering_method": "hdbscan", "max_clusters": 3}

    conn = client.app.state.db_conn
    bulk_upsert_clip_embeddings(conn, [(_insert_asset(conn, "new.jpg"), _make_embedding(99))])
    assert _build(client)["total"] == 21
    assert len(full_builds) == 2
