"""Tests for the CLIP embedding-map endpoint and builder.

Covers:
- load_clip_embeddings_with_relpaths DB query
- build_embedding_map with small synthetic data
- /api/clip/embedding-map endpoints (background build, progress, cancel)
"""

from __future__ import annotations

import struct
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    load_clip_embeddings_with_relpaths,
)
from takeout_rater.ui.app import create_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DIM = 768


def _make_embedding(seed: int = 0) -> bytes:
    """Create a deterministic normalised 768-dim float32 embedding blob."""
    import numpy as np

    rng = np.random.RandomState(seed)
    vec = rng.randn(_DIM).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return struct.pack(f"{_DIM}f", *vec)


def _setup_db(tmp_path: Path):
    from takeout_rater.db.connection import open_library_db

    return open_library_db(tmp_path)


def _insert_asset(conn, relpath: str = "photo.jpg") -> int:
    now = int(time.time())
    cur = conn.execute(
        "INSERT INTO assets (relpath, filename, ext, indexed_at) VALUES (?, ?, ?, ?)",
        (relpath, relpath, ".jpg", now),
    )
    conn.commit()
    return cur.lastrowid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_conn(tmp_path: Path):
    return _setup_db(tmp_path)


@pytest.fixture()
def client_with_db(tmp_path: Path) -> TestClient:
    from takeout_rater.db.connection import open_library_db

    conn = open_library_db(tmp_path)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    return TestClient(app, follow_redirects=False)


# ---------------------------------------------------------------------------
# DB query: load_clip_embeddings_with_relpaths
# ---------------------------------------------------------------------------


class TestLoadClipEmbeddingsWithRelpaths:
    def test_empty(self, db_conn) -> None:
        rows = load_clip_embeddings_with_relpaths(db_conn)
        assert rows == []

    def test_returns_asset_id_blob_relpath(self, db_conn) -> None:
        aid = _insert_asset(db_conn, "Photos/img.jpg")
        blob = _make_embedding(0)
        bulk_upsert_clip_embeddings(db_conn, [(aid, blob)])

        rows = load_clip_embeddings_with_relpaths(db_conn)
        assert len(rows) == 1
        got_id, got_blob, got_relpath = rows[0]
        assert got_id == aid
        assert got_blob == blob
        assert got_relpath == "Photos/img.jpg"

    def test_ordered_by_asset_id(self, db_conn) -> None:
        a1 = _insert_asset(db_conn, "a.jpg")
        a2 = _insert_asset(db_conn, "b.jpg")
        a3 = _insert_asset(db_conn, "c.jpg")
        bulk_upsert_clip_embeddings(
            db_conn,
            [(a1, _make_embedding(1)), (a3, _make_embedding(3)), (a2, _make_embedding(2))],
        )
        rows = load_clip_embeddings_with_relpaths(db_conn)
        ids = [r[0] for r in rows]
        assert ids == sorted(ids)


# ---------------------------------------------------------------------------
# build_embedding_map unit tests
# ---------------------------------------------------------------------------


class TestBuildEmbeddingMap:
    def test_empty_input(self) -> None:
        from takeout_rater.clustering.embedding_map import build_embedding_map

        result = build_embedding_map([])
        assert result == {
            "points": [],
            "clusters": [],
            "total": 0,
            "params": {"clustering_method": "kmeans", "max_clusters": 24},
        }


class TestHdbscanMemory:
    @pytest.mark.parametrize(("n", "expected"), [(20, 2), (3000, 15)])
    def test_neighbour_count_does_not_grow_with_library(
        self, monkeypatch: pytest.MonkeyPatch, n: int, expected: int
    ) -> None:
        """HDBSCAN stores n * min_samples neighbours, so min_samples must stay small."""
        import numpy as np
        import sklearn.cluster

        from takeout_rater.clustering.embedding_map import _cluster_coords

        used = []
        original = sklearn.cluster.HDBSCAN

        def _recording(**kwargs):
            used.append(kwargs.get("min_samples"))
            return original(**kwargs)

        monkeypatch.setattr(sklearn.cluster, "HDBSCAN", _recording)
        coords = np.random.RandomState(0).randn(n, 3)
        labels, _ = _cluster_coords(coords, "hdbscan", max_clusters=10)
        assert len(labels) == n
        assert used == [expected]


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------


def _fake_map(total: int = 1, **params) -> dict:
    params = {"clustering_method": "kmeans", "max_clusters": 24} | params
    points = [
        {"asset_id": i + 1, "x": float(i), "y": 0.0, "z": 0.0, "cluster_id": 0, "relpath": "a.jpg"}
        for i in range(total)
    ]
    return {"points": points, "clusters": [], "total": total, "params": params}


def _wait_until_idle(client: TestClient, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/api/clip/embedding-map/progress").json()
        if not state["active"]:
            return state
        time.sleep(0.01)
    raise AssertionError("map build did not finish")


class _HeldBuild:
    """Replaces build_embedding_map with one that waits at the layout step."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.running = threading.Event()
        self.release = threading.Event()
        monkeypatch.setattr("takeout_rater.api.clip_routes.build_embedding_map", self._build)

    def _build(self, rows, progress, clustering_method, max_clusters) -> dict:
        progress.begin("layout")
        progress.epoch(1, 200)
        self.running.set()
        while not self.release.wait(0.01):
            progress.epoch(2, 200)
        return _fake_map(clustering_method=clustering_method, max_clusters=max_clusters)


class TestEmbeddingMapEndpoint:
    def test_empty_library(self, client_with_db: TestClient) -> None:
        assert client_with_db.get("/api/clip/embedding-map").status_code == 404
        assert client_with_db.post("/api/clip/embedding-map/build").status_code == 202
        state = _wait_until_idle(client_with_db)
        assert state["error"] is None
        assert state["has_result"] is True
        data = client_with_db.get("/api/clip/embedding-map").json()
        assert (data["total"], data["points"], data["clusters"]) == (0, [], [])

    def test_no_library_returns_503(self) -> None:
        client = TestClient(create_app(None, None), follow_redirects=False)
        assert client.get("/api/clip/embedding-map").status_code == 503
        assert client.post("/api/clip/embedding-map/build").status_code == 503

    def test_progress_before_any_build(self, client_with_db: TestClient) -> None:
        state = client_with_db.get("/api/clip/embedding-map/progress").json()
        assert state["active"] is False
        assert state["has_result"] is False

    def test_build_runs_without_a_waiting_request(
        self, client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held = _HeldBuild(monkeypatch)
        body = {"clustering_method": "hdbscan", "max_clusters": 7}
        assert client_with_db.post("/api/clip/embedding-map/build", json=body).status_code == 202
        assert held.running.wait(5)

        # Any later page load sees the running build.
        state = client_with_db.get("/api/clip/embedding-map/progress").json()
        assert state["active"] is True
        assert "Arranging photos" in state["message"]
        assert state["eta_seconds"] is not None
        assert client_with_db.post("/api/clip/embedding-map/build").status_code == 409

        held.release.set()
        assert _wait_until_idle(client_with_db)["has_result"] is True
        assert client_with_db.get("/api/clip/embedding-map").json()["params"] == body

    def test_cancel_keeps_previous_map(
        self, client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert client_with_db.post("/api/clip/embedding-map/cancel").status_code == 404
        previous = _fake_map()
        client_with_db.app.state.clip_embedding_map = previous
        held = _HeldBuild(monkeypatch)
        client_with_db.post("/api/clip/embedding-map/build")
        assert held.running.wait(5)
        assert client_with_db.post("/api/clip/embedding-map/cancel").status_code == 200
        state = _wait_until_idle(client_with_db)
        assert state["cancelled"] is True
        assert state["error"] is None
        assert client_with_db.app.state.clip_embedding_map is previous

    def test_failure_is_reported(
        self, client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fail(*_args, **_kwargs):
            raise RuntimeError("out of memory")

        monkeypatch.setattr("takeout_rater.api.clip_routes.build_embedding_map", _fail)
        client_with_db.post("/api/clip/embedding-map/build")
        assert _wait_until_idle(client_with_db)["error"] == "out of memory"

    def test_library_change_drops_map_and_late_result(
        self, client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from takeout_rater.api.jobs import cancel_all_jobs

        app = client_with_db.app
        app.state.clip_embedding_map = _fake_map()
        # A build that only stops after the library was already replaced.
        running, release = threading.Event(), threading.Event()

        def _slow(*_args, **_kwargs) -> dict:
            running.set()
            release.wait(5)
            return _fake_map()

        monkeypatch.setattr("takeout_rater.api.clip_routes.build_embedding_map", _slow)
        client_with_db.post("/api/clip/embedding-map/build")
        assert running.wait(5)
        job = app.state.jobs["embedding_map"]
        assert cancel_all_jobs(app, wait_seconds=0) == ["embedding_map"]
        assert app.state.clip_embedding_map is None
        release.set()
        deadline = time.monotonic() + 5
        while job.running and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not job.running
        assert app.state.clip_embedding_map is None

    def test_siglip2_embedding_map_build_and_dim_inference(
        self, client_with_db: TestClient, tmp_path: Path
    ) -> None:
        import numpy as np

        from takeout_rater.clustering.embedding_map import build_embedding_map
        from takeout_rater.db.connection import open_library_db
        from takeout_rater.db.queries import bulk_upsert_image_embeddings, upsert_asset
        from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

        rng = np.random.default_rng(7)
        rows = []
        db_rows = []
        conn = open_library_db(tmp_path)
        try:
            for i in range(6):
                aid = upsert_asset(
                    conn,
                    {
                        "relpath": f"Photos/s2_{i}.jpg",
                        "filename": f"s2_{i}.jpg",
                        "ext": ".jpg",
                        "size_bytes": 100,
                        "sha256": f"{i:064x}",
                    },
                )
                vec = rng.standard_normal(1152).astype("<f4")
                vec /= np.linalg.norm(vec)
                blob = vec.tobytes()
                rows.append((aid, blob, f"Photos/s2_{i}.jpg"))
                db_rows.append((aid, blob))
            bulk_upsert_image_embeddings(conn, SIGLIP2_MODEL_KEY, db_rows)
        finally:
            conn.close()

        direct = build_embedding_map(rows, clustering_method="kmeans", max_clusters=2)
        assert direct["total"] == 6
        assert len(direct["points"]) == 6

        resp = client_with_db.post(
            "/api/clip/embedding-map/build",
            json={"clustering_method": "kmeans", "max_clusters": 2, "embedding_model": "siglip2"},
        )
        assert resp.status_code == 202
        state = _wait_until_idle(client_with_db)
        assert state["error"] is None
        data = client_with_db.get("/api/clip/embedding-map").json()
        assert data["total"] == 6
        assert data["embedding_model"] == "siglip2"
