"""Tests for face detection DB queries, clustering, detector, and API/UI endpoints."""

from __future__ import annotations

import sqlite3
import struct
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.queries import (
    bulk_insert_face_embeddings,
    clear_face_detection_data,
    count_face_embeddings,
    count_faces_for_asset,
    delete_face_cluster_run,
    delete_face_detection_run,
    finish_face_detection_run,
    get_asset_faces,
    get_face_cluster_assets,
    get_face_cluster_label,
    get_latest_face_detection_run_id,
    insert_face_detection_run,
    list_asset_ids_without_face_detection,
    list_face_cluster_runs,
    list_face_clusters_for_run,
    list_face_detection_runs,
    rename_face_cluster,
    replace_assets_face_attributes,
    upsert_asset,
)
from takeout_rater.db.schema import migrate
from takeout_rater.faces.align import patch_insightface_face_align
from takeout_rater.faces.clustering import cluster_faces
from takeout_rater.faces.detector import EMBEDDING_DIM, FaceDetector
from takeout_rater.ui.app import create_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_db() -> sqlite3.Connection:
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
            "title": Path(relpath).stem,
            "indexed_at": int(time.time()),
        },
    )


def _make_embedding(seed: float = 0.5) -> bytes:
    """Create a deterministic normalized 512-d embedding packed as a binary blob."""
    rng = np.random.RandomState(int(seed * 1000))
    vec = rng.randn(EMBEDDING_DIM).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return struct.pack(f"{EMBEDDING_DIM}f", *vec)


def _add_cluster_with_member(
    conn: sqlite3.Connection,
    det_run: int,
    face_id: int,
    label: str,
    *,
    ts: int = 1700000001,
) -> int:
    crun = int(
        conn.execute(
            "INSERT INTO face_cluster_runs (method, params_json, detection_run_id, created_at)"
            " VALUES ('hdbscan', '{}', ?, ?) RETURNING id",
            (det_run, ts),
        ).fetchone()[0]
    )
    cid = int(
        conn.execute(
            "INSERT INTO face_clusters (run_id, label, created_at) VALUES (?, ?, ?) RETURNING id",
            (crun, label, ts),
        ).fetchone()[0]
    )
    conn.execute(
        "INSERT INTO face_cluster_members (cluster_id, face_id, distance, is_representative)"
        " VALUES (?, ?, 0.1, 1)",
        (cid, face_id),
    )
    conn.commit()
    return cid


def _face_attr(
    face_index: int,
    bbox: tuple[float, float, float, float],
    *,
    age: float,
    gender: int,
    quality: float,
    smile: float = 0.5,
) -> dict:
    x1, y1, x2, y2 = bbox
    return {
        "face_index": face_index,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "det_score": 0.92,
        "age": age,
        "gender": gender,
        "eyes_open": 0.9,
        "smile": smile,
        "facing_camera": 0.9,
        "sharpness": 0.8,
        "visible": 1.0,
        "quality": quality,
    }


def _seed_cluster_data(conn: sqlite3.Connection, *, label: str = "Alice") -> tuple[int, int, int]:
    """Insert two assets with face embeddings and a cluster run with one cluster."""
    a1 = _add_asset(conn, "Photos/person_a1.jpg")
    a2 = _add_asset(conn, "Photos/person_a2.jpg")
    det_run = insert_face_detection_run(conn, "buffalo_l", None)

    bulk_insert_face_embeddings(
        conn,
        [
            (a1, det_run, 0, 0, 0, 100, 100, 0.95, _make_embedding(1.0)),
            (a2, det_run, 0, 0, 0, 100, 100, 0.90, _make_embedding(1.1)),
        ],
    )
    face_ids = [r[0] for r in conn.execute("SELECT id FROM face_embeddings ORDER BY id").fetchall()]

    now = int(time.time())
    cluster_run_id = int(
        conn.execute(
            "INSERT INTO face_cluster_runs (method, params_json, detection_run_id, created_at)"
            " VALUES ('dbscan', NULL, ?, ?) RETURNING id",
            (det_run, now),
        ).fetchone()[0]
    )
    cluster_id = int(
        conn.execute(
            "INSERT INTO face_clusters (run_id, label, created_at) VALUES (?, ?, ?) RETURNING id",
            (cluster_run_id, label, now),
        ).fetchone()[0]
    )
    conn.executemany(
        "INSERT INTO face_cluster_members (cluster_id, face_id, distance, is_representative)"
        " VALUES (?, ?, ?, ?)",
        [(cluster_id, face_ids[0], 0.0, 1), (cluster_id, face_ids[1], 0.1, 0)],
    )
    conn.commit()
    return cluster_run_id, cluster_id, det_run


# ---------------------------------------------------------------------------
# DB query tests
# ---------------------------------------------------------------------------


class TestFaceDetectionQueries:
    def test_detection_run_lifecycle_and_latest_finished(self) -> None:
        conn = _make_db()
        run1 = insert_face_detection_run(conn, "buffalo_l", '{"det_thresh":0.5}')
        assert run1 > 0
        runs = list_face_detection_runs(conn)
        assert len(runs) == 1
        assert runs[0]["run_id"] == run1
        assert runs[0]["model_id"] == "buffalo_l"
        assert runs[0]["finished_at"] is None

        finish_face_detection_run(conn, run1)
        assert list_face_detection_runs(conn)[0]["finished_at"] is not None

        # Unfinished newer run must not shadow an older finished run
        run2 = insert_face_detection_run(conn, "buffalo_sc", None)
        assert run2 > run1
        assert get_latest_face_detection_run_id(conn) == run1

    def test_embeddings_counts_and_unprocessed_lookup(self) -> None:
        conn = _make_db()
        a1 = _add_asset(conn, "Photos/a.jpg")
        a2 = _add_asset(conn, "Photos/b.jpg")
        run1 = insert_face_detection_run(conn, "buffalo_l", None)
        run2 = insert_face_detection_run(conn, "buffalo_sc", None)
        blob = _make_embedding(1.0)

        bulk_insert_face_embeddings(conn, [(a1, run1, 0, 10, 20, 100, 120, 0.95, blob)])
        assert count_face_embeddings(conn) == 1
        assert count_faces_for_asset(conn, a1) == 1

        # Global and per-run missing asset lookups
        assert list_asset_ids_without_face_detection(conn) == [a2]
        assert list_asset_ids_without_face_detection(conn, run_id=run1) == [a2]
        assert set(list_asset_ids_without_face_detection(conn, run_id=run2)) == {a1, a2}

        bulk_insert_face_embeddings(conn, [(a1, run2, 0, 0, 0, 10, 10, 0.9, blob)])
        assert count_face_embeddings(conn) == 2
        assert count_face_embeddings(conn, run_id=run2) == 1

    def test_delete_detection_run_and_clear_all_data(self) -> None:
        conn = _make_db()
        assert delete_face_detection_run(conn, 9999) is False

        cluster_run_id, _, det_run = _seed_cluster_data(conn)
        assert delete_face_detection_run(conn, det_run) is True
        assert conn.execute("SELECT COUNT(*) FROM face_detection_runs").fetchone()[0] == 0
        assert count_face_embeddings(conn) == 0
        assert list_face_cluster_runs(conn) == []
        assert delete_face_cluster_run(conn, cluster_run_id) is False

        # Re-seed and verify clear_face_detection_data wipes everything
        _seed_cluster_data(conn)
        assert count_face_embeddings(conn) == 2
        clear_face_detection_data(conn)
        assert count_face_embeddings(conn) == 0
        assert list_face_detection_runs(conn) == []
        assert list_face_cluster_runs(conn) == []


class TestFaceClusterQueries:
    def test_cluster_list_members_rename_and_delete(self) -> None:
        conn = _make_db()
        assert rename_face_cluster(conn, 9999, "Nobody") is False
        assert delete_face_cluster_run(conn, 9999) is False

        cr_id, fc_id, _ = _seed_cluster_data(conn, label="Alice")

        runs = list_face_cluster_runs(conn)
        assert len(runs) == 1
        assert runs[0]["run_id"] == cr_id and runs[0]["n_clusters"] == 1

        clusters = list_face_clusters_for_run(conn, cr_id)
        assert len(clusters) == 1
        assert clusters[0]["cluster_id"] == fc_id
        assert clusters[0]["label"] == "Alice"
        assert clusters[0]["n_faces"] == 2

        assets = get_face_cluster_assets(conn, fc_id)
        assert len(assets) == 2
        assert assets[0]["is_representative"] == 1

        assert rename_face_cluster(conn, fc_id, "Bob") is True
        assert get_face_cluster_label(conn, fc_id) == "Bob"

        assert delete_face_cluster_run(conn, cr_id) is True
        assert list_face_cluster_runs(conn) == []

    def test_get_asset_faces_merges_attributes_and_clusters(self) -> None:
        conn = _make_db()
        aid = _add_asset(conn, "Album/group.jpg")
        det_run = insert_face_detection_run(conn, "buffalo_l", None)
        blob = _make_embedding(2.0)

        # Insert right-hand face first, left-hand face second to verify left-to-right sort
        bulk_insert_face_embeddings(
            conn,
            [
                (aid, det_run, 0, 260.0, 40.0, 360.0, 160.0, 0.91, blob),
                (aid, det_run, 1, 60.0, 50.0, 160.0, 170.0, 0.95, blob),
            ],
        )
        face_ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM face_embeddings WHERE asset_id = ? ORDER BY id ASC", (aid,)
            ).fetchall()
        ]
        cid = _add_cluster_with_member(conn, det_run, face_ids[1], "Alice")

        inserted = replace_assets_face_attributes(
            conn,
            {
                aid: [
                    _face_attr(
                        0, (62.0, 52.0, 158.0, 168.0), age=29.0, gender=0, quality=0.89, smile=0.85
                    ),
                    _face_attr(
                        1, (258.0, 42.0, 362.0, 158.0), age=34.0, gender=1, quality=0.76, smile=0.40
                    ),
                ]
            },
        )
        assert inserted == 2

        faces = get_asset_faces(conn, aid)
        assert len(faces) == 2
        assert faces[0]["face_id"] == face_ids[1]
        assert faces[0]["cluster_id"] == cid and faces[0]["cluster_label"] == "Alice"
        assert faces[0]["age"] == pytest.approx(29.0) and faces[0]["smile"] == pytest.approx(0.85)
        assert faces[1]["face_id"] == face_ids[0] and faces[1]["cluster_id"] is None
        assert faces[1]["age"] == pytest.approx(34.0) and faces[1]["quality"] == pytest.approx(0.76)

    def test_get_asset_faces_attributes_only_and_latest_cluster_run(self) -> None:
        conn = _make_db()
        # Attributes-only asset (no embeddings)
        solo_id = _add_asset(conn, "Album/solo.jpg")
        replace_assets_face_attributes(
            conn,
            {
                solo_id: [
                    _face_attr(0, (100.0, 80.0, 200.0, 200.0), age=41.0, gender=1, quality=0.81)
                ]
            },
        )
        solo_faces = get_asset_faces(conn, solo_id)
        assert len(solo_faces) == 1
        assert solo_faces[0]["face_id"] is None
        assert solo_faces[0]["age"] == pytest.approx(41.0)
        assert solo_faces[0]["quality"] == pytest.approx(0.81)

        # Re-clustering keeps older memberships; get_asset_faces returns the latest run
        aid = _add_asset(conn, "Album/reclustered.jpg")
        det_run = insert_face_detection_run(conn, "buffalo_l", None)
        bulk_insert_face_embeddings(
            conn, [(aid, det_run, 0, 50.0, 40.0, 150.0, 160.0, 0.96, _make_embedding(3.0))]
        )
        face_id = int(
            conn.execute("SELECT id FROM face_embeddings WHERE asset_id = ?", (aid,)).fetchone()[0]
        )

        _add_cluster_with_member(conn, det_run, face_id, "Old Alice", ts=1700000001)
        new_cid = _add_cluster_with_member(conn, det_run, face_id, "New Alice", ts=1700000002)

        faces = get_asset_faces(conn, aid)
        assert len(faces) == 1
        assert faces[0]["cluster_id"] == new_cid
        assert faces[0]["cluster_label"] == "New Alice"


# ---------------------------------------------------------------------------
# Face clustering algorithm tests
# ---------------------------------------------------------------------------


class TestFaceClusteringAlgorithm:
    def test_cluster_faces_empty_dbscan_and_progress(self) -> None:
        conn = _make_db()
        assert cluster_faces(conn, method="dbscan", eps=0.5, min_samples=2) == 0

        a1 = _add_asset(conn, "Photos/p1.jpg")
        a2 = _add_asset(conn, "Photos/p2.jpg")
        a3 = _add_asset(conn, "Photos/p3.jpg")
        det_run = insert_face_detection_run(conn, "buffalo_l", None)

        rng = np.random.RandomState(42)
        base = rng.randn(EMBEDDING_DIM).astype(np.float32)
        base /= np.linalg.norm(base)
        similar = base + rng.randn(EMBEDDING_DIM).astype(np.float32) * 0.01
        similar /= np.linalg.norm(similar)
        different = rng.randn(EMBEDDING_DIM).astype(np.float32)
        different /= np.linalg.norm(different)

        bulk_insert_face_embeddings(
            conn,
            [
                (a1, det_run, 0, 0, 0, 10, 10, 0.95, struct.pack(f"{EMBEDDING_DIM}f", *base)),
                (a2, det_run, 0, 0, 0, 10, 10, 0.93, struct.pack(f"{EMBEDDING_DIM}f", *similar)),
                (a3, det_run, 0, 0, 0, 10, 10, 0.90, struct.pack(f"{EMBEDDING_DIM}f", *different)),
            ],
        )

        progress_calls: list[tuple[int, int]] = []
        n = cluster_faces(
            conn,
            detection_run_id=det_run,
            method="dbscan",
            eps=0.3,
            min_samples=2,
            on_progress=lambda p, t: progress_calls.append((p, t)),
        )
        assert n >= 1
        assert len(progress_calls) >= 1
        assert len(list_face_cluster_runs(conn)) == 1

    def test_cluster_faces_hdbscan_groups_similar(self) -> None:
        conn = _make_db()
        det_run = insert_face_detection_run(conn, "buffalo_l", None)

        rng = np.random.RandomState(42)
        for base_idx in range(2):
            base = rng.randn(EMBEDDING_DIM).astype(np.float32)
            base /= np.linalg.norm(base)
            for item_idx in range(5):
                aid = _add_asset(conn, f"Photos/person_{base_idx}_{item_idx}.jpg")
                vec = base + rng.randn(EMBEDDING_DIM).astype(np.float32) * 0.005
                vec /= np.linalg.norm(vec)
                bulk_insert_face_embeddings(
                    conn,
                    [(aid, det_run, 0, 0, 0, 10, 10, 0.9, struct.pack(f"{EMBEDDING_DIM}f", *vec))],
                )

        n = cluster_faces(
            conn,
            detection_run_id=det_run,
            method="hdbscan",
            min_cluster_size=2,
            min_samples=1,
        )
        assert n >= 2
        assert list_face_cluster_runs(conn)[0]["method"] == "hdbscan"


# ---------------------------------------------------------------------------
# API & UI endpoint tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def face_client(tmp_path: Path) -> TestClient:
    conn = _make_db()
    app = create_app(tmp_path, conn, db_root=tmp_path)
    return TestClient(app, follow_redirects=True)


@pytest.fixture()
def face_client_with_data(tmp_path: Path) -> TestClient:
    conn = _make_db()
    _seed_cluster_data(conn, label="TestPerson")
    app = create_app(tmp_path, conn, db_root=tmp_path)
    return TestClient(app, follow_redirects=True)


class TestFacesAPI:
    def test_empty_lists_and_404_errors(self, face_client: TestClient) -> None:
        assert face_client.get("/api/faces/detection-runs").json() == []
        assert face_client.get("/api/faces/cluster-runs").json() == []
        assert (
            face_client.post(
                "/api/faces/cluster/99999/rename", json={"label": "Nobody"}
            ).status_code
            == 404
        )
        assert face_client.delete("/api/faces/cluster-run/99999").status_code == 404
        assert face_client.delete("/api/faces/detection-run/99999").status_code == 404

    def test_runs_clusters_rename_similar_and_asset_count(
        self, face_client_with_data: TestClient
    ) -> None:
        det_runs = face_client_with_data.get("/api/faces/detection-runs").json()
        assert len(det_runs) == 1 and det_runs[0]["model_id"] == "buffalo_l"

        cluster_runs = face_client_with_data.get("/api/faces/cluster-runs").json()
        assert len(cluster_runs) == 1 and cluster_runs[0]["n_clusters"] == 1
        run_id = cluster_runs[0]["run_id"]

        clusters = face_client_with_data.get(f"/api/faces/clusters/{run_id}").json()
        assert len(clusters) == 1
        assert clusters[0]["label"] == "TestPerson" and clusters[0]["n_faces"] == 2
        cluster_id = clusters[0]["cluster_id"]

        detail = face_client_with_data.get(f"/api/faces/cluster/{cluster_id}").json()
        assert detail["label"] == "TestPerson" and len(detail["assets"]) == 2

        resp = face_client_with_data.post(
            f"/api/faces/cluster/{cluster_id}/rename", json={"label": "Jane Doe"}
        )
        assert resp.status_code == 200
        assert face_client_with_data.get(f"/api/faces/cluster/{cluster_id}").json()["label"] == (
            "Jane Doe"
        )

        # Asset face count and similar photos (empty without CLIP embeddings)
        assert face_client_with_data.get("/api/faces/asset/1/count").json()["face_count"] == 1
        assert face_client_with_data.get(f"/api/faces/cluster/{cluster_id}/similar").json() == []

    def test_delete_cluster_run(self, face_client_with_data: TestClient) -> None:
        run_id = face_client_with_data.get("/api/faces/cluster-runs").json()[0]["run_id"]
        assert face_client_with_data.delete(f"/api/faces/cluster-run/{run_id}").status_code == 200
        assert face_client_with_data.get("/api/faces/cluster-runs").json() == []

    def test_delete_detection_run_cascades_cluster_runs(
        self, face_client_with_data: TestClient
    ) -> None:
        det_run_id = face_client_with_data.get("/api/faces/detection-runs").json()[0]["run_id"]
        assert (
            face_client_with_data.delete(f"/api/faces/detection-run/{det_run_id}").status_code
            == 200
        )
        assert face_client_with_data.get("/api/faces/detection-runs").json() == []
        assert face_client_with_data.get("/api/faces/cluster-runs").json() == []


class TestFacesUIRoutes:
    def test_faces_page_and_nav_smoke(self, face_client: TestClient) -> None:
        assets_resp = face_client.get("/assets")
        assert assets_resp.status_code == 200
        assert "/faces" in assets_resp.text

        resp = face_client.get("/faces")
        assert resp.status_code == 200
        for expected in (
            "Faces",
            "CC BY-NC 4.0",
            "Detect Faces",
            "Run Detection",
            "Cluster Faces",
            "Run Face Clustering",
            'data-face-cluster-method="hdbscan"',
            'data-face-cluster-method="dbscan"',
        ):
            assert expected in resp.text

    def test_faces_run_and_cluster_detail_routes(self, face_client_with_data: TestClient) -> None:
        index_resp = face_client_with_data.get("/faces")
        assert index_resp.status_code == 200
        assert "Face detection #" in index_resp.text
        assert "Face clustering #" in index_resp.text
        assert "/faces/clusterings/" in index_resp.text

        run_id = face_client_with_data.get("/api/faces/cluster-runs").json()[0]["run_id"]
        run_resp = face_client_with_data.get(f"/faces/clusterings/{run_id}")
        assert run_resp.status_code == 200
        assert "/faces/clusters/" in run_resp.text

        cluster_id = face_client_with_data.get(f"/api/faces/clusters/{run_id}").json()[0][
            "cluster_id"
        ]
        cluster_resp = face_client_with_data.get(f"/faces/clusters/{cluster_id}")
        assert cluster_resp.status_code == 200
        assert "TestPerson" in cluster_resp.text
        assert "/assets/1" in cluster_resp.text


# ---------------------------------------------------------------------------
# FaceDetector behavior
# ---------------------------------------------------------------------------


class TestFaceDetectorAccelerator:
    def test_rejects_unknown_accelerator(self) -> None:
        with pytest.raises(ValueError, match="Unsupported accelerator"):
            FaceDetector(accelerator="cpu")

    def test_ensure_loaded_restricts_insightface_modules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        class _FakeFaceAnalysis:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)
                self.models: dict[str, object] = {}

            def prepare(self, **_kwargs: object) -> None:
                pass

        monkeypatch.setitem(
            sys.modules,
            "insightface.app",
            SimpleNamespace(FaceAnalysis=_FakeFaceAnalysis),
        )
        detector = FaceDetector(model_pack="buffalo_l", accelerator="gpu")
        detector._ensure_loaded()

        assert captured["allowed_modules"] == ["detection", "recognition"]

    def test_patch_insightface_face_align_avoids_future_warning(self) -> None:
        patch_insightface_face_align()
        from insightface.utils import face_align

        lmk = np.array(
            [[39.0, 52.0], [74.0, 52.0], [56.0, 72.0], [42.0, 92.0], [71.0, 92.0]],
            dtype=np.float32,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mat = face_align.estimate_norm(lmk, image_size=112)

        assert mat.shape == (2, 3)
        assert [w for w in caught if issubclass(w.category, FutureWarning)] == []
