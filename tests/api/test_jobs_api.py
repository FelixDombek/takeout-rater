"""Tests for the background jobs API endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.ui.app import create_app

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def client_no_db() -> TestClient:
    """App with no library configured."""
    app = create_app(None, None)
    return TestClient(app, follow_redirects=False)


@pytest.fixture()
def client_with_db(tmp_path: Path) -> TestClient:
    """App with an in-memory SQLite DB and a library root."""
    from takeout_rater.db.connection import open_library_db  # noqa: E402

    conn = open_library_db(tmp_path)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    return TestClient(app, follow_redirects=False)


# ---------------------------------------------------------------------------
# GET /api/jobs/status — no library configured
# ---------------------------------------------------------------------------


def test_jobs_status_returns_200_unconfigured(client_no_db: TestClient) -> None:
    """Status endpoint is reachable even when no library is configured."""
    resp = client_no_db.get("/api/jobs/status")
    assert resp.status_code == 200


def test_jobs_status_returns_list_by_default(client_no_db: TestClient) -> None:
    resp = client_no_db.get("/api/jobs/status")
    data = resp.json()
    assert isinstance(data, list)
    job_types = {item["job_type"] for item in data}
    assert job_types == {
        "index",
        "score",
        "cluster",
        "export",
        "rescan",
        "embed",
        "detect_faces",
        "cluster_faces",
        "import_immich_faces",
        "send_immich_scores",
        "geocode",
        "ocr",
        "caption",
        "trips",
        "smart_albums",
        "embedding_map",
        "delete",
    }


def test_jobs_status_initial_all_not_running(client_no_db: TestClient) -> None:
    resp = client_no_db.get("/api/jobs/status")
    for item in resp.json():
        assert item["running"] is False
        assert item["done"] is False
        assert item["error"] is None


def test_jobs_status_specific_job_type(client_no_db: TestClient) -> None:
    resp = client_no_db.get("/api/jobs/status?job_type=score")
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_type"] == "score"
    assert data["running"] is False


def test_jobs_status_unknown_job_type_returns_400(client_no_db: TestClient) -> None:
    resp = client_no_db.get("/api/jobs/status?job_type=bogus")
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST /api/jobs/*/start — no library configured returns 503
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("job_type", ["index", "score", "cluster", "export", "rescan", "embed"])
def test_start_job_without_db_returns_503(client_no_db: TestClient, job_type: str) -> None:
    resp = client_no_db.post(f"/api/jobs/{job_type}/start", json={})
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# POST /api/jobs/score/start — with library configured
# ---------------------------------------------------------------------------


def test_start_score_job_returns_started(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/jobs/score/start must return {"status": "started"}."""

    # Patch _start_background_index equivalent: capture the thread target
    started: list = []

    original_thread = __import__("threading").Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            started.append(True)
            # Don't actually run the worker

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/score/start", json={})
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"
    assert len(started) == 1


def test_start_score_job_conflicts_when_running(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second start while already running must return 409."""
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    client_with_db.app.state.jobs["score"] = JobProgress(  # type: ignore[union-attr]
        job_type="score", running=True
    )

    resp = client_with_db.post("/api/jobs/score/start", json={})
    assert resp.status_code == 409


def test_start_score_job_sets_progress_in_app_state(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass  # Don't run worker

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/score/start", json={})
    assert resp.status_code == 200

    jobs = client_with_db.app.state.jobs  # type: ignore[union-attr]
    assert "score" in jobs
    assert jobs["score"].running is True


def test_score_worker_runs_to_completion_with_empty_library(tmp_path: Path) -> None:
    """The score worker must complete without errors on an empty library.

    This test actually executes the worker thread (rather than patching it away)
    to ensure that every lazy import inside ``_worker`` resolves correctly and
    that the worker finishes cleanly when there are no assets to score.
    """
    import threading  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.ui.app import create_app  # noqa: E402

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    threads: list[threading.Thread] = []
    original_thread = threading.Thread

    class _TrackingThread(original_thread):
        def start(self) -> None:
            threads.append(self)
            super().start()

    import takeout_rater.api.jobs as jobs_mod  # noqa: E402

    orig = jobs_mod.threading.Thread
    jobs_mod.threading.Thread = _TrackingThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/score/start", json={})
        assert resp.status_code == 200
    finally:
        jobs_mod.threading.Thread = orig  # type: ignore[assignment]

    # Wait for the worker thread to finish (up to 5 s)
    assert len(threads) == 1
    threads[0].join(timeout=5)

    jobs = app.state.jobs  # type: ignore[union-attr]
    assert jobs["score"].done is True
    assert jobs["score"].error is None


def test_score_worker_runs_variants_in_one_shared_pass(tmp_path: Path) -> None:
    """All three simple variants fit one pass: one decode per thumbnail, all scored."""
    import threading
    import time

    from PIL import Image

    import takeout_rater.api.jobs as jobs_mod
    from takeout_rater.db.connection import open_library_db
    from takeout_rater.db.queries import upsert_asset
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id
    from takeout_rater.ui.app import create_app

    conn = open_library_db(tmp_path)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    thumbs_dir = tmp_path / "thumbs"
    app.state.thumbs_dir = thumbs_dir
    for i in range(3):
        aid = upsert_asset(
            conn,
            {
                "relpath": f"p/{i}.jpg",
                "filename": f"{i}.jpg",
                "ext": ".jpg",
                "size_bytes": 1,
                "mime": "image/jpeg",
                "indexed_at": int(time.time()),
            },
        )
        thumb = thumb_path_for_id(thumbs_dir, aid)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 10), color=(i * 40, 50, 60)).save(thumb, "JPEG")
    conn.commit()
    client = TestClient(app, follow_redirects=False)

    threads: list[threading.Thread] = []
    original_thread = threading.Thread

    class _TrackingThread(original_thread):
        def start(self) -> None:
            threads.append(self)
            super().start()

    jobs_mod.threading.Thread = _TrackingThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/score/start", json={"scorer_id": "simple"})
        assert resp.status_code == 200
    finally:
        jobs_mod.threading.Thread = original_thread  # type: ignore[assignment]
    threads[0].join(timeout=10)

    job = app.state.jobs["score"]  # type: ignore[union-attr]
    assert job.error is None and job.done is True
    assert job.current_scorer_ids == []
    assert job.diagnostics["score_passes_total"] == 1
    assert job.diagnostics["score_variants_completed"] == 1
    assert job.diagnostics["score_shared_decodes"] == 3
    n = conn.execute("SELECT COUNT(DISTINCT metric_key) FROM asset_scores").fetchone()[0]
    assert n == 4


def test_score_worker_overlaps_cpu_and_gpu_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both CPU-only and GPU scorers run in 'Run all', they overlap concurrently."""
    import threading

    from PIL import Image

    import takeout_rater.api.jobs as jobs_mod
    from takeout_rater.db.connection import open_library_db
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id
    from takeout_rater.scoring.scorers.base import BaseScorer, MetricSpec, ScorerSpec, VariantSpec
    from takeout_rater.ui.app import create_app

    both_active = threading.Event()
    cpu_started = threading.Event()
    gpu_started = threading.Event()

    class _FakeCpuScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="fake_cpu",
                display_name="Fake CPU",
                description="test",
                version="1",
                variants=(
                    VariantSpec(
                        variant_id="v1",
                        display_name="v1",
                        description="test",
                        metrics=(MetricSpec(key="cpu_m", display_name="cpu_m", description="t"),),
                    ),
                ),
                default_variant_id="v1",
            )

        @classmethod
        def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
            return 0

        @classmethod
        def is_available(cls) -> bool:
            return True

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            cpu_started.set()
            if gpu_started.wait(timeout=2.0):
                both_active.set()
            return [{"cpu_m": 1.0} for _ in image_paths]

    class _FakeGpuScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="fake_gpu",
                display_name="Fake GPU",
                description="test",
                version="1",
                variants=(
                    VariantSpec(
                        variant_id="v1",
                        display_name="v1",
                        description="test",
                        metrics=(MetricSpec(key="gpu_m", display_name="gpu_m", description="t"),),
                    ),
                ),
                default_variant_id="v1",
            )

        @classmethod
        def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
            return 500

        @classmethod
        def is_available(cls) -> bool:
            return True

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            gpu_started.set()
            if cpu_started.wait(timeout=2.0):
                both_active.set()
            return [{"gpu_m": 2.0} for _ in image_paths]

    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        lambda available_only=False: [_FakeCpuScorer, _FakeGpuScorer],
    )
    monkeypatch.delenv("TAKEOUT_RATER_SCORE_GROUP_MB", raising=False)

    import time

    from takeout_rater.db.queries import upsert_asset

    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    for i in range(2):
        aid = upsert_asset(
            conn,
            {
                "relpath": f"p/{i}.jpg",
                "filename": f"{i}.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "mime": "image/jpeg",
                "indexed_at": int(time.time()),
            },
        )
        thumb = thumb_path_for_id(thumbs_dir, aid)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), color=(i * 50, 100, 150)).save(thumb, "JPEG")
    conn.commit()

    app = create_app(photos_dir, conn, db_root=db_root)
    app.state.thumbs_dir = thumbs_dir
    client = TestClient(app, follow_redirects=False)

    threads: list[threading.Thread] = []
    original_thread = threading.Thread

    class _TrackingThread(original_thread):
        def start(self) -> None:
            threads.append(self)
            super().start()

    jobs_mod.threading.Thread = _TrackingThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/score/start", json={})
        assert resp.status_code == 200
    finally:
        jobs_mod.threading.Thread = original_thread  # type: ignore[assignment]

    threads[0].join(timeout=10)
    job = app.state.jobs["score"]  # type: ignore[union-attr]
    assert job.error is None and job.done is True
    assert both_active.is_set(), "Expected CPU and GPU passes to run concurrently"
    rows = conn.execute("SELECT DISTINCT scorer_id FROM asset_scores ORDER BY scorer_id").fetchall()
    assert [r[0] for r in rows] == ["fake_cpu", "fake_gpu"]
    conn.close()


# ---------------------------------------------------------------------------
# POST /api/jobs/cluster/start
# ---------------------------------------------------------------------------


def test_start_cluster_job_returns_started(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post(
        "/api/jobs/cluster/start",
        json={"threshold": 10, "window": 200, "min_size": 2},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"


def test_start_cluster_job_conflicts_when_running(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    client_with_db.app.state.jobs["cluster"] = JobProgress(  # type: ignore[union-attr]
        job_type="cluster", running=True
    )

    resp = client_with_db.post("/api/jobs/cluster/start", json={})
    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# POST /api/jobs/export/start
# ---------------------------------------------------------------------------


def test_start_export_job_returns_started(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/export/start", json={})
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"


def test_start_export_job_requires_metric_when_scorer_given(
    client_with_db: TestClient,
) -> None:
    resp = client_with_db.post("/api/jobs/export/start", json={"scorer_id": "blur"})
    assert resp.status_code == 400


def test_start_export_job_rejects_unknown_folder_mode(client_with_db: TestClient) -> None:
    resp = client_with_db.post("/api/jobs/export/start", json={"folder_mode": "bogus"})
    assert resp.status_code == 400
    assert "folder_mode" in resp.json()["detail"]


def test_start_export_job_rejects_bad_categories(client_with_db: TestClient) -> None:
    resp = client_with_db.post(
        "/api/jobs/export/start",
        json={"folder_mode": "category", "categories": "Only one category"},
    )
    assert resp.status_code == 400
    assert "Categories" in resp.json()["detail"]


def test_export_categories_endpoint(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/api/export/categories")
    assert resp.status_code == 200
    data = resp.json()
    assert "Nature/Beach:" in data["categories"]
    assert 0 < data["min_confidence"] < 1


def test_start_export_job_conflicts_when_running(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    client_with_db.app.state.jobs["export"] = JobProgress(  # type: ignore[union-attr]
        job_type="export", running=True
    )

    resp = client_with_db.post("/api/jobs/export/start", json={})
    assert resp.status_code == 409


def test_start_detect_faces_rejects_unknown_accelerator(client_with_db: TestClient) -> None:
    resp = client_with_db.post("/api/jobs/detect_faces/start", json={"accelerator": "cpu"})
    assert resp.status_code == 400
    assert "accelerator" in resp.json()["detail"]


def test_start_cluster_faces_rejects_unknown_method(client_with_db: TestClient) -> None:
    resp = client_with_db.post("/api/jobs/cluster_faces/start", json={"method": "bogus"})
    assert resp.status_code == 400
    assert "method" in resp.json()["detail"]


def test_detect_faces_tensorrt_startup_failure_falls_back_to_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json  # noqa: E402
    import struct  # noqa: E402
    import threading  # noqa: E402
    from types import SimpleNamespace  # noqa: E402

    from PIL import Image  # noqa: E402

    import takeout_rater.api.jobs as jobs_mod  # noqa: E402
    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import (  # noqa: E402
        bulk_insert_face_embeddings,
        insert_face_detection_run,
        upsert_asset,
    )
    from takeout_rater.faces.detector import EMBEDDING_DIM  # noqa: E402
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id  # noqa: E402
    from takeout_rater.ui.app import create_app  # noqa: E402

    conn = open_library_db(tmp_path)
    asset_id = upsert_asset(
        conn,
        {
            "relpath": "Photos/face.jpg",
            "filename": "face.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )
    conn.commit()
    old_run_id = insert_face_detection_run(conn, "buffalo_l", None)
    bulk_insert_face_embeddings(
        conn,
        [
            (
                asset_id,
                old_run_id,
                0,
                5.0,
                6.0,
                7.0,
                8.0,
                0.5,
                struct.pack(f"{EMBEDDING_DIM}f", *([0.0] * EMBEDDING_DIM)),
            )
        ],
    )
    conn.close()

    thumbs_dir = tmp_path / "takeout-rater" / "thumbs"
    thumb = thumb_path_for_id(thumbs_dir, asset_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(100, 120, 140)).save(thumb, "JPEG")

    accelerators: list[str] = []

    class _FakeDetector:
        def __init__(self, *args: object, accelerator: str, **kwargs: object) -> None:
            self.accelerator = accelerator
            accelerators.append(accelerator)

        def verify_tensorrt(self, probe_thumb: Path | None = None) -> list[str]:
            raise RuntimeError("TensorRT engine build failed")

        def _providers(self) -> list[str]:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

        def detect(self, path: Path) -> list[object]:
            assert self.accelerator == "gpu"
            return [
                SimpleNamespace(
                    embedding=[0.0] * EMBEDDING_DIM,
                    face_index=0,
                    bbox=(1.0, 2.0, 3.0, 4.0),
                    det_score=0.9,
                )
            ]

    monkeypatch.setattr("takeout_rater.faces.detector.FaceDetector", _FakeDetector)

    original_thread = threading.Thread

    class _SyncThread(original_thread):
        def start(self) -> None:
            self.run()

    monkeypatch.setattr(jobs_mod.threading, "Thread", _SyncThread)

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    resp = client.post("/api/jobs/detect_faces/start", json={"accelerator": "tensorrt"})

    assert resp.status_code == 200
    assert accelerators == ["tensorrt", "gpu"]
    progress = app.state.jobs["detect_faces"]  # type: ignore[union-attr]
    assert progress.done is True
    assert progress.error is None
    assert "Face detection complete" in progress.message

    check_conn = open_library_db(tmp_path)
    try:
        row = check_conn.execute("SELECT params_json FROM face_detection_runs").fetchone()
        params = json.loads(row[0])
        assert params["accelerator"] == "gpu"
        assert params["requested_accelerator"] == "tensorrt"
        assert check_conn.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0] == 1
        assert check_conn.execute("SELECT COUNT(*) FROM face_detection_runs").fetchone()[0] == 1
    finally:
        check_conn.close()


def test_detect_faces_job_uses_detect_from_array_over_detect_batched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Face detection job must call detect_from_array so TensorRT batching guard applies."""
    import threading
    from types import SimpleNamespace

    from PIL import Image

    import takeout_rater.api.jobs as jobs_mod
    from takeout_rater.db.connection import library_state_dir, open_library_db
    from takeout_rater.faces.detector import EMBEDDING_DIM
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id

    conn = open_library_db(tmp_path)
    conn.execute(
        "INSERT INTO assets (relpath, filename, ext, size_bytes, indexed_at)"
        " VALUES ('Album/a.jpg', 'a.jpg', '.jpg', 100, 1700000000)"
    )
    conn.commit()
    aid = int(conn.execute("SELECT id FROM assets").fetchone()[0])
    conn.close()

    thumbs_dir = library_state_dir(tmp_path) / "thumbs"
    thumb = thumb_path_for_id(thumbs_dir, aid)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(thumb, "JPEG")

    called: list[str] = []

    class _FakeDetector:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def verify_tensorrt(self, probe_thumb: Path | None = None) -> list[str]:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

        def detect_from_array(self, _img: object) -> list[object]:
            called.append("detect_from_array")
            return [
                SimpleNamespace(
                    embedding=[0.0] * EMBEDDING_DIM,
                    face_index=0,
                    bbox=(1.0, 2.0, 3.0, 4.0),
                    det_score=0.9,
                )
            ]

        def detect_batched(self, _img: object) -> list[object]:
            called.append("detect_batched")
            raise AssertionError("detect_batched must not bypass detect_from_array")

    monkeypatch.setattr("takeout_rater.faces.detector.FaceDetector", _FakeDetector)

    original_thread = threading.Thread

    class _SyncThread(original_thread):
        def start(self) -> None:
            self.run()

    monkeypatch.setattr(jobs_mod.threading, "Thread", _SyncThread)

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    resp = client.post("/api/jobs/detect_faces/start", json={"accelerator": "tensorrt"})

    assert resp.status_code == 200
    assert called == ["detect_from_array"]


# ---------------------------------------------------------------------------
# GET /jobs page
# ---------------------------------------------------------------------------


def test_jobs_page_returns_200_with_db(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/jobs")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "/static/base.css" in resp.text
    css_resp = client_with_db.get("/static/base.css")
    assert css_resp.status_code == 200
    assert "nav-job-running" in css_resp.text


def test_jobs_status_includes_embedding_map_progress(tmp_path: Path) -> None:
    """GET /api/jobs/status enriches running embedding_map job with live fraction."""
    from types import SimpleNamespace

    from takeout_rater.api.jobs import JobProgress
    from takeout_rater.db.connection import open_library_db

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    app.state.jobs["embedding_map"] = JobProgress(
        job_type="embedding_map", running=True, message="Starting…"
    )
    app.state.clip_map_progress = SimpleNamespace(
        snapshot=lambda: {"fraction": 0.42, "message": "Running UMAP…"}
    )
    client = TestClient(app, follow_redirects=False)

    resp = client.get("/api/jobs/status?job_type=embedding_map")
    assert resp.status_code == 200
    data = resp.json()
    assert data["running"] is True
    assert data["processed"] == 420
    assert data["total"] == 1000
    assert data["message"] == "Running UMAP…"


def test_jobs_status_exposes_start_time_and_elapsed_seconds(tmp_path: Path) -> None:
    """Running jobs report started_at, phase_started_at, and elapsed_seconds for accurate ETA on reload."""
    import time

    from takeout_rater.api.jobs import JobProgress
    from takeout_rater.db.connection import open_library_db

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    started = time.time() - 50.0
    phase_started = time.time() - 20.0
    app.state.jobs["score"] = JobProgress(
        job_type="score",
        running=True,
        processed=500,
        total=1000,
        started_at=started,
        phase_started_at=phase_started,
    )
    client = TestClient(app, follow_redirects=False)

    running_data = client.get("/api/jobs/status?job_type=score").json()
    assert running_data["started_at"] == pytest.approx(started, abs=1e-3)
    assert running_data["phase_started_at"] == pytest.approx(phase_started, abs=1e-3)
    assert running_data["elapsed_seconds"] >= 19.5

    idle_data = client.get("/api/jobs/status?job_type=cluster").json()
    assert idle_data["started_at"] is None
    assert idle_data["phase_started_at"] is None
    assert idle_data["elapsed_seconds"] == 0.0


def test_jobs_page_contains_job_cards(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/jobs")
    assert "Rescan" in resp.text
    assert "Rehash" not in resp.text
    assert "Run Clustering" not in resp.text
    assert "Run Export" not in resp.text
    assert "Run Detection" not in resp.text
    assert "Run Face Clustering" not in resp.text


def test_clusterings_page_contains_job_cards(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/clusterings")
    assert resp.status_code == 200
    assert "Cluster" in resp.text
    assert "Export" in resp.text


def test_jobs_page_redirects_without_db(client_no_db: TestClient) -> None:
    resp = client_no_db.get("/jobs")
    assert resp.status_code in (302, 307)


# ---------------------------------------------------------------------------
# Job status reflects stored progress
# ---------------------------------------------------------------------------


def test_jobs_status_reflects_stored_progress(client_with_db: TestClient) -> None:
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    p = JobProgress(
        job_type="score",
        running=False,
        done=True,
        processed=100,
        total=100,
        message="Scoring complete.",
    )
    client_with_db.app.state.jobs = {"score": p}  # type: ignore[union-attr]

    resp = client_with_db.get("/api/jobs/status?job_type=score")
    assert resp.status_code == 200
    data = resp.json()
    assert data["done"] is True
    assert data["processed"] == 100
    assert data["total"] == 100
    assert data["message"] == "Scoring complete."


# ---------------------------------------------------------------------------
# Nav links presence in base template
# ---------------------------------------------------------------------------


def test_jobs_nav_link_present_in_browse(client_with_db: TestClient) -> None:
    """The /jobs link must appear in the navigation on the browse page."""
    resp = client_with_db.get("/assets")
    assert resp.status_code == 200
    assert "/jobs" in resp.text


# ---------------------------------------------------------------------------
# POST /api/jobs/rescan/start
# ---------------------------------------------------------------------------


def test_start_rescan_job_returns_started(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/jobs/rescan/start must return {"status": "started"}."""
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/rescan/start", json={})
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"


def test_start_rescan_job_defaults_to_missing_only(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default mode is missing_only."""
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/rescan/start", json={})
    assert resp.status_code == 200
    jobs = client_with_db.app.state.jobs  # type: ignore[union-attr]
    assert "rescan" in jobs
    assert jobs["rescan"].running is True


def test_start_rescan_job_full_mode(
    client_with_db: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """full mode is accepted without error."""
    import threading  # noqa: E402

    original_thread = threading.Thread

    class _NoOpThread(original_thread):
        def start(self) -> None:
            pass

    monkeypatch.setattr("takeout_rater.api.jobs.threading.Thread", _NoOpThread)

    resp = client_with_db.post("/api/jobs/rescan/start", json={"mode": "full"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "started"


def test_start_rescan_job_invalid_mode_returns_400(
    client_with_db: TestClient,
) -> None:
    """Unknown mode must return 400."""
    resp = client_with_db.post("/api/jobs/rescan/start", json={"mode": "bogus"})
    assert resp.status_code == 400


def test_start_rescan_job_conflicts_when_running(
    client_with_db: TestClient,
) -> None:
    """A second start while already running must return 409."""
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    client_with_db.app.state.jobs["rescan"] = JobProgress(  # type: ignore[union-attr]
        job_type="rescan", running=True
    )

    resp = client_with_db.post("/api/jobs/rescan/start", json={})
    assert resp.status_code == 409


def test_rescan_status_endpoint_returns_rescan(client_with_db: TestClient) -> None:
    """/api/jobs/status?job_type=rescan must return rescan status."""
    resp = client_with_db.get("/api/jobs/status?job_type=rescan")
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_type"] == "rescan"
    assert data["running"] is False


# ---------------------------------------------------------------------------
# Rescan candidate selection (missing_only vs full)
# ---------------------------------------------------------------------------


def test_list_asset_ids_needing_rescan_missing_only(tmp_path: Path) -> None:
    """missing_only selects only NULL or outdated indexer_version rows."""
    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import (  # noqa: E402
        CURRENT_INDEXER_VERSION,
        list_asset_ids_needing_rescan,
        upsert_asset,
    )

    conn = open_library_db(tmp_path)

    # Asset with indexer_version = NULL
    id_null = upsert_asset(
        conn,
        {
            "relpath": "a.jpg",
            "filename": "a.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )  # type: ignore[call-arg]
    # Asset with indexer_version = current (should be excluded in missing_only)
    id_current = upsert_asset(
        conn,
        {
            "relpath": "b.jpg",
            "filename": "b.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )  # type: ignore[call-arg]
    conn.execute(
        "UPDATE assets SET indexer_version = ? WHERE id = ?",
        (CURRENT_INDEXER_VERSION, id_current),
    )
    conn.commit()
    # Asset with indexer_version = 0 (old version)
    id_old = upsert_asset(
        conn,
        {
            "relpath": "c.jpg",
            "filename": "c.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )  # type: ignore[call-arg]
    conn.execute("UPDATE assets SET indexer_version = ? WHERE id = ?", (0, id_old))
    conn.commit()

    candidates = list_asset_ids_needing_rescan(conn, full=False)
    candidate_ids = {row[0] for row in candidates}

    assert id_null in candidate_ids
    assert id_old in candidate_ids
    assert id_current not in candidate_ids

    conn.close()


def test_list_asset_ids_needing_rescan_full(tmp_path: Path) -> None:
    """full mode returns all assets regardless of indexer_version."""
    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import (  # noqa: E402
        CURRENT_INDEXER_VERSION,
        list_asset_ids_needing_rescan,
        upsert_asset,
    )

    conn = open_library_db(tmp_path)

    id1 = upsert_asset(
        conn,
        {
            "relpath": "x.jpg",
            "filename": "x.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )  # type: ignore[call-arg]
    id2 = upsert_asset(
        conn,
        {
            "relpath": "y.jpg",
            "filename": "y.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )  # type: ignore[call-arg]
    conn.execute(
        "UPDATE assets SET indexer_version = ? WHERE id = ?",
        (CURRENT_INDEXER_VERSION, id2),
    )
    conn.commit()

    candidates = list_asset_ids_needing_rescan(conn, full=True)
    candidate_ids = {row[0] for row in candidates}

    assert id1 in candidate_ids
    assert id2 in candidate_ids

    conn.close()


def test_rescan_worker_sets_indexer_version(tmp_path: Path) -> None:
    """Running the rescan worker updates indexer_version for all targeted assets."""
    import threading  # noqa: E402
    import time  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import (
        CURRENT_INDEXER_VERSION,
        upsert_asset,
    )  # noqa: E402
    from takeout_rater.ui.app import create_app  # noqa: E402

    conn = open_library_db(tmp_path)
    asset_id = upsert_asset(
        conn,
        {  # type: ignore[call-arg]
            "relpath": "scan_test.jpg",
            "filename": "scan_test.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )
    conn.commit()
    conn.close()

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    from fastapi.testclient import TestClient  # noqa: E402

    client = TestClient(app, follow_redirects=False)

    done_event = threading.Event()
    original_thread = threading.Thread

    class _SyncThread(original_thread):
        def start(self) -> None:
            super().start()
            done_event.set()

    import takeout_rater.api.jobs as jobs_mod  # noqa: E402

    orig = jobs_mod.threading.Thread
    jobs_mod.threading.Thread = _SyncThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/rescan/start", json={"mode": "missing_only"})
        assert resp.status_code == 200
        # Wait for the worker thread to finish (up to 5 s)
        done_event.wait(timeout=5)
        time.sleep(0.5)
    finally:
        jobs_mod.threading.Thread = orig  # type: ignore[assignment]

    # Verify indexer_version was updated
    check_conn = open_library_db(tmp_path)
    row = check_conn.execute(
        "SELECT indexer_version FROM assets WHERE id = ?", (asset_id,)
    ).fetchone()
    check_conn.close()
    assert row is not None
    assert row[0] == CURRENT_INDEXER_VERSION


def test_rescan_finds_sidecar_missed_by_earlier_version(tmp_path: Path) -> None:
    """Assets indexed without a sidecar get one when the lookup now finds it."""
    import json  # noqa: E402
    import time  # noqa: E402

    from fastapi.testclient import TestClient  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import upsert_asset  # noqa: E402
    from takeout_rater.ui.app import create_app  # noqa: E402

    (tmp_path / "Trip").mkdir()
    (tmp_path / "Trip" / "a-bearbeitet.jpg").write_bytes(b"x")
    sidecar = tmp_path / "Trip" / "a.jpg.supplemental-metadata.json"
    sidecar.write_text(
        json.dumps({"title": "a.jpg", "photoTakenTime": {"timestamp": "1599330566"}}),
        encoding="utf-8",
    )
    conn = open_library_db(tmp_path)
    asset_id = upsert_asset(
        conn,
        {
            "relpath": "Trip/a-bearbeitet.jpg",
            "filename": "a-bearbeitet.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
            "indexer_version": 2,
        },
    )
    conn.commit()

    client = TestClient(create_app(tmp_path, conn, db_root=tmp_path))
    resp = client.post("/api/jobs/rescan/start", json={"mode": "missing_only"})
    assert resp.status_code == 200

    check_conn = open_library_db(tmp_path)
    deadline = time.monotonic() + 10
    row = None
    while time.monotonic() < deadline:
        row = check_conn.execute(
            "SELECT taken_at, sidecar_relpath FROM assets WHERE id = ?", (asset_id,)
        ).fetchone()
        if row[0] is not None:
            break
        time.sleep(0.05)
    check_conn.close()
    assert tuple(row) == (1599330566, str(sidecar.relative_to(tmp_path)))


def test_rescan_full_regenerates_thumbnail_for_direct_photos_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full rescan must use the configured photos root, not only root/Takeout."""
    import threading  # noqa: E402
    import time  # noqa: E402

    from PIL import Image  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import upsert_asset  # noqa: E402
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id  # noqa: E402

    album_dir = tmp_path / "Album"
    album_dir.mkdir()
    image_path = album_dir / "scan_test.jpg"
    Image.new("RGB", (64, 64), color=(200, 100, 50)).save(image_path, "JPEG")

    conn = open_library_db(tmp_path)
    asset_id = upsert_asset(
        conn,
        {
            "relpath": "Album/scan_test.jpg",
            "filename": "scan_test.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": image_path.stat().st_size,
        },
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available",
        lambda: False,
    )

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    done_event = threading.Event()
    original_thread = threading.Thread

    class _SyncThread(original_thread):
        def start(self) -> None:
            super().start()
            done_event.set()

    import takeout_rater.api.jobs as jobs_mod  # noqa: E402

    orig = jobs_mod.threading.Thread
    jobs_mod.threading.Thread = _SyncThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/rescan/start", json={"mode": "full"})
        assert resp.status_code == 200
        done_event.wait(timeout=5)
        time.sleep(0.5)
    finally:
        jobs_mod.threading.Thread = orig  # type: ignore[assignment]

    thumb = thumb_path_for_id(tmp_path / "takeout-rater" / "thumbs", asset_id)
    assert thumb.exists()


# ---------------------------------------------------------------------------
# POST /api/jobs/index/start
# ---------------------------------------------------------------------------


def test_start_index_job_conflicts_when_running(client_with_db: TestClient) -> None:
    """A second start while already running must return 409."""
    from takeout_rater.api.jobs import JobProgress  # noqa: E402

    client_with_db.app.state.jobs["index"] = JobProgress(  # type: ignore[union-attr]
        job_type="index", running=True
    )

    resp = client_with_db.post("/api/jobs/index/start")
    assert resp.status_code == 409


def test_index_status_endpoint_returns_index(client_with_db: TestClient) -> None:
    """/api/jobs/status?job_type=index must return index status."""
    resp = client_with_db.get("/api/jobs/status?job_type=index")
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_type"] == "index"
    assert data["running"] is False


# ---------------------------------------------------------------------------
# Rescan: album linking
# ---------------------------------------------------------------------------


def _run_rescan_worker(tmp_path: Path) -> None:
    """Helper: start and synchronously wait for the rescan worker to finish."""
    import threading  # noqa: E402
    import time  # noqa: E402

    import takeout_rater.api.jobs as jobs_mod  # noqa: E402
    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.ui.app import create_app  # noqa: E402

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    done_event = threading.Event()
    original_thread = threading.Thread

    class _SyncThread(original_thread):
        def start(self) -> None:
            super().start()
            done_event.set()

    orig = jobs_mod.threading.Thread
    jobs_mod.threading.Thread = _SyncThread  # type: ignore[assignment]
    try:
        resp = client.post("/api/jobs/rescan/start", json={"mode": "missing_only"})
        assert resp.status_code == 200
        done_event.wait(timeout=5)
        time.sleep(0.5)
    finally:
        jobs_mod.threading.Thread = orig  # type: ignore[assignment]


def test_rescan_worker_links_asset_to_album(tmp_path: Path) -> None:
    """Rescan must link each asset to the album derived from its relpath."""
    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import upsert_asset  # noqa: E402

    conn = open_library_db(tmp_path)
    upsert_asset(
        conn,
        {
            "relpath": "Summer Vacation 2023/IMG_001.jpg",
            "filename": "IMG_001.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )
    conn.commit()
    conn.close()

    _run_rescan_worker(tmp_path)

    check_conn = open_library_db(tmp_path)
    albums = check_conn.execute("SELECT name FROM albums").fetchall()
    album_names = [r[0] for r in albums]
    assert "Summer Vacation 2023" in album_names

    links = check_conn.execute(
        "SELECT COUNT(*) FROM album_assets aa"
        " JOIN albums al ON al.id = aa.album_id"
        " WHERE al.name = 'Summer Vacation 2023'"
    ).fetchone()[0]
    check_conn.close()
    assert links == 1


# ---------------------------------------------------------------------------
# Indexing resume: phash filled in for partially-indexed assets
# ---------------------------------------------------------------------------


def test_run_index_fills_missing_phash_for_existing_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an asset row already exists but has no phash (aborted indexing),
    a subsequent run_index must compute and store the phash."""
    import sqlite3  # noqa: E402

    from PIL import Image  # noqa: E402

    from takeout_rater.db.connection import library_db_path, open_library_db  # noqa: E402
    from takeout_rater.db.queries import upsert_asset  # noqa: E402
    from takeout_rater.db.schema import migrate  # noqa: E402
    from takeout_rater.indexing.run import run_index  # noqa: E402

    # Disable CLIP & SigLIP 2 model loading so the warmup threads exit immediately.
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.is_available",
        lambda: False,
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available",
        lambda: False,
    )

    photos_root = tmp_path / "photos"
    db_root = tmp_path / "state"

    # Build a minimal photos tree with one image
    photos_dir = photos_root / "Photos from 2023"
    photos_dir.mkdir(parents=True)
    img_path = photos_dir / "test.jpg"
    Image.new("RGB", (64, 64), color=(200, 100, 50)).save(img_path, "JPEG")

    # Pre-populate the DB with the asset row (simulating a completed upsert
    # from a previous indexing run that was aborted before phash was saved).
    lib_db = library_db_path(db_root)
    lib_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(lib_db))
    conn.row_factory = sqlite3.Row
    migrate(conn)
    upsert_asset(
        conn,
        {
            "relpath": "Photos from 2023/test.jpg",
            "filename": "test.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": img_path.stat().st_size,
        },
    )
    conn.commit()
    conn.close()

    # Confirm no phash exists yet
    conn2 = open_library_db(db_root)
    assert conn2.execute("SELECT COUNT(*) FROM phash").fetchone()[0] == 0

    # Re-index — the existing asset row must NOT prevent phash from being computed
    run_index(photos_root, conn2, db_root=db_root)
    conn2.close()

    check_conn = open_library_db(db_root)
    phash_count = check_conn.execute("SELECT COUNT(*) FROM phash").fetchone()[0]
    check_conn.close()
    assert phash_count == 1, "phash must be computed even for assets already in the DB"


def test_close_scorers_closes_and_drops_all() -> None:
    import takeout_rater.api.jobs as jobs_mod

    closed: list[int] = []

    class _S:
        def __init__(self, n: int) -> None:
            self.n = n

        def close(self) -> None:
            closed.append(self.n)

    scorers: list[object] = [_S(1), object(), _S(2)]
    jobs_mod._close_scorers(scorers)
    assert closed == [1, 2]
    assert scorers == []


def test_rescan_removes_photos_missing_from_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rescan deletes rows (and thumbnails) of photos whose files are gone."""
    import time  # noqa: E402

    from PIL import Image  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import upsert_asset  # noqa: E402
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id  # noqa: E402

    album_dir = tmp_path / "Album"
    album_dir.mkdir()
    conn = open_library_db(tmp_path)
    ids = {}
    for name in ("keep.jpg", "gone.jpg"):
        path = album_dir / name
        Image.new("RGB", (64, 64), color=(10, 20, 30)).save(path, "JPEG")
        ids[name] = upsert_asset(
            conn,
            {
                "relpath": f"Album/{name}",
                "filename": name,
                "ext": ".jpg",
                "mime": "image/jpeg",
                "size_bytes": path.stat().st_size,
            },
        )
    conn.execute(
        "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value)"
        " VALUES (?, 's', 'v', 'm', 1.0)",
        (ids["gone.jpg"],),
    )
    conn.commit()
    conn.close()
    thumbs_dir = tmp_path / "takeout-rater" / "thumbs"
    gone_thumb = thumb_path_for_id(thumbs_dir, ids["gone.jpg"])
    gone_thumb.parent.mkdir(parents=True, exist_ok=True)
    gone_thumb.write_bytes(b"x")
    (album_dir / "gone.jpg").unlink()

    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available",
        lambda: False,
    )
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    assert client.post("/api/jobs/rescan/start", json={"mode": "missing_only"}).status_code == 200
    deadline = time.monotonic() + 10
    while app.state.jobs["rescan"].running and time.monotonic() < deadline:
        time.sleep(0.05)
    progress = app.state.jobs["rescan"]

    assert progress.done and not progress.error
    assert "1 missing photo(s) removed" in progress.message
    check = open_library_db(tmp_path)
    remaining = [r[0] for r in check.execute("SELECT relpath FROM assets")]
    scores = check.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    check.close()
    assert remaining == ["Album/keep.jpg"]
    assert scores == 0
    assert not gone_thumb.exists()


def test_rescan_skips_thumbnail_decompression_bomb_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DecompressionBombError on one photo must not abort the rescan job."""
    import time  # noqa: E402

    from PIL import Image  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import CURRENT_INDEXER_VERSION, upsert_asset  # noqa: E402

    album_dir = tmp_path / "Album"
    album_dir.mkdir()
    path = album_dir / "huge_pano.jpg"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(path, "JPEG")
    conn = open_library_db(tmp_path)
    aid = upsert_asset(
        conn,
        {
            "relpath": "Album/huge_pano.jpg",
            "filename": "huge_pano.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": path.stat().st_size,
        },
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "takeout_rater.indexing.thumbnailer.generate_thumbnail",
        lambda *_a, **_kw: (_ for _ in ()).throw(Image.DecompressionBombError("too big")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available",
        lambda: False,
    )
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    assert client.post("/api/jobs/rescan/start", json={"mode": "missing_only"}).status_code == 200
    deadline = time.monotonic() + 10
    while app.state.jobs["rescan"].running and time.monotonic() < deadline:
        time.sleep(0.05)
    progress = app.state.jobs["rescan"]
    assert progress.done and not progress.error

    check_conn = open_library_db(tmp_path)
    row = check_conn.execute("SELECT indexer_version FROM assets WHERE id = ?", (aid,)).fetchone()
    check_conn.close()
    assert row is not None and row[0] == CURRENT_INDEXER_VERSION


def test_rescan_keeps_failed_siglip2_batch_eligible_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed SigLIP 2 batch during rescan must remain eligible for missing_only rescan."""
    import time  # noqa: E402

    from PIL import Image  # noqa: E402

    from takeout_rater.db.connection import open_library_db  # noqa: E402
    from takeout_rater.db.queries import (  # noqa: E402
        CURRENT_INDEXER_VERSION,
        list_asset_ids_needing_rescan,
        upsert_asset,
    )

    album_dir = tmp_path / "Album"
    album_dir.mkdir()
    path = album_dir / "photo.jpg"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(path, "JPEG")
    conn = open_library_db(tmp_path)
    aid = upsert_asset(
        conn,
        {
            "relpath": "Album/photo.jpg",
            "filename": "photo.jpg",
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": path.stat().st_size,
        },
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.encode_siglip2_uint8_batch",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA OOM")),
    )
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    assert client.post("/api/jobs/rescan/start", json={"mode": "missing_only"}).status_code == 200
    deadline = time.monotonic() + 10
    while app.state.jobs["rescan"].running and time.monotonic() < deadline:
        time.sleep(0.05)
    progress = app.state.jobs["rescan"]
    assert progress.done and not progress.error

    check_conn = open_library_db(tmp_path)
    row = check_conn.execute("SELECT indexer_version FROM assets WHERE id = ?", (aid,)).fetchone()
    needing = [r[0] for r in list_asset_ids_needing_rescan(check_conn, full=False)]
    check_conn.close()
    assert row is not None and row[0] < CURRENT_INDEXER_VERSION
    assert aid in needing
