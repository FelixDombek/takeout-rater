"""Tests for the background jobs API endpoints."""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import takeout_rater.api.jobs as jobs_mod
from takeout_rater.api.jobs import JobProgress
from takeout_rater.db.connection import library_db_path, library_state_dir, open_library_db
from takeout_rater.db.queries import (
    CURRENT_INDEXER_VERSION,
    bulk_insert_face_embeddings,
    insert_face_detection_run,
    list_asset_ids_needing_rescan,
    upsert_asset,
)
from takeout_rater.db.schema import migrate
from takeout_rater.faces.detector import EMBEDDING_DIM
from takeout_rater.indexing.run import run_index
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.scoring.scorers.base import BaseScorer, MetricSpec, ScorerSpec, VariantSpec
from takeout_rater.ui.app import create_app

# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------

_ORIGINAL_THREAD = threading.Thread


class _NoOpThread(_ORIGINAL_THREAD):
    """Thread stand-in that skips running the worker."""

    def start(self) -> None:
        pass


class _SyncThread(_ORIGINAL_THREAD):
    """Thread stand-in that executes the worker synchronously on the caller's thread."""

    def start(self) -> None:
        self.run()


def _patch_noop_thread(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    started: list[str] = []

    class _Recorder(_NoOpThread):
        def start(self) -> None:
            started.append(self.name)

    monkeypatch.setattr(jobs_mod.threading, "Thread", _Recorder)
    return started


def _patch_tracking_thread(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    spawned: list[threading.Thread] = []

    class _Tracker(_ORIGINAL_THREAD):
        def start(self) -> None:
            spawned.append(self)
            super().start()

    monkeypatch.setattr(jobs_mod.threading, "Thread", _Tracker)
    return spawned


def _disable_ml_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent rescan/index workers from loading real CLIP or SigLIP 2 models."""
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _insert_asset(conn: sqlite3.Connection, relpath: str, **extra: Any) -> int:
    rec: dict[str, Any] = {
        "relpath": relpath,
        "filename": Path(relpath).name,
        "ext": Path(relpath).suffix.lower(),
        "mime": "image/jpeg",
        "size_bytes": 1,
        "indexed_at": int(time.time()),
    }
    rec.update(extra)
    return upsert_asset(conn, rec)


def _write_jpeg(
    path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (10, 20, 30)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, "JPEG")
    return path


def _run_rescan_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "missing_only",
    disable_ml: bool = True,
) -> JobProgress:
    if disable_ml:
        _disable_ml_backbones(monkeypatch)
    monkeypatch.setattr(jobs_mod.threading, "Thread", _SyncThread)

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    assert client.post("/api/jobs/rescan/start", json={"mode": mode}).status_code == 200
    return app.state.jobs["rescan"]  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def client_no_db() -> TestClient:
    return TestClient(create_app(None, None), follow_redirects=False)


@pytest.fixture()
def client_with_db(tmp_path: Path) -> TestClient:
    conn = open_library_db(tmp_path)
    return TestClient(create_app(tmp_path, conn, db_root=tmp_path), follow_redirects=False)


# ---------------------------------------------------------------------------
# Status, scorers listing & pages
# ---------------------------------------------------------------------------


def test_jobs_status_defaults_and_queries(client_no_db: TestClient) -> None:
    """Status endpoint works unconfigured, lists valid job dicts, filters by type, rejects bogus."""
    resp = client_no_db.get("/api/jobs/status")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list) and len(data) > 0
    for item in data:
        assert "job_type" in item and item["running"] is False
        assert item["done"] is False and item["error"] is None

    assert {"index", "score", "cluster", "export", "rescan", "embed"} <= {
        item["job_type"] for item in data
    }
    for job_type in ("score", "rescan", "index"):
        single = client_no_db.get(f"/api/jobs/status?job_type={job_type}")
        assert single.status_code == 200 and single.json()["job_type"] == job_type
        assert single.json()["running"] is False

    assert client_no_db.get("/api/jobs/status?job_type=bogus").status_code == 400


def test_list_scorers_returns_metadata(client_no_db: TestClient) -> None:
    """GET /api/jobs/scorers returns a non-empty list of scorer descriptors."""
    resp = client_no_db.get("/api/jobs/scorers")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list) and len(data) > 0
    for item in data:
        for key in ("id", "name", "available", "description", "technical_description"):
            assert key in item


def test_export_categories_endpoint(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/api/export/categories")
    assert resp.status_code == 200
    data = resp.json()
    assert "Nature/Beach:" in data["categories"] and 0 < data["min_confidence"] < 1


def test_jobs_pages_nav_and_unconfigured_redirect(
    client_with_db: TestClient, client_no_db: TestClient
) -> None:
    jobs_page = client_with_db.get("/jobs")
    assert jobs_page.status_code == 200 and "text/html" in jobs_page.headers["content-type"]
    assert "Rescan" in jobs_page.text

    cl_page = client_with_db.get("/clusterings")
    assert cl_page.status_code == 200 and "Cluster" in cl_page.text and "Export" in cl_page.text

    browse = client_with_db.get("/assets")
    assert browse.status_code == 200 and "/jobs" in browse.text
    assert client_no_db.get("/jobs").status_code in (302, 307)


def test_jobs_status_progress_timing_and_embedding_map(tmp_path: Path) -> None:
    """Status reflects stored JobProgress, timing fields for ETA, and live embedding_map progress."""
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    started, phase_started = time.time() - 50.0, time.time() - 20.0
    app.state.jobs["score"] = JobProgress(
        job_type="score",
        running=True,
        processed=500,
        total=1000,
        started_at=started,
        phase_started_at=phase_started,
    )
    app.state.jobs["export"] = JobProgress(
        job_type="export",
        running=False,
        done=True,
        processed=100,
        total=100,
        message="Export complete.",
    )
    app.state.jobs["embedding_map"] = JobProgress(
        job_type="embedding_map", running=True, message="Starting…"
    )
    app.state.clip_map_progress = SimpleNamespace(
        snapshot=lambda: {"fraction": 0.42, "message": "Running UMAP…"}
    )
    client = TestClient(app, follow_redirects=False)

    running = client.get("/api/jobs/status?job_type=score").json()
    assert running["started_at"] == pytest.approx(started, abs=1e-3)
    assert running["phase_started_at"] == pytest.approx(phase_started, abs=1e-3)
    assert running["elapsed_seconds"] >= 19.5

    idle = client.get("/api/jobs/status?job_type=cluster").json()
    assert idle["started_at"] is None and idle["phase_started_at"] is None
    assert idle["elapsed_seconds"] == 0.0

    done = client.get("/api/jobs/status?job_type=export").json()
    assert done["done"] is True and done["processed"] == 100 and done["total"] == 100
    assert done["message"] == "Export complete."

    emap = client.get("/api/jobs/status?job_type=embedding_map").json()
    assert emap["running"] is True and emap["processed"] == 420 and emap["total"] == 1000
    assert emap["message"] == "Running UMAP…"


# ---------------------------------------------------------------------------
# Parametrized start / 503 / 409 / validation checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("job_type", ["index", "score", "cluster", "export", "rescan", "embed"])
def test_start_job_without_db_returns_503(client_no_db: TestClient, job_type: str) -> None:
    assert client_no_db.post(f"/api/jobs/{job_type}/start", json={}).status_code == 503


@pytest.mark.parametrize(
    ("job_type", "payload"),
    [
        ("index", {}),
        ("score", {}),
        ("cluster", {"threshold": 10, "window": 200, "min_size": 2}),
        ("export", {}),
        ("rescan", {}),
        ("rescan", {"mode": "full"}),
        ("embed", {}),
    ],
)
def test_start_job_returns_started_and_sets_progress(
    client_with_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    job_type: str,
    payload: dict[str, Any],
) -> None:
    started = _patch_noop_thread(monkeypatch)
    resp = client_with_db.post(f"/api/jobs/{job_type}/start", json=payload)
    assert resp.status_code == 200 and resp.json()["status"] == "started"
    assert len(started) == 1

    jobs = client_with_db.app.state.jobs  # type: ignore[union-attr]
    assert job_type in jobs and jobs[job_type].job_type == job_type and jobs[job_type].running


@pytest.mark.parametrize("job_type", ["index", "score", "cluster", "export", "rescan", "embed"])
def test_start_job_conflicts_when_running(client_with_db: TestClient, job_type: str) -> None:
    client_with_db.app.state.jobs[job_type] = JobProgress(  # type: ignore[union-attr]
        job_type=job_type, running=True
    )
    assert client_with_db.post(f"/api/jobs/{job_type}/start", json={}).status_code == 409


@pytest.mark.parametrize(
    ("endpoint", "payload", "detail_substr"),
    [
        ("/api/jobs/export/start", {"scorer_id": "blur"}, ""),
        ("/api/jobs/export/start", {"folder_mode": "bogus"}, "folder_mode"),
        (
            "/api/jobs/export/start",
            {"folder_mode": "category", "categories": "Only one category"},
            "Categories",
        ),
        ("/api/jobs/detect_faces/start", {"accelerator": "cpu"}, "accelerator"),
        ("/api/jobs/cluster_faces/start", {"method": "bogus"}, "method"),
        ("/api/jobs/rescan/start", {"mode": "bogus"}, ""),
    ],
)
def test_start_job_validation_errors(
    client_with_db: TestClient, endpoint: str, payload: dict[str, Any], detail_substr: str
) -> None:
    resp = client_with_db.post(endpoint, json=payload)
    assert resp.status_code == 400
    if detail_substr:
        assert detail_substr in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Score workers
# ---------------------------------------------------------------------------


def test_score_worker_runs_to_completion_with_empty_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    threads = _patch_tracking_thread(monkeypatch)
    assert (
        TestClient(app, follow_redirects=False).post("/api/jobs/score/start", json={}).status_code
        == 200
    )
    assert len(threads) == 1
    threads[0].join(timeout=5)
    assert app.state.jobs["score"].done is True and app.state.jobs["score"].error is None


def test_score_worker_runs_variants_in_one_shared_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All simple metrics fit in one shared-decode pass over the thumbnails."""
    conn = open_library_db(tmp_path)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    thumbs_dir = tmp_path / "thumbs"
    app.state.thumbs_dir = thumbs_dir
    for i in range(3):
        aid = _insert_asset(conn, f"p/{i}.jpg")
        _write_jpeg(thumb_path_for_id(thumbs_dir, aid), size=(20, 10), color=(i * 40, 50, 60))
    conn.commit()

    threads = _patch_tracking_thread(monkeypatch)
    resp = TestClient(app, follow_redirects=False).post(
        "/api/jobs/score/start", json={"scorer_id": "simple"}
    )
    assert resp.status_code == 200
    threads[0].join(timeout=10)

    job = app.state.jobs["score"]
    assert job.error is None and job.done is True and job.current_scorer_ids == []
    assert job.diagnostics["score_passes_total"] == 1
    assert job.diagnostics["score_variants_completed"] == 1
    assert job.diagnostics["score_shared_decodes"] == 3
    assert conn.execute("SELECT COUNT(DISTINCT metric_key) FROM asset_scores").fetchone()[0] == 4


def test_score_worker_overlaps_cpu_and_gpu_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both CPU-only and GPU scorers run in 'Run all', they overlap concurrently."""
    both_active, cpu_started, gpu_started = threading.Event(), threading.Event(), threading.Event()

    def _make_fake_scorer(
        scorer_id: str,
        metric_key: str,
        gpu_mb: int,
        my_ev: threading.Event,
        other_ev: threading.Event,
        val: float,
    ) -> type[BaseScorer]:
        class _FakeScorer(BaseScorer):
            @classmethod
            def spec(cls) -> ScorerSpec:
                return ScorerSpec(
                    scorer_id=scorer_id,
                    display_name=scorer_id,
                    description="test",
                    version="1",
                    variants=(
                        VariantSpec(
                            variant_id="v1",
                            display_name="v1",
                            description="test",
                            metrics=(
                                MetricSpec(
                                    key=metric_key, display_name=metric_key, description="t"
                                ),
                            ),
                        ),
                    ),
                    default_variant_id="v1",
                )

            @classmethod
            def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
                return gpu_mb

            @classmethod
            def is_available(cls) -> bool:
                return True

            def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
                my_ev.set()
                if other_ev.wait(timeout=2.0):
                    both_active.set()
                return [{metric_key: val} for _ in image_paths]

        return _FakeScorer

    fake_cpu = _make_fake_scorer("fake_cpu", "cpu_m", 0, cpu_started, gpu_started, 1.0)
    fake_gpu = _make_fake_scorer("fake_gpu", "gpu_m", 500, gpu_started, cpu_started, 2.0)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        lambda available_only=False: [fake_cpu, fake_gpu],
    )
    monkeypatch.delenv("TAKEOUT_RATER_SCORE_GROUP_MB", raising=False)

    photos_dir, db_root = tmp_path / "photos", tmp_path / "state"
    photos_dir.mkdir()
    conn = open_library_db(db_root)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    for i in range(2):
        aid = _insert_asset(conn, f"p/{i}.jpg", size_bytes=100)
        _write_jpeg(thumb_path_for_id(thumbs_dir, aid), size=(16, 16), color=(i * 50, 100, 150))
    conn.commit()

    app = create_app(photos_dir, conn, db_root=db_root)
    app.state.thumbs_dir = thumbs_dir
    threads = _patch_tracking_thread(monkeypatch)
    assert (
        TestClient(app, follow_redirects=False).post("/api/jobs/score/start", json={}).status_code
        == 200
    )
    threads[0].join(timeout=10)

    job = app.state.jobs["score"]
    assert job.error is None and job.done is True
    assert both_active.is_set(), "Expected CPU and GPU passes to run concurrently"
    rows = conn.execute("SELECT DISTINCT scorer_id FROM asset_scores ORDER BY scorer_id").fetchall()
    assert [r[0] for r in rows] == ["fake_cpu", "fake_gpu"]
    conn.close()


def test_close_scorers_closes_and_drops_all() -> None:
    closed: list[int] = []

    class _S:
        def __init__(self, n: int) -> None:
            self.n = n

        def close(self) -> None:
            closed.append(self.n)

    scorers: list[object] = [_S(1), object(), _S(2)]
    jobs_mod._close_scorers(scorers)
    assert closed == [1, 2] and scorers == []


# ---------------------------------------------------------------------------
# Face detection workers
# ---------------------------------------------------------------------------


def test_detect_faces_tensorrt_startup_failure_falls_back_to_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = open_library_db(tmp_path)
    asset_id = _insert_asset(conn, "Photos/face.jpg")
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
    _write_jpeg(thumb_path_for_id(tmp_path / "takeout-rater" / "thumbs", asset_id), size=(16, 16))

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
    monkeypatch.setattr(jobs_mod.threading, "Thread", _SyncThread)

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    resp = TestClient(app, follow_redirects=False).post(
        "/api/jobs/detect_faces/start", json={"accelerator": "tensorrt"}
    )
    assert resp.status_code == 200 and accelerators == ["tensorrt", "gpu"]
    progress = app.state.jobs["detect_faces"]
    assert (
        progress.done is True
        and progress.error is None
        and "Face detection complete" in progress.message
    )

    check_conn = open_library_db(tmp_path)
    try:
        params = json.loads(
            check_conn.execute("SELECT params_json FROM face_detection_runs").fetchone()[0]
        )
        assert params["accelerator"] == "gpu" and params["requested_accelerator"] == "tensorrt"
        assert check_conn.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0] == 1
        assert check_conn.execute("SELECT COUNT(*) FROM face_detection_runs").fetchone()[0] == 1
    finally:
        check_conn.close()


def test_detect_faces_job_uses_detect_from_array_over_detect_batched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Face detection job must call detect_from_array so TensorRT batching guard applies."""
    conn = open_library_db(tmp_path)
    aid = _insert_asset(conn, "Album/a.jpg", size_bytes=100)
    conn.commit()
    conn.close()
    _write_jpeg(thumb_path_for_id(library_state_dir(tmp_path) / "thumbs", aid))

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
    monkeypatch.setattr(jobs_mod.threading, "Thread", _SyncThread)

    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    resp = TestClient(app, follow_redirects=False).post(
        "/api/jobs/detect_faces/start", json={"accelerator": "tensorrt"}
    )
    assert resp.status_code == 200 and called == ["detect_from_array"]


# ---------------------------------------------------------------------------
# Rescan candidate selection & worker behavior
# ---------------------------------------------------------------------------


def test_list_asset_ids_needing_rescan_modes(tmp_path: Path) -> None:
    """missing_only selects NULL/outdated indexer_version; full selects every asset."""
    conn = open_library_db(tmp_path)
    id_null, id_current, id_old = (
        _insert_asset(conn, "a.jpg"),
        _insert_asset(conn, "b.jpg"),
        _insert_asset(conn, "c.jpg"),
    )
    conn.execute(
        "UPDATE assets SET indexer_version = ? WHERE id = ?", (CURRENT_INDEXER_VERSION, id_current)
    )
    conn.execute("UPDATE assets SET indexer_version = ? WHERE id = ?", (0, id_old))
    conn.commit()

    missing_ids = {row[0] for row in list_asset_ids_needing_rescan(conn, full=False)}
    assert {id_null, id_old} <= missing_ids and id_current not in missing_ids
    assert {id_null, id_current, id_old} <= {
        row[0] for row in list_asset_ids_needing_rescan(conn, full=True)
    }
    conn.close()


def test_rescan_worker_sets_indexer_version_and_links_albums_including_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rescan updates indexer_version and links assets to albums from relpath + asset_paths aliases."""
    conn = open_library_db(tmp_path)
    asset_id = _insert_asset(conn, "Photos from 2023/IMG_001.jpg")
    conn.execute(
        "INSERT INTO asset_paths (asset_id, relpath, indexed_at) VALUES (?, ?, ?)",
        (asset_id, "Summer Vacation 2023/IMG_001.jpg", int(time.time())),
    )
    conn.commit()
    conn.close()

    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="missing_only")
    assert progress.done and not progress.error

    check = open_library_db(tmp_path)
    try:
        assert (
            check.execute(
                "SELECT indexer_version FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()[0]
            == CURRENT_INDEXER_VERSION
        )
        album_names = {
            r[0]
            for r in check.execute(
                "SELECT al.name FROM albums al JOIN album_assets aa ON aa.album_id = al.id WHERE aa.asset_id = ?",
                (asset_id,),
            ).fetchall()
        }
        assert {"Photos from 2023", "Summer Vacation 2023"} <= album_names
    finally:
        check.close()


def test_rescan_finds_sidecar_missed_by_earlier_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assets indexed without a sidecar get one when the lookup now finds it."""
    (tmp_path / "Trip").mkdir()
    (tmp_path / "Trip" / "a-bearbeitet.jpg").write_bytes(b"x")
    sidecar = tmp_path / "Trip" / "a.jpg.supplemental-metadata.json"
    sidecar.write_text(
        json.dumps({"title": "a.jpg", "photoTakenTime": {"timestamp": "1599330566"}}),
        encoding="utf-8",
    )
    conn = open_library_db(tmp_path)
    asset_id = _insert_asset(conn, "Trip/a-bearbeitet.jpg", indexer_version=2)
    conn.commit()
    conn.close()

    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="missing_only")
    assert progress.done and not progress.error

    check = open_library_db(tmp_path)
    row = check.execute(
        "SELECT taken_at, sidecar_relpath FROM assets WHERE id = ?", (asset_id,)
    ).fetchone()
    check.close()
    assert tuple(row) == (1599330566, str(sidecar.relative_to(tmp_path)))


def test_rescan_full_regenerates_thumbnail_for_direct_photos_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full rescan must use the configured photos root, not only root/Takeout."""
    image_path = _write_jpeg(tmp_path / "Album" / "scan_test.jpg", color=(200, 100, 50))
    conn = open_library_db(tmp_path)
    asset_id = _insert_asset(conn, "Album/scan_test.jpg", size_bytes=image_path.stat().st_size)
    conn.commit()
    conn.close()

    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="full")
    assert progress.done and not progress.error
    assert thumb_path_for_id(tmp_path / "takeout-rater" / "thumbs", asset_id).exists()


def test_rescan_removes_photos_missing_from_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rescan deletes rows, scores, and thumbnails of photos whose files are gone."""
    conn = open_library_db(tmp_path)
    ids: dict[str, int] = {}
    for name in ("keep.jpg", "gone.jpg"):
        path = _write_jpeg(tmp_path / "Album" / name)
        ids[name] = _insert_asset(conn, f"Album/{name}", size_bytes=path.stat().st_size)
    conn.execute(
        "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value)"
        " VALUES (?, 's', 'v', 'm', 1.0)",
        (ids["gone.jpg"],),
    )
    conn.commit()
    conn.close()

    gone_thumb = thumb_path_for_id(tmp_path / "takeout-rater" / "thumbs", ids["gone.jpg"])
    gone_thumb.parent.mkdir(parents=True, exist_ok=True)
    gone_thumb.write_bytes(b"x")
    (tmp_path / "Album" / "gone.jpg").unlink()

    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="missing_only")
    assert progress.done and not progress.error and "1 missing photo(s) removed" in progress.message

    check = open_library_db(tmp_path)
    remaining = [r[0] for r in check.execute("SELECT relpath FROM assets")]
    scores = check.execute("SELECT COUNT(*) FROM asset_scores").fetchone()[0]
    check.close()
    assert remaining == ["Album/keep.jpg"] and scores == 0 and not gone_thumb.exists()


def test_rescan_skips_thumbnail_decompression_bomb_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DecompressionBombError on one photo must not abort the rescan job."""
    path = _write_jpeg(tmp_path / "Album" / "huge_pano.jpg", size=(32, 32))
    conn = open_library_db(tmp_path)
    aid = _insert_asset(conn, "Album/huge_pano.jpg", size_bytes=path.stat().st_size)
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "takeout_rater.indexing.thumbnailer.generate_thumbnail",
        lambda *_a, **_kw: (_ for _ in ()).throw(Image.DecompressionBombError("too big")),
    )
    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="missing_only")
    assert progress.done and not progress.error

    check = open_library_db(tmp_path)
    row = check.execute("SELECT indexer_version FROM assets WHERE id = ?", (aid,)).fetchone()
    check.close()
    assert row is not None and row[0] == CURRENT_INDEXER_VERSION


def test_rescan_keeps_failed_siglip2_batch_eligible_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed SigLIP 2 batch during rescan must remain eligible for missing_only rescan."""
    path = _write_jpeg(tmp_path / "Album" / "photo.jpg")
    conn = open_library_db(tmp_path)
    aid = _insert_asset(conn, "Album/photo.jpg", size_bytes=path.stat().st_size)
    conn.commit()
    conn.close()

    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_ for _ in ()).throw(ImportError("clip unavailable in test")),
    )
    monkeypatch.setattr("takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: True)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.encode_siglip2_uint8_batch",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA OOM")),
    )

    progress = _run_rescan_sync(tmp_path, monkeypatch, mode="missing_only", disable_ml=False)
    assert progress.done and not progress.error

    check = open_library_db(tmp_path)
    row = check.execute("SELECT indexer_version FROM assets WHERE id = ?", (aid,)).fetchone()
    needing = [r[0] for r in list_asset_ids_needing_rescan(check, full=False)]
    check.close()
    assert row is not None and row[0] < CURRENT_INDEXER_VERSION and aid in needing


# ---------------------------------------------------------------------------
# Indexing resume: phash filled in for partially-indexed assets
# ---------------------------------------------------------------------------


def test_run_index_fills_missing_phash_for_existing_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-indexing computes and stores phash for pre-existing assets missing one."""
    _disable_ml_backbones(monkeypatch)
    photos_root, db_root = tmp_path / "photos", tmp_path / "state"
    img_path = _write_jpeg(photos_root / "Photos from 2023" / "test.jpg", color=(200, 100, 50))

    lib_db = library_db_path(db_root)
    lib_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(lib_db))
    conn.row_factory = sqlite3.Row
    migrate(conn)
    _insert_asset(conn, "Photos from 2023/test.jpg", size_bytes=img_path.stat().st_size)
    conn.commit()
    conn.close()

    conn2 = open_library_db(db_root)
    assert conn2.execute("SELECT COUNT(*) FROM phash").fetchone()[0] == 0
    run_index(photos_root, conn2, db_root=db_root)
    conn2.close()

    check = open_library_db(db_root)
    phash_count = check.execute("SELECT COUNT(*) FROM phash").fetchone()[0]
    check.close()
    assert phash_count == 1, "phash must be computed even for assets already in the DB"
