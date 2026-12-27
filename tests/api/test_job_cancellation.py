"""Tests for rescan cancellation and cancelling all jobs on a library change."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import takeout_rater.api.jobs as jobs_mod
from takeout_rater.api.jobs import JobProgress, cancel_all_jobs
from takeout_rater.db.connection import open_library_db
from takeout_rater.ui.app import create_app


def _add_asset(db_root: Path, name: str) -> int:
    from takeout_rater.db.queries import upsert_asset

    conn = open_library_db(db_root)
    asset_id = upsert_asset(
        conn,
        {  # type: ignore[call-arg]
            "relpath": name,
            "filename": name,
            "ext": ".jpg",
            "mime": "image/jpeg",
            "size_bytes": 1,
        },
    )
    conn.commit()
    conn.close()
    return asset_id


class _DeferredThread:
    """Stand-in for ``threading.Thread`` that records the target instead of starting it."""

    targets: list = []

    def __init__(self, target=None, daemon=None, name=None) -> None:  # noqa: ANN001
        self._target = target

    def start(self) -> None:
        _DeferredThread.targets.append(self._target)


# ---------------------------------------------------------------------------
# POST /api/jobs/rescan/cancel
# ---------------------------------------------------------------------------


def test_cancel_rescan_without_running_job_returns_404(tmp_path: Path) -> None:
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    assert client.post("/api/jobs/rescan/cancel").status_code == 404


def test_cancel_rescan_stops_worker_before_next_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled rescan leaves remaining assets untouched and says it was cancelled."""
    asset_id = _add_asset(tmp_path, "a.jpg")
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)

    _DeferredThread.targets = []
    monkeypatch.setattr(jobs_mod.threading, "Thread", _DeferredThread)

    assert client.post("/api/jobs/rescan/start", json={}).status_code == 200
    resp = client.post("/api/jobs/rescan/cancel")
    assert resp.status_code == 200
    assert resp.json() == {"status": "cancelling"}

    # Run the worker now that cancellation was requested.
    assert len(_DeferredThread.targets) == 1
    _DeferredThread.targets[0]()

    status = client.get("/api/jobs/status", params={"job_type": "rescan"}).json()
    assert status["running"] is False
    assert status["done"] is True
    assert status["cancelled"] is True
    assert status["error"] is None
    assert "cancelled" in status["message"].lower()
    assert status["processed"] == 0

    conn = open_library_db(tmp_path)
    row = conn.execute("SELECT indexer_version FROM assets WHERE id = ?", (asset_id,)).fetchone()
    conn.close()
    assert row[0] is None


def test_jobs_page_has_rescan_cancel_button(tmp_path: Path) -> None:
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    html = client.get("/jobs").text
    assert 'id="btn-cancel-rescan"' in html
    assert "cancelJob('rescan')" in html


# ---------------------------------------------------------------------------
# cancel_all_jobs
# ---------------------------------------------------------------------------


def _fake_running_job(job_type: str, stops: bool) -> JobProgress:
    """A running JobProgress whose fake worker stops on cancel (or never, if *stops* is False)."""
    progress = JobProgress(job_type=job_type, running=True)
    if stops:

        def _worker() -> None:
            progress.cancel_event.wait(5)
            progress.running = False
            progress.done = True

        threading.Thread(target=_worker, daemon=True).start()
    return progress


def test_cancel_all_jobs_cancels_running_jobs_and_clears_table(tmp_path: Path) -> None:
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    rescan = _fake_running_job("rescan", stops=True)
    score = _fake_running_job("score", stops=True)
    finished = JobProgress(job_type="export", running=False, done=True)
    app.state.jobs = {"rescan": rescan, "score": score, "export": finished}

    cancelled = cancel_all_jobs(app, wait_seconds=2)

    assert sorted(cancelled) == ["rescan", "score"]
    assert rescan.cancel_event.is_set() and score.cancel_event.is_set()
    assert not finished.cancel_event.is_set()
    assert rescan.running is False and score.running is False
    assert app.state.jobs == {}


def test_cancel_all_jobs_detaches_job_that_does_not_stop_in_time(tmp_path: Path) -> None:
    """A slow worker must not block the new library from starting the same job type."""
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    stuck = _fake_running_job("cluster", stops=False)
    app.state.jobs = {"cluster": stuck}

    assert cancel_all_jobs(app, wait_seconds=0.1) == ["cluster"]
    assert stuck.cancel_event.is_set()
    assert app.state.jobs == {}


# ---------------------------------------------------------------------------
# Loading a library cancels running jobs
# ---------------------------------------------------------------------------


@pytest.fixture()
def _no_config_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    import takeout_rater.api.config_routes as routes_mod

    monkeypatch.setattr(routes_mod, "set_current_library", lambda p, db_root=None: None)
    monkeypatch.setattr(jobs_mod, "_start_index_job", lambda app, photos_root, db_root: None)


@pytest.mark.usefixtures("_no_config_writes")
def test_loading_new_library_cancels_running_jobs(tmp_path: Path) -> None:
    old_root = tmp_path / "old"
    old_root.mkdir()
    app = create_app(old_root, open_library_db(old_root), db_root=old_root)
    client = TestClient(app, follow_redirects=False)
    rescan = _fake_running_job("rescan", stops=True)
    app.state.jobs = {"rescan": rescan}

    new_photos = tmp_path / "new_photos"
    new_photos.mkdir()
    new_state = tmp_path / "new_state"
    new_state.mkdir()
    resp = client.post(
        "/api/config/photos-root", json={"path": str(new_photos), "db_root": str(new_state)}
    )

    assert resp.status_code == 200
    assert rescan.cancel_event.is_set()
    assert "rescan" not in app.state.jobs


@pytest.mark.usefixtures("_no_config_writes")
def test_switching_to_known_library_cancels_running_jobs(tmp_path: Path) -> None:
    old_root = tmp_path / "old"
    old_root.mkdir()
    known_root = tmp_path / "known"
    known_root.mkdir()
    open_library_db(known_root).close()  # an already-indexed library

    app = create_app(old_root, open_library_db(old_root), db_root=old_root)
    client = TestClient(app, follow_redirects=False)
    rescan = _fake_running_job("rescan", stops=True)
    embed = _fake_running_job("embed", stops=True)
    app.state.jobs = {"rescan": rescan, "embed": embed}

    resp = client.post(
        "/api/config/switch-library",
        json={"db_root": str(known_root), "photos_root": str(known_root)},
    )

    assert resp.status_code == 200
    assert rescan.cancel_event.is_set() and embed.cancel_event.is_set()
    assert app.state.jobs == {}
    # The new library can start a rescan straight away.
    assert client.get("/api/jobs/status", params={"job_type": "rescan"}).json()["running"] is False


def test_reset_library_refuses_while_detached_worker_still_runs(tmp_path: Path) -> None:
    """A worker detached by a library switch may still hold the DB open; reset must wait."""
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    stuck = _fake_running_job("cluster", stops=False)
    app.state.jobs = {"cluster": stuck}
    cancel_all_jobs(app, wait_seconds=0.1)

    resp = client.post("/api/config/reset-library")
    assert resp.status_code == 409
    assert "cluster" in resp.json()["detail"]

    stuck.running = False
    stuck.done = True
    assert jobs_mod.running_job_types(app) == []


def test_cancel_score_sets_cancelling_message_immediately(tmp_path: Path) -> None:
    """POST /api/jobs/score/cancel immediately updates status message to Cancelling…."""
    app = create_app(tmp_path, open_library_db(tmp_path), db_root=tmp_path)
    client = TestClient(app, follow_redirects=False)
    progress = JobProgress(job_type="score", running=True, message="Scoring blur… 10/100")
    app.state.jobs = {"score": progress}

    resp = client.post("/api/jobs/score/cancel")
    assert resp.status_code == 200
    assert resp.json() == {"status": "cancelling"}
    assert progress.cancel_event.is_set()

    status = client.get("/api/jobs/status", params={"job_type": "score"}).json()
    assert status["running"] is True
    assert status["cancelled"] is True
    assert status["message"] == "Cancelling…"
