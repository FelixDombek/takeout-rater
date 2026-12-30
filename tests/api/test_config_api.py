"""Tests for the config API endpoints, /setup page, and health probe."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import takeout_rater.api.config_routes as routes_mod
import takeout_rater.api.jobs as jobs_mod
import takeout_rater.config as cfg_mod
from takeout_rater.api.jobs import JobProgress
from takeout_rater.db.connection import library_db_path, library_state_dir, open_library_db
from takeout_rater.db.queries import CURRENT_INDEXER_VERSION
from takeout_rater.ui.app import create_app


@pytest.fixture()
def client() -> TestClient:
    """App with no library configured (unconfigured mode)."""
    return TestClient(create_app(None, None), follow_redirects=False)


def test_health_and_unconfigured_redirects(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    root = client.get("/")
    assert root.status_code in (302, 307)
    assert root.headers["location"] == "/setup"

    assert client.get("/assets").status_code == 503


def test_get_config_and_libraries(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(routes_mod, "get_photos_root", lambda: None)
    monkeypatch.setattr(routes_mod, "get_db_root", lambda: None)
    assert client.get("/api/config").json()["photos_root"] is None

    db_root = tmp_path / "state"
    library = {
        "id": "photos-123",
        "name": "Photos",
        "photos_root": str(tmp_path / "Photos"),
        "db_root": str(db_root),
    }
    monkeypatch.setattr(routes_mod, "get_photos_root", lambda: tmp_path)
    monkeypatch.setattr(routes_mod, "get_db_root", lambda: db_root)
    monkeypatch.setattr(routes_mod, "list_libraries", lambda: [library])

    data = client.get("/api/config").json()
    assert data["photos_root"] == str(tmp_path)
    assert data["db_root"] == str(db_root)
    assert data["libraries"] == [library]


def test_performance_config_round_trip_and_validation(client: TestClient) -> None:
    resp = client.get("/api/config/performance")
    assert resp.status_code == 200
    assert resp.json() == {
        "accelerator": "tensorrt",
        "clip_batch_size": 128,
        "score_batch_size": 128,
        "clip_fp16": True,
    }

    resp = client.post(
        "/api/config/performance",
        json={
            "accelerator": "cuda",
            "clip_batch_size": 96,
            "score_batch_size": 256,
            "clip_fp16": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["performance"] == {
        "accelerator": "cuda",
        "clip_batch_size": 96,
        "score_batch_size": 256,
        "clip_fp16": False,
    }
    assert client.get("/api/config/performance").json() == resp.json()["performance"]

    for bad_payload in (
        {"accelerator": "tensorrt", "clip_batch_size": 999, "clip_fp16": True},
        {
            "accelerator": "tensorrt",
            "clip_batch_size": 128,
            "score_batch_size": 512,
            "clip_fp16": True,
        },
        {"accelerator": "invalid", "clip_batch_size": 128, "clip_fp16": True},
    ):
        assert client.post("/api/config/performance", json=bad_payload).status_code == 400


def test_library_status_unconfigured_and_configured(client: TestClient, tmp_path: Path) -> None:
    unconf = client.get("/api/library/status").json()
    assert unconf["photos_root"] is None
    assert unconf["db_schema_version"] is None
    assert unconf["db_scan_version"] == CURRENT_INDEXER_VERSION

    conn = open_library_db(tmp_path)
    try:
        c = TestClient(create_app(tmp_path, conn, db_root=tmp_path), follow_redirects=False)
        conf = c.get("/api/library/status").json()
        assert conf["photos_root"] == str(tmp_path)
        assert isinstance(conf["db_schema_version"], int) and conf["db_schema_version"] > 0
        assert conf["db_scan_version"] == CURRENT_INDEXER_VERSION
    finally:
        conn.close()


def test_set_photos_root_configures_app_and_triggers_index(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    saved: list[tuple[Path, Path | None]] = []
    started: list[tuple[Path, Path]] = []

    monkeypatch.setattr(
        routes_mod, "set_current_library", lambda p, db_root=None: saved.append((p, db_root))
    )
    monkeypatch.setattr(
        jobs_mod,
        "_start_index_job",
        lambda app, photos_root, db_root: started.append((photos_root, db_root)),
    )

    db_root = tmp_path / "state"
    db_root.mkdir()
    assert client.app.state.db_conn is None  # type: ignore[union-attr]

    resp = client.post(
        "/api/config/photos-root",
        json={"path": str(tmp_path), "db_root": str(db_root)},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert saved == [(tmp_path.resolve(), db_root.resolve())]
    assert started == [(tmp_path.resolve(), db_root.resolve())]
    assert client.app.state.db_conn is not None  # type: ignore[union-attr]
    assert client.app.state.photos_root == tmp_path.resolve()  # type: ignore[union-attr]
    assert client.get("/assets").status_code == 200


def test_set_photos_root_default_db_root_and_validation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app_dir = tmp_path / ".takeout_rater"
    monkeypatch.setattr(routes_mod, "get_app_dir", lambda: app_dir)
    monkeypatch.setattr(
        routes_mod,
        "default_db_root_for_photos_root",
        lambda p: app_dir / f"{p.name}-id",
    )
    monkeypatch.setattr(routes_mod, "set_current_library", lambda p, db_root=None: None)
    monkeypatch.setattr(jobs_mod, "_start_index_job", lambda app, photos_root, db_root: None)

    resp = client.post("/api/config/photos-root", json={"path": str(tmp_path)})
    assert resp.status_code == 200
    db_root = Path(resp.json()["db_root"])
    assert db_root == app_dir / f"{tmp_path.name}-id"
    assert db_root.exists()

    # Nonexistent path and regular file both return 400
    assert (
        client.post(
            "/api/config/photos-root",
            json={"path": "/this/path/does/not/exist/xyz", "db_root": str(tmp_path)},
        ).status_code
        == 400
    )
    f = tmp_path / "file.txt"
    f.write_text("hello")
    assert (
        client.post(
            "/api/config/photos-root",
            json={"path": str(f), "db_root": str(tmp_path)},
        ).status_code
        == 400
    )


def test_setup_page_renders_form_known_libraries_and_reset(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cfg_mod, "get_photos_root", lambda: None)
    monkeypatch.setattr(cfg_mod, "get_db_root", lambda: None)
    monkeypatch.setattr(cfg_mod, "get_app_dir", lambda: tmp_path / ".takeout_rater")
    monkeypatch.setattr(
        cfg_mod,
        "list_libraries",
        lambda: [
            {
                "id": "photos-123",
                "name": "Holiday Photos",
                "photos_root": str(tmp_path / "Holiday Photos"),
                "db_root": str(tmp_path / "state"),
            }
        ],
    )

    resp = client.get("/setup")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "path-input" in resp.text
    assert "Holiday Photos" in resp.text

    monkeypatch.setattr(cfg_mod, "get_photos_root", lambda: tmp_path)
    monkeypatch.setattr(cfg_mod, "get_db_root", lambda: tmp_path / "state")
    resp_conf = client.get("/setup")
    assert resp_conf.status_code == 200
    assert "btn-reset-library" in resp_conf.text


def test_reset_library_deletes_database_and_starts_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos_root = tmp_path / "photos"
    photos_root.mkdir()
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    conn.execute("CREATE TABLE marker (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO marker (id) VALUES (1)")
    conn.commit()
    thumbs_dir = library_state_dir(db_root) / "thumbs"
    thumbs_dir.mkdir(parents=True)
    (thumbs_dir / "old-thumb.jpg").write_bytes(b"old")

    calls: list[Path] = []
    monkeypatch.setattr(
        jobs_mod,
        "_start_index_job",
        lambda app, photos_root, db_root=None: calls.append(photos_root),
    )

    client = TestClient(create_app(photos_root, conn, db_root=db_root), follow_redirects=False)
    resp = client.post("/api/config/reset-library")

    assert resp.status_code == 200
    assert calls == [photos_root]
    db_path = library_db_path(db_root)
    assert db_path.exists()
    assert not thumbs_dir.exists()

    check = sqlite3.connect(db_path)
    try:
        marker = check.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'marker'"
        ).fetchone()
    finally:
        check.close()
    assert marker is None


def test_reset_library_rejects_while_job_running(tmp_path: Path) -> None:
    photos_root = tmp_path / "photos"
    photos_root.mkdir()
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    try:
        app = create_app(photos_root, conn, db_root=db_root)
        app.state.jobs["score"] = JobProgress(job_type="score", running=True)  # type: ignore[union-attr]
        client = TestClient(app, follow_redirects=False)
        assert client.post("/api/config/reset-library").status_code == 409
    finally:
        conn.close()
