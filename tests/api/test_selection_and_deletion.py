"""Tests for multi-select photo actions, deletion candidate queue, and delete job."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from takeout_rater.db.connection import open_db, open_library_db
from takeout_rater.db.schema import CURRENT_SCHEMA_VERSION, migrate
from takeout_rater.indexing.prune import delete_assets
from takeout_rater.indexing.run import run_index
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.ui.app import create_app


@pytest.fixture(autouse=True)
def _disable_embedding_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _write_photo(path: Path, shade: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40 + shade, 30), (shade * 23 % 256, 40, 80)).save(path, "JPEG")


def _indexed_library(tmp_path: Path, count: int = 4) -> tuple[Path, Path, sqlite3.Connection]:
    photos = tmp_path / "photos"
    for i in range(count):
        _write_photo(photos / "AlbumA" / f"img{i}.jpg", i + 1)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    return photos, db_root, conn


def _ids_by_name(conn: sqlite3.Connection) -> dict[str, int]:
    return {str(r[1]): int(r[0]) for r in conn.execute("SELECT id, filename FROM assets")}


# ---------------------------------------------------------------------------
# Schema migration v24 -> v25
# ---------------------------------------------------------------------------


def test_migration_v24_to_current_creates_deletion_candidates_and_favorite_override(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.sqlite"
    conn = open_db(db_path)
    migrate(conn)
    # Simulate a pre-v25 database without deletion_candidates or asset_favorite_overrides.
    conn.execute("DROP TABLE deletion_candidates")
    conn.execute("DROP TABLE asset_favorite_overrides")
    conn.execute("PRAGMA user_version = 24")
    conn.commit()

    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert "deletion_candidates" in tables
    assert "asset_favorite_overrides" in tables

    # Insert an asset and a candidate, then verify ON DELETE CASCADE.
    conn.execute(
        "INSERT INTO assets (sha256, relpath, filename, ext, size_bytes, indexed_at)"
        " VALUES ('abc', 'a/p.jpg', 'p.jpg', '.jpg', 100, 1)"
    )
    aid = int(conn.execute("SELECT id FROM assets WHERE sha256 = 'abc'").fetchone()[0])
    conn.execute("INSERT INTO deletion_candidates (asset_id, added_at) VALUES (?, 1)", (aid,))
    conn.commit()
    conn.execute("DELETE FROM assets WHERE id = ?", (aid,))
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM deletion_candidates").fetchone()[0] == 0
    conn.close()


# ---------------------------------------------------------------------------
# Selection actions: favorite & add to album
# ---------------------------------------------------------------------------


def test_selection_favorite_and_unfavorite(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    r_empty = client.post("/api/selection/favorite", json={"asset_ids": [], "favorited": True})
    assert r_empty.status_code == 400

    target = [ids["img0.jpg"], ids["img2.jpg"]]
    r_fav = client.post("/api/selection/favorite", json={"asset_ids": target, "favorited": True})
    assert r_fav.status_code == 200
    assert r_fav.json() == {"updated": 2, "favorited": True}

    rows = dict(conn.execute("SELECT id, favorited FROM assets").fetchall())
    assert rows[ids["img0.jpg"]] == 1
    assert rows[ids["img1.jpg"]] in (None, 0)
    assert rows[ids["img2.jpg"]] == 1

    r_unfav = client.post(
        "/api/selection/favorite", json={"asset_ids": [ids["img0.jpg"]], "favorited": False}
    )
    assert r_unfav.status_code == 200
    assert r_unfav.json() == {"updated": 1, "favorited": False}
    rows = dict(conn.execute("SELECT id, favorited FROM assets").fetchall())
    assert rows[ids["img0.jpg"]] == 0
    assert rows[ids["img2.jpg"]] == 1
    conn.close()


def test_selection_add_to_new_and_existing_album(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # Create a new manual album via selection endpoint.
    r_new = client.post(
        "/api/selection/album",
        json={"asset_ids": [ids["img0.jpg"], ids["img1.jpg"]], "new_album_name": "Summer Picks"},
    )
    assert r_new.status_code == 200
    payload = r_new.json()
    assert payload["album_name"] == "Summer Picks"
    assert payload["added"] == 2
    album_id = payload["album_id"]

    # Listing albums returns photo_count matching the created album.
    r_list = client.get("/api/albums")
    assert r_list.status_code == 200
    albums_by_name = {a["name"]: a for a in r_list.json()["albums"]}
    assert "Summer Picks" in albums_by_name
    assert albums_by_name["Summer Picks"]["photo_count"] == 2

    # Case-insensitive reuse when creating with same name in different casing.
    r_reuse = client.post(
        "/api/selection/album",
        json={"asset_ids": [ids["img2.jpg"]], "new_album_name": "summer picks"},
    )
    assert r_reuse.status_code == 200
    assert r_reuse.json()["album_id"] == album_id

    # Adding by explicit album_id works; non-existent album returns 404.
    r_add = client.post(
        "/api/selection/album",
        json={"asset_ids": [ids["img0.jpg"]], "album_id": album_id},
    )
    assert r_add.status_code == 200
    assert r_add.json()["album_id"] == album_id

    r_missing = client.post(
        "/api/selection/album",
        json={"asset_ids": [ids["img0.jpg"]], "album_id": 99999},
    )
    assert r_missing.status_code == 404

    member_ids = {
        int(r[0])
        for r in conn.execute(
            "SELECT asset_id FROM album_assets WHERE album_id = ?", (album_id,)
        ).fetchall()
    }
    assert member_ids == {ids["img0.jpg"], ids["img1.jpg"], ids["img2.jpg"]}
    conn.close()


# ---------------------------------------------------------------------------
# Deletion candidates CRUD + library status badge count
# ---------------------------------------------------------------------------


def test_deletion_candidates_crud_and_library_status(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    assert client.get("/api/library/status").json()["deletion_candidates_count"] == 0
    assert client.get("/api/deletion-candidates").json() == {"count": 0, "items": []}

    r_add = client.post(
        "/api/deletion-candidates",
        json={"asset_ids": [ids["img0.jpg"], ids["img1.jpg"]]},
    )
    assert r_add.status_code == 200
    assert r_add.json() == {"added": 2, "count": 2}
    assert client.get("/api/library/status").json()["deletion_candidates_count"] == 2

    listing = client.get("/api/deletion-candidates").json()
    assert listing["count"] == 2
    assert {it["asset_id"] for it in listing["items"]} == {ids["img0.jpg"], ids["img1.jpg"]}

    ids_only = client.get("/api/deletion-candidates?ids_only=1").json()
    assert ids_only["count"] == 2
    assert set(ids_only["asset_ids"]) == {ids["img0.jpg"], ids["img1.jpg"]}

    # Remove one candidate.
    r_rm = client.delete(f"/api/deletion-candidates/{ids['img0.jpg']}")
    assert r_rm.status_code == 200
    assert r_rm.json() == {"removed": 1, "count": 1}
    assert client.get("/api/library/status").json()["deletion_candidates_count"] == 1

    # Clear remaining candidates.
    r_clear = client.delete("/api/deletion-candidates")
    assert r_clear.status_code == 200
    assert r_clear.json() == {"removed": 1, "count": 0}
    assert client.get("/api/library/status").json()["deletion_candidates_count"] == 0
    conn.close()


# ---------------------------------------------------------------------------
# delete_assets engine: DB-only vs physical trash + safety
# ---------------------------------------------------------------------------


def test_delete_assets_db_only_keeps_files_on_disk(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    gone = ids["img1.jpg"]
    kept = ids["img0.jpg"]

    now = int(time.time())
    conn.execute("INSERT INTO deletion_candidates (asset_id, added_at) VALUES (?, ?)", (gone, now))
    conn.execute(
        "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value,"
        " scorer_version, scored_at) VALUES (?, 's', 'v', 'm', 0.5, '1', ?)",
        (gone, now),
    )
    conn.commit()
    assert thumb_path_for_id(thumbs_dir, gone).exists()

    result = delete_assets(conn, [gone], thumbs_dir, photos_root=photos, physical=False)

    assert result.assets_deleted == 1
    assert result.files_trashed == 0
    assert result.errors == []
    # Original file remains untouched on disk.
    assert (photos / "AlbumA" / "img1.jpg").exists()
    # DB rows, thumbnail, and deletion_candidates entry are gone.
    assert conn.execute("SELECT COUNT(*) FROM assets WHERE id = ?", (gone,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM assets WHERE id = ?", (kept,)).fetchone()[0] == 1
    assert (
        conn.execute("SELECT COUNT(*) FROM asset_scores WHERE asset_id = ?", (gone,)).fetchone()[0]
        == 0
    )
    assert conn.execute("SELECT COUNT(*) FROM deletion_candidates").fetchone()[0] == 0
    assert not thumb_path_for_id(thumbs_dir, gone).exists()
    assert thumb_path_for_id(thumbs_dir, kept).exists()
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


def test_delete_assets_physical_trashes_originals_aliases_sidecars_and_handles_errors(
    tmp_path: Path,
) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    ok_id = ids["img0.jpg"]
    fail_id = ids["img1.jpg"]

    # Add a duplicate alias path and a sidecar JSON for img0.jpg.
    alias_rel = "AlbumB/img0_copy.jpg"
    sidecar_rel = "AlbumA/img0.jpg.json"
    _write_photo(photos / alias_rel, 1)
    (photos / sidecar_rel).write_text('{"title": "img0.jpg"}', encoding="utf-8")
    now = int(time.time())
    conn.execute(
        "INSERT INTO asset_paths (asset_id, relpath, indexed_at) VALUES (?, ?, ?)",
        (ok_id, alias_rel, now),
    )
    conn.execute(
        "UPDATE assets SET sidecar_relpath = ? WHERE id = ?",
        (sidecar_rel, ok_id),
    )
    conn.executemany(
        "INSERT INTO deletion_candidates (asset_id, added_at) VALUES (?, ?)",
        [(ok_id, now), (fail_id, now)],
    )
    conn.commit()

    trashed: list[Path] = []

    def fake_trash(path_str: str) -> None:
        p = Path(path_str)
        if p.name == "img1.jpg":
            raise OSError("locked file")
        trashed.append(p.resolve())
        p.unlink()

    result = delete_assets(
        conn,
        [ok_id, fail_id],
        thumbs_dir,
        photos_root=photos,
        physical=True,
        trash_fn=fake_trash,
    )

    assert result.assets_deleted == 1
    assert result.files_trashed == 3
    assert result.failed_assets == 1
    assert len(result.errors) == 1
    assert "locked file" in result.errors[0]
    assert set(trashed) == {
        (photos / "AlbumA" / "img0.jpg").resolve(),
        (photos / alias_rel).resolve(),
        (photos / sidecar_rel).resolve(),
    }
    # ok_id was removed; fail_id stayed in assets & deletion_candidates.
    assert conn.execute("SELECT COUNT(*) FROM assets WHERE id = ?", (ok_id,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM assets WHERE id = ?", (fail_id,)).fetchone()[0] == 1
    remaining_q = [
        int(r[0]) for r in conn.execute("SELECT asset_id FROM deletion_candidates").fetchall()
    ]
    assert remaining_q == [fail_id]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


def test_delete_assets_physical_refuses_path_outside_root(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=1)
    ids = _ids_by_name(conn)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    aid = ids["img0.jpg"]

    outside = tmp_path / "secret.jpg"
    _write_photo(outside, 9)
    conn.execute("UPDATE assets SET relpath = ? WHERE id = ?", ("../secret.jpg", aid))
    conn.commit()

    trashed: list[str] = []
    result = delete_assets(
        conn,
        [aid],
        thumbs_dir,
        photos_root=photos,
        physical=True,
        trash_fn=trashed.append,
    )

    assert result.assets_deleted == 0
    assert result.failed_assets == 1
    assert trashed == []
    assert outside.exists()
    assert len(result.errors) == 1
    assert "outside library" in result.errors[0]
    assert conn.execute("SELECT COUNT(*) FROM assets WHERE id = ?", (aid,)).fetchone()[0] == 1
    conn.close()


def test_delete_assets_physical_preserves_sidecar_shared_with_unselected_asset(
    tmp_path: Path,
) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=2)
    ids = _ids_by_name(conn)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    orig_id = ids["img0.jpg"]
    edited_id = ids["img1.jpg"]

    # Both original and edited asset share the same sidecar JSON (as find_sidecar produces).
    shared_sidecar = "AlbumA/img0.jpg.supplemental-metadata.json"
    (photos / shared_sidecar).write_text('{"title": "img0.jpg"}', encoding="utf-8")
    conn.execute(
        "UPDATE assets SET sidecar_relpath = ? WHERE id IN (?, ?)",
        (shared_sidecar, orig_id, edited_id),
    )
    conn.commit()

    trashed: list[Path] = []

    def fake_trash(path_str: str) -> None:
        p = Path(path_str)
        trashed.append(p.resolve())
        p.unlink()

    # Delete ONLY the edited copy — shared sidecar must be preserved for the unselected original!
    res1 = delete_assets(
        conn, [edited_id], thumbs_dir, photos_root=photos, physical=True, trash_fn=fake_trash
    )
    assert res1.assets_deleted == 1
    assert res1.files_trashed == 1
    assert (photos / shared_sidecar).exists()
    assert trashed == [(photos / "AlbumA" / "img1.jpg").resolve()]

    # Now delete the original too — with no surviving reference, the sidecar IS trashed.
    res2 = delete_assets(
        conn, [orig_id], thumbs_dir, photos_root=photos, physical=True, trash_fn=fake_trash
    )
    assert res2.assets_deleted == 1
    assert res2.files_trashed == 2
    assert not (photos / shared_sidecar).exists()
    assert (photos / shared_sidecar).resolve() in trashed
    conn.close()


# ---------------------------------------------------------------------------
# Background delete job API + UI smoke checks
# ---------------------------------------------------------------------------


def _wait_for_job(client: TestClient, job_type: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/jobs/status?job_type={job_type}").json()
        if not data["running"]:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_type!r} did not finish within {timeout}s")


def test_delete_job_empty_queue_completes_cleanly(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=1)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    resp = client.post("/api/jobs/delete/start", json={"physical": False})
    assert resp.status_code == 200
    st = _wait_for_job(client, "delete")
    assert st["done"] is True
    assert st["error"] is None
    assert "empty" in st["message"].lower()
    conn.close()


def test_delete_job_runs_db_only_and_physical_modes(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=3)
    ids = _ids_by_name(conn)
    app = create_app(photos, conn, db_root=db_root)
    trashed: list[str] = []

    def fake_trash(path_str: str) -> None:
        trashed.append(Path(path_str).name)
        Path(path_str).unlink()

    app.state.delete_trash_fn = fake_trash
    client = TestClient(app)

    # 1) DB-only delete of img0.jpg
    client.post("/api/deletion-candidates", json={"asset_ids": [ids["img0.jpg"]]})
    r1 = client.post("/api/jobs/delete/start", json={"physical": False})
    assert r1.status_code == 200
    st1 = _wait_for_job(client, "delete")
    assert st1["done"] is True
    assert st1["error"] is None
    assert (photos / "AlbumA" / "img0.jpg").exists()
    assert trashed == []
    assert client.get("/api/deletion-candidates").json()["count"] == 0
    lib_status = client.get("/api/library/status").json()
    assert lib_status["deletion_candidates_count"] == 0
    assert lib_status["deletion_job_running"] is False
    assert lib_status["deletion_result_key"] is not None

    # Undismissed completion banner does NOT block queueing new photos.
    r_add2 = client.post("/api/deletion-candidates", json={"asset_ids": [ids["img1.jpg"]]})
    assert r_add2.status_code == 200
    assert r_add2.json() == {"added": 1, "count": 1}

    # Dismissing the banner clears deletion_result_key while leaving the new staging queue intact.
    r_dismiss = client.post("/api/jobs/delete/dismiss")
    assert r_dismiss.status_code == 200
    assert client.get("/api/library/status").json()["deletion_result_key"] is None
    assert client.get("/api/deletion-candidates").json()["count"] == 1

    # 2) Physical delete of img1.jpg
    r2 = client.post("/api/jobs/delete/start", json={"physical": True})
    assert r2.status_code == 200
    st2 = _wait_for_job(client, "delete")
    assert st2["done"] is True
    assert st2["error"] is None
    assert "Trash" in st2["message"]
    assert trashed == ["img1.jpg"]
    assert not (photos / "AlbumA" / "img1.jpg").exists()
    assert client.get("/api/deletion-candidates").json()["count"] == 0
    conn.close()


def test_deletion_detached_fifo_batches_and_failure_requeue(tmp_path: Path) -> None:
    import threading

    photos, db_root, conn = _indexed_library(tmp_path, count=4)
    ids = _ids_by_name(conn)
    app = create_app(photos, conn, db_root=db_root)

    batch1_started = threading.Event()
    release_batch1 = threading.Event()
    trashed: list[str] = []

    def blocking_trash(path_str: str) -> None:
        name = Path(path_str).name
        if name == "img0.jpg":
            batch1_started.set()
            release_batch1.wait(timeout=5.0)
        if name == "img2.jpg":
            raise OSError("simulated lock error")
        trashed.append(name)
        Path(path_str).unlink()

    app.state.delete_trash_fn = blocking_trash
    client = TestClient(app)

    # Batch 1 (physical): img0.jpg — starts and pauses inside blocking_trash.
    client.post("/api/deletion-candidates", json={"asset_ids": [ids["img0.jpg"]]})
    r1 = client.post("/api/jobs/delete/start", json={"physical": True})
    assert r1.status_code == 200
    assert r1.json()["status"] == "started"
    assert batch1_started.wait(timeout=5.0)

    # Staging queue is immediately empty and open for new selections while Batch 1 runs!
    assert client.get("/api/deletion-candidates").json()["count"] == 0
    # In-flight photo appears in inflight_ids (dimmed dark red), not staging asset_ids.
    ids_only = client.get("/api/deletion-candidates?ids_only=1").json()
    assert ids_only["count"] == 0
    assert ids_only["asset_ids"] == []
    assert ids["img0.jpg"] in ids_only["inflight_ids"]
    # Dismissing while actively running is rejected.
    assert client.post("/api/jobs/delete/dismiss").status_code == 409

    # Queue Batch 2 (physical: img1.jpg + img2.jpg where img2.jpg will fail) while Batch 1 runs.
    r_stage2 = client.post(
        "/api/deletion-candidates", json={"asset_ids": [ids["img1.jpg"], ids["img2.jpg"]]}
    )
    assert r_stage2.status_code == 200
    assert r_stage2.json() == {"added": 2, "count": 2}
    r2 = client.post("/api/jobs/delete/start", json={"physical": True})
    assert r2.status_code == 200
    assert r2.json()["status"] == "queued"
    assert r2.json()["waiting_batches"] == 1
    assert client.get("/api/deletion-candidates").json()["count"] == 0

    # Release Batch 1; runner drains Batch 1 then Batch 2 in FIFO order.
    release_batch1.set()
    st = _wait_for_job(client, "delete")
    assert st["done"] is True
    assert st["error"] is None
    assert "across 2 batches" in st["message"]
    assert "1 failed" in st["message"]
    assert trashed == ["img0.jpg", "img1.jpg"]

    # Failed img2.jpg was automatically returned to the staging queue; img3.jpg untouched.
    remaining = client.get("/api/deletion-candidates").json()
    assert remaining["count"] == 1
    assert [it["asset_id"] for it in remaining["items"]] == [ids["img2.jpg"]]
    remaining_assets = {str(r[0]) for r in conn.execute("SELECT filename FROM assets").fetchall()}
    assert remaining_assets == {"img2.jpg", "img3.jpg"}
    conn.close()


def test_delete_job_cancel_endpoint(tmp_path: Path) -> None:
    from takeout_rater.api.jobs import JobProgress

    photos, db_root, conn = _indexed_library(tmp_path, count=1)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # Not running -> 404
    assert client.post("/api/jobs/delete/cancel").status_code == 404

    # Running -> 200 and sets cancel_event
    prog = JobProgress(job_type="delete", running=True, message="Running…")
    app.state.jobs["delete"] = prog
    resp = client.post("/api/jobs/delete/cancel")
    assert resp.status_code == 200
    assert resp.json() == {"status": "cancelling"}
    assert prog.cancel_event.is_set()
    conn.close()


def test_ui_includes_selection_mode_and_deletion_queue(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=2)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    r_assets = client.get("/assets")
    assert r_assets.status_code == 200
    assert "selection-mode.css" in r_assets.text
    assert "selection-mode.js" in r_assets.text
    assert 'id="nav-delete-pill"' in r_assets.text
    assert 'data-page-size="' in r_assets.text

    r_jobs = client.get("/jobs")
    assert r_jobs.status_code == 200
    assert 'id="card-delete"' in r_jobs.text
    assert 'id="delete-queue-list"' in r_jobs.text
    assert 'id="delete-physical"' in r_jobs.text
    conn.close()


def test_browse_range_ids_returns_ordered_slice_with_filters(tmp_path: Path) -> None:
    photos, db_root, conn = _indexed_library(tmp_path, count=6)
    # Give deterministic taken_at timestamps so ordering is strictly predictable.
    rows = conn.execute("SELECT id, filename FROM assets ORDER BY filename").fetchall()
    ordered_ids: list[int] = []
    for idx, (aid, _fname) in enumerate(rows):
        conn.execute("UPDATE assets SET taken_at = ? WHERE id = ?", (1_700_000_000 + idx * 10, aid))
        ordered_ids.append(int(aid))
    conn.commit()
    # Default browse order is taken_at DESC, id DESC.
    desc_ids = list(reversed(ordered_ids))

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # Inclusive slice [1..4]
    r_slice = client.get("/assets?range_start=1&range_end=4")
    assert r_slice.status_code == 200
    assert r_slice.json() == {"asset_ids": desc_ids[1:5]}

    # Reversed bounds (Shift-clicking upwards) return the same slice.
    r_rev = client.get("/assets?range_start=4&range_end=1")
    assert r_rev.status_code == 200
    assert r_rev.json() == {"asset_ids": desc_ids[1:5]}

    # Respects active browse filters (e.g. favorited=1).
    fav_ids = [desc_ids[0], desc_ids[2], desc_ids[4]]
    client.post("/api/selection/favorite", json={"asset_ids": fav_ids, "favorited": True})
    r_fav = client.get("/assets?favorited=1&range_start=0&range_end=1")
    assert r_fav.status_code == 200
    assert r_fav.json() == {"asset_ids": [desc_ids[0], desc_ids[2]]}
    conn.close()


def test_user_favorite_override_survives_reindex_with_sidecar(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "AlbumA"
    _write_photo(album / "fav_me.jpg", 1)
    _write_photo(album / "unfav_me.jpg", 2)
    (album / "fav_me.jpg.supplemental-metadata.json").write_text(
        '{"title": "fav_me.jpg", "favorited": false}', encoding="utf-8"
    )
    (album / "unfav_me.jpg.supplemental-metadata.json").write_text(
        '{"title": "unfav_me.jpg", "favorited": true}', encoding="utf-8"
    )

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    ids = _ids_by_name(conn)

    # Initial sidecar values applied.
    initial = dict(conn.execute("SELECT id, favorited FROM assets").fetchall())
    assert initial[ids["fav_me.jpg"]] == 0
    assert initial[ids["unfav_me.jpg"]] == 1

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)
    client.post(
        "/api/selection/favorite", json={"asset_ids": [ids["fav_me.jpg"]], "favorited": True}
    )
    client.post(
        "/api/selection/favorite", json={"asset_ids": [ids["unfav_me.jpg"]], "favorited": False}
    )

    # Re-indexing must preserve both user favorite edits despite disagreeing sidecars.
    run_index(photos, conn, db_root=db_root)
    after = dict(conn.execute("SELECT id, favorited FROM assets").fetchall())
    assert after[ids["fav_me.jpg"]] == 1
    assert after[ids["unfav_me.jpg"]] == 0
    conn.close()


def test_also_delete_from_disk_after_db_only_deletion(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "AlbumA"
    _write_photo(album / "img0.jpg", 10)
    _write_photo(album / "img1.jpg", 20)
    _write_photo(album / "img2.jpg", 30)
    (album / "img0.jpg.supplemental-metadata.json").write_text(
        '{"title": "img0.jpg"}', encoding="utf-8"
    )

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    ids = _ids_by_name(conn)

    app = create_app(photos, conn, db_root=db_root)
    trashed: list[str] = []

    def fake_trash(path_str: str) -> None:
        trashed.append(Path(path_str).name)
        Path(path_str).unlink()

    app.state.delete_trash_fn = fake_trash
    client = TestClient(app)

    # Banner includes the follow-up disk-delete button.
    r_jobs = client.get("/jobs")
    assert r_jobs.status_code == 200
    assert 'id="btn-delete-from-disk"' in r_jobs.text

    # Before any DB-only deletion, trash-last returns 400.
    assert client.post("/api/jobs/delete/trash-last").status_code == 400

    # 1) DB-only deletion of img0.jpg + img1.jpg.
    client.post(
        "/api/deletion-candidates",
        json={"asset_ids": [ids["img0.jpg"], ids["img1.jpg"]]},
    )
    r1 = client.post("/api/jobs/delete/start", json={"physical": False})
    assert r1.status_code == 200
    st1 = _wait_for_job(client, "delete")
    assert st1["done"] is True
    assert st1["error"] is None
    assert st1["diagnostics"]["can_delete_from_disk"] is True
    assert st1["diagnostics"]["untrashed_assets"] == 2
    assert (album / "img0.jpg").exists()
    assert (album / "img1.jpg").exists()
    assert (album / "img0.jpg.supplemental-metadata.json").exists()
    assert trashed == []

    # 2) Trigger follow-up "Also delete from disk".
    r_disk = client.post("/api/jobs/delete/trash-last")
    assert r_disk.status_code == 200
    st_disk = _wait_for_job(client, "delete")
    assert st_disk["done"] is True
    assert st_disk["error"] is None
    assert "Recycle Bin / Trash" in st_disk["message"]
    assert st_disk["diagnostics"]["can_delete_from_disk"] is False
    assert set(trashed) == {"img0.jpg", "img1.jpg", "img0.jpg.supplemental-metadata.json"}
    assert not (album / "img0.jpg").exists()
    assert not (album / "img1.jpg").exists()
    assert not (album / "img0.jpg.supplemental-metadata.json").exists()
    assert (album / "img2.jpg").exists()

    # Clicking again is rejected since nothing remains pending on disk.
    assert client.post("/api/jobs/delete/trash-last").status_code == 400

    # 3) Sidecar-only failure keeps retry enabled so trash-last can finish the sidecar.
    (album / "img2.jpg.supplemental-metadata.json").write_text(
        '{"title": "img2.jpg"}', encoding="utf-8"
    )
    run_index(photos, conn, db_root=db_root)
    ids2 = _ids_by_name(conn)
    client.post("/api/deletion-candidates", json={"asset_ids": [ids2["img2.jpg"]]})
    assert client.post("/api/jobs/delete/start", json={"physical": False}).status_code == 200
    st2 = _wait_for_job(client, "delete")
    assert st2["diagnostics"]["can_delete_from_disk"] is True

    fail_sidecar_once = {"armed": True}

    def flaky_trash(path_str: str) -> None:
        name = Path(path_str).name
        if name.endswith(".json") and fail_sidecar_once["armed"]:
            fail_sidecar_once["armed"] = False
            raise OSError("locked sidecar")
        trashed.append(name)
        Path(path_str).unlink()

    app.state.delete_trash_fn = flaky_trash
    assert client.post("/api/jobs/delete/trash-last").status_code == 200
    st_retry = _wait_for_job(client, "delete")
    assert not (album / "img2.jpg").exists()
    assert (album / "img2.jpg.supplemental-metadata.json").exists()
    assert st_retry["diagnostics"]["can_delete_from_disk"] is True

    # Retrying trash-last now trashes the remaining sidecar and clears pending disk work.
    assert client.post("/api/jobs/delete/trash-last").status_code == 200
    st_retry_ok = _wait_for_job(client, "delete")
    assert not (album / "img2.jpg.supplemental-metadata.json").exists()
    assert st_retry_ok["diagnostics"]["can_delete_from_disk"] is False
    assert client.post("/api/jobs/delete/trash-last").status_code == 400

    # 4) DB-only deletion followed by banner dismiss clears the pending disk list.
    _write_photo(album / "img3.jpg", 40)
    run_index(photos, conn, db_root=db_root)
    ids3 = _ids_by_name(conn)
    client.post("/api/deletion-candidates", json={"asset_ids": [ids3["img3.jpg"]]})
    assert client.post("/api/jobs/delete/start", json={"physical": False}).status_code == 200
    st3 = _wait_for_job(client, "delete")
    assert st3["diagnostics"]["can_delete_from_disk"] is True
    assert client.post("/api/jobs/delete/dismiss").status_code == 200
    assert client.post("/api/jobs/delete/trash-last").status_code == 400
    assert (album / "img3.jpg").exists()
    conn.close()
