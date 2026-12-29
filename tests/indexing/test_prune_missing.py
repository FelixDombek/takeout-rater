"""Re-index removes photos whose files are gone from disk."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest

from takeout_rater.db.connection import open_library_db
from takeout_rater.indexing.prune import prune_missing_assets
from takeout_rater.indexing.run import run_index
from takeout_rater.indexing.thumbnailer import thumb_path_for_id


@pytest.fixture(autouse=True)
def disable_clip_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _photo(path: Path, shade: int) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40 + shade, 30), (shade * 7 % 256, 10, 0)).save(path, "JPEG")


def _ids_by_relpath(conn) -> dict[str, int]:
    return {r[1]: r[0] for r in conn.execute("SELECT id, relpath FROM assets")}


def _add_derived_rows(conn, asset_id: int) -> None:
    now = int(time.time())
    conn.execute(
        "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value,"
        " scorer_version, scored_at) VALUES (?, 's', 'v', 'm', 1.0, '1', ?)",
        (asset_id, now),
    )
    conn.execute(
        "INSERT INTO clip_embeddings (asset_id, embedding, computed_at) VALUES (?, x'00', ?)",
        (asset_id, now),
    )
    conn.execute(
        "INSERT INTO image_embeddings (asset_id, model_key, dim, embedding, computed_at)"
        " VALUES (?, 'k', 1, x'00', ?)",
        (asset_id, now),
    )
    conn.execute(
        "INSERT INTO ocr_text (asset_id, text, text_folded, source, engine, processed_at)"
        " VALUES (?, 'hello', 'hello', 'thumb', 'test', ?)",
        (asset_id, now),
    )
    conn.commit()


def test_reindex_removes_deleted_photos_and_their_data(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    for i in range(4):
        _photo(photos / "Album" / f"img{i}.jpg", i)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    ids = _ids_by_relpath(conn)
    gone = ids["Album/img1.jpg"]
    kept = ids["Album/img2.jpg"]
    _add_derived_rows(conn, gone)
    _add_derived_rows(conn, kept)
    # A duplicate cluster of the deleted photo and one other is no longer a cluster.
    conn.execute("INSERT INTO clustering_runs (id, method, created_at) VALUES (1, 'phash', 0)")
    conn.execute("INSERT INTO clusters (id, method, run_id, created_at) VALUES (1, 'phash', 1, 0)")
    conn.execute(
        "INSERT INTO cluster_members (cluster_id, asset_id, is_representative)"
        " VALUES (1, ?, 1), (1, ?, 0)",
        (gone, kept),
    )
    conn.commit()
    thumbs_dir = db_root / "takeout-rater" / "thumbs"
    assert thumb_path_for_id(thumbs_dir, gone).exists()

    (photos / "Album" / "img1.jpg").unlink()
    progress = run_index(photos, conn, db_root=db_root)

    assert progress.pruned == 1
    assert progress.diagnostics["assets_pruned"] == 1
    assert progress.diagnostics["thumbnails_pruned"] == 1
    assert "Album/img1.jpg" not in _ids_by_relpath(conn)
    for table in (
        "asset_scores",
        "clip_embeddings",
        "image_embeddings",
        "ocr_text",
        "phash",
        "album_assets",
        "cluster_members",
    ):
        n = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE asset_id = ?", (gone,)).fetchone()[0]
        assert n == 0, table
    assert (
        conn.execute("SELECT COUNT(*) FROM asset_scores WHERE asset_id = ?", (kept,)).fetchone()[0]
        == 1
    )
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM ocr_text_fts WHERE ocr_text_fts MATCH 'hello'"
        ).fetchone()[0]
        == 1
    )
    assert conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0] == 0
    assert not thumb_path_for_id(thumbs_dir, gone).exists()
    assert thumb_path_for_id(thumbs_dir, kept).exists()
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


def test_moved_photo_keeps_its_asset_and_scores(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    _photo(photos / "Old" / "a.jpg", 1)
    _photo(photos / "Old" / "b.jpg", 2)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    asset_id = _ids_by_relpath(conn)["Old/a.jpg"]
    _add_derived_rows(conn, asset_id)

    (photos / "New").mkdir()
    shutil.move(photos / "Old" / "a.jpg", photos / "New" / "a.jpg")
    progress = run_index(photos, conn, db_root=db_root)

    assert progress.pruned == 0
    assert progress.diagnostics["asset_paths_promoted"] == 1
    assert _ids_by_relpath(conn)["New/a.jpg"] == asset_id
    assert conn.execute("SELECT COUNT(*) FROM asset_paths").fetchone()[0] == 0
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM asset_scores WHERE asset_id = ?", (asset_id,)
        ).fetchone()[0]
        == 1
    )
    conn.close()


def test_deleted_duplicate_path_is_dropped(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    _photo(photos / "A" / "x.jpg", 3)
    (photos / "B").mkdir()
    shutil.copy(photos / "A" / "x.jpg", photos / "B" / "x.jpg")
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    assert conn.execute("SELECT COUNT(*) FROM asset_paths").fetchone()[0] == 1

    # Workers run in parallel, so either copy may have become the main path.
    duplicate = conn.execute("SELECT relpath FROM asset_paths").fetchone()[0]
    main = conn.execute("SELECT relpath FROM assets").fetchone()[0]
    (photos / duplicate).unlink()
    progress = run_index(photos, conn, db_root=db_root)

    assert progress.pruned == 0
    assert progress.diagnostics["asset_paths_pruned"] == 1
    assert conn.execute("SELECT COUNT(*) FROM asset_paths").fetchone()[0] == 0
    assert list(_ids_by_relpath(conn)) == [main]
    conn.close()


def test_empty_photos_folder_does_not_wipe_library(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    _photo(photos / "Album" / "a.jpg", 1)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    (photos / "Album" / "a.jpg").unlink()
    progress = run_index(photos, conn, db_root=db_root)

    assert progress.found == 0
    assert progress.pruned == 0
    assert len(_ids_by_relpath(conn)) == 1
    conn.close()


def test_prune_skips_when_every_photo_would_go(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    _photo(photos / "Album" / "a.jpg", 1)
    _photo(photos / "Album" / "b.jpg", 2)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    # Photos folder now holds unrelated files only (e.g. wrong folder chosen).
    other = tmp_path / "other"
    _photo(other / "c.jpg", 9)
    result = prune_missing_assets(conn, photos / "nowhere", db_root / "thumbs", {"c.jpg"})
    assert result.assets_removed == 0
    assert result.skipped_reason

    shutil.rmtree(photos / "Album")
    result = prune_missing_assets(conn, other, db_root / "thumbs", {"c.jpg"})
    assert result.assets_removed == 0
    assert "all 2 previously indexed photos" in result.skipped_reason
    assert len(_ids_by_relpath(conn)) == 2
    conn.close()


def test_cancelled_index_does_not_prune(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    _photo(photos / "Album" / "a.jpg", 1)
    _photo(photos / "Album" / "b.jpg", 2)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    (photos / "Album" / "a.jpg").unlink()
    progress = run_index(photos, conn, db_root=db_root, cancel_check=lambda: True)

    assert progress.pruned == 0
    assert "Album/a.jpg" in _ids_by_relpath(conn)
    conn.close()


def test_reindex_against_wrong_folder_keeps_old_library(tmp_path: Path) -> None:
    """New photos indexed from a wrong folder must not hide a full wipe."""
    photos = tmp_path / "photos"
    _photo(photos / "Album" / "a.jpg", 1)
    _photo(photos / "Album" / "b.jpg", 2)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    other = tmp_path / "other"
    _photo(other / "c.jpg", 9)
    progress = run_index(other, conn, db_root=db_root)

    assert progress.pruned == 0
    assert "previously indexed" in progress.prune_skipped_reason
    assert {"Album/a.jpg", "Album/b.jpg", "c.jpg"} <= set(_ids_by_relpath(conn))
    conn.close()


def test_face_cluster_gets_new_representative(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    for i in range(3):
        _photo(photos / "Album" / f"p{i}.jpg", i)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    ids = _ids_by_relpath(conn)
    conn.execute("INSERT INTO face_detection_runs (id, model_id, started_at) VALUES (1, 'm', 0)")
    conn.execute(
        "INSERT INTO face_cluster_runs (id, detection_run_id, method, created_at)"
        " VALUES (1, 1, 'm', 0)"
    )
    conn.execute(
        "INSERT INTO face_clusters (id, run_id, label, created_at) VALUES (1, 1, 'Ann', 0)"
    )
    for face_id, rel in enumerate(("Album/p0.jpg", "Album/p1.jpg", "Album/p2.jpg"), start=1):
        conn.execute(
            "INSERT INTO face_embeddings (id, asset_id, run_id, bbox_x1, bbox_y1, bbox_x2,"
            " bbox_y2, embedding, computed_at) VALUES (?, ?, 1, 0, 0, 1, 1, x'00', 0)",
            (face_id, ids[rel]),
        )
        conn.execute(
            "INSERT INTO face_cluster_members (cluster_id, face_id, distance,"
            " is_representative) VALUES (1, ?, ?, ?)",
            (face_id, face_id * 0.1, 1 if face_id == 1 else 0),
        )
    conn.commit()

    (photos / "Album" / "p0.jpg").unlink()
    run_index(photos, conn, db_root=db_root)

    reps = conn.execute(
        "SELECT face_id FROM face_cluster_members WHERE is_representative = 1"
    ).fetchall()
    assert [r[0] for r in reps] == [2]
    conn.close()
