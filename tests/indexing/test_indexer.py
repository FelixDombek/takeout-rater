"""Integration tests for the index CLI command and run_index pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from takeout_rater.cli import main
from takeout_rater.db.connection import library_db_path, library_state_dir, open_library_db
from takeout_rater.db.queries import (
    count_assets,
    count_image_embeddings,
    get_asset_alias_paths,
    get_asset_by_relpath,
    list_assets,
    load_embedding_matrix,
)
from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY
from takeout_rater.indexing.run import (
    IndexProgress,
    _env_float,
    _env_int,
    _SlowOnnxBatchGuard,
    run_index,
)
from takeout_rater.indexing.thumbnailer import thumb_path_for_id

FIXTURE_TAKEOUT = Path(__file__).parent.parent / "fixtures" / "takeout_tree" / "Takeout"


@pytest.fixture()
def library_root(tmp_path: Path) -> Path:
    photos_link = tmp_path / "photos"
    photos_link.symlink_to(FIXTURE_TAKEOUT.resolve(), target_is_directory=True)
    return photos_link


@pytest.fixture(autouse=True)
def disable_ml_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _db_root_for(photos_root: Path) -> Path:
    return photos_root.parent / "state"


def _index_args(photos_root: Path) -> list[str]:
    return ["index", "--db-root", str(_db_root_for(photos_root)), str(photos_root)]


def _open_test_db(photos_root: Path):
    return open_library_db(_db_root_for(photos_root))


def _save_jpg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (48, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, "JPEG")
    return path


# ── index CLI command ────────────────────────────────────────────────────────


def test_index_command_error_empty_and_db_root(tmp_path: Path) -> None:
    state = tmp_path / "state"
    assert main(["index", "--db-root", str(state), str(tmp_path / "does_not_exist")]) == 1

    photos = tmp_path / "photos"
    photos.mkdir()
    state.mkdir()
    assert main(["index", "--db-root", str(state), str(photos)]) == 0
    assert library_db_path(state).exists()
    assert not library_db_path(photos).exists()

    conn = open_library_db(state)
    progress = run_index(photos, conn, db_root=state)
    conn.close()
    assert progress.done and progress.error is None
    assert progress.diagnostics["assets_found"] == 0
    assert "scan_seconds" in progress.diagnostics


def test_index_command_end_to_end_and_idempotent(library_root: Path) -> None:
    assert main(_index_args(library_root)) == 0
    assert library_db_path(_db_root_for(library_root)).exists()

    conn = _open_test_db(library_root)
    total = count_assets(conn)
    assert total >= 2

    row = get_asset_by_relpath(conn, "Photos from 2023/IMG_20230615_142301.jpg")
    assert row is not None
    assert row.taken_at == 1686836381
    assert row.title == "IMG_20230615_142301.jpg"
    assert row.origin_type == "mobileUpload"
    assert row.geo_lat == pytest.approx(48.0)

    rows = list_assets(conn=conn, limit=1000)
    conn.close()
    digests = [r.sha256 for r in rows if r.sha256 is not None]
    assert digests and all(len(d) == 64 and int(d, 16) >= 0 for d in digests)

    thumbs_dir = _db_root_for(library_root) / "takeout-rater" / "thumbs"
    assert len(list(thumbs_dir.rglob("*.jpg"))) >= 1

    assert main(_index_args(library_root)) == 0
    conn = _open_test_db(library_root)
    rows_after = list_assets(conn=conn, limit=1000)
    conn.close()
    relpaths = [r.relpath for r in rows_after]
    assert len(relpaths) == total == len(set(relpaths))


@pytest.mark.parametrize(
    ("subdir", "album", "filename"),
    [
        ("Google Photos", "Photos from 2023", "img.jpg"),
        ("Google Fotos", "Fotos aus 2023", "bild.jpg"),
    ],
)
def test_index_google_photos_subdir(tmp_path: Path, subdir: str, album: str, filename: str) -> None:
    takeout = tmp_path / "Takeout"
    photos_dir = takeout / subdir
    (photos_dir / album).mkdir(parents=True)
    (photos_dir / album / filename).write_bytes(b"\xff\xd8\xff")
    (takeout / "Google Drive").mkdir()
    (takeout / "Google Drive" / "drive_image.jpg").write_bytes(b"\xff\xd8\xff")

    assert main(_index_args(photos_dir)) == 0
    conn = _open_test_db(photos_dir)
    rows = list_assets(conn, limit=100)
    expected = f"{album}/{filename}"
    by_relpath = get_asset_by_relpath(conn, expected)
    conn.close()

    assert [r.relpath for r in rows] == [expected]
    assert by_relpath is not None


# ── run_index pipeline ───────────────────────────────────────────────────────


def test_run_index_progress_and_idempotency(library_root: Path) -> None:
    scanning_calls: list[IndexProgress] = []
    processing_calls: list[IndexProgress] = []

    def _cb(p: IndexProgress) -> None:
        if p.phase == "scanning":
            scanning_calls.append(p)
        elif p.phase == "processing" and not p.done:
            processing_calls.append(p)

    conn = _open_test_db(library_root)
    progress = run_index(library_root, conn, db_root=_db_root_for(library_root), on_progress=_cb)
    first_total = count_assets(conn)

    assert progress.done and not progress.running and progress.error is None
    assert progress.phase == "processing"
    assert progress.dirs_scanned > 0 and progress.dirs_scanned == progress.total_dirs
    assert progress.indexed >= 2 and progress.found == progress.indexed == first_total
    assert scanning_calls and processing_calls

    run_index(library_root, conn, db_root=_db_root_for(library_root))
    rows = list_assets(conn=conn, limit=1000)
    second_total = count_assets(conn)
    conn.close()
    assert second_total == first_total == len({r.relpath for r in rows})


def test_stale_thumbnail_overwritten_after_db_reset(tmp_path: Path) -> None:
    photos_root, db_root = tmp_path / "photos", tmp_path / "state"
    db_root.mkdir()

    photo_a = _save_jpg(photos_root / "Album" / "photo_A.jpg", (255, 0, 0), (64, 64))
    main(["index", "--db-root", str(db_root), str(photos_root)])

    thumb_1 = thumb_path_for_id(library_state_dir(db_root) / "thumbs", 1)
    with Image.open(thumb_1) as t:
        r, g, b = t.getpixel((0, 0))
    assert r > 200 and g < 50 and b < 50

    library_db_path(db_root).unlink()
    photo_a.unlink()
    _save_jpg(photos_root / "Album" / "photo_B.jpg", (0, 0, 255), (64, 64))
    main(["index", "--db-root", str(db_root), str(photos_root)])

    with Image.open(thumb_1) as t:
        r, g, b = t.getpixel((0, 0))
    assert b > 200 and r < 50 and g < 50


def test_run_index_deduplicates_aliases_and_reloads_thumbnails(tmp_path: Path) -> None:
    photos_root, db_root = tmp_path / "photos", tmp_path / "db"
    img1 = _save_jpg(photos_root / "AlbumA" / "photo1.jpg", (10, 20, 30))
    _save_jpg(photos_root / "AlbumA" / "photo2.jpg", (200, 100, 50))
    (photos_root / "AlbumB").mkdir(parents=True)
    (photos_root / "AlbumB" / "photo1_copy.jpg").write_bytes(img1.read_bytes())

    conn = open_library_db(db_root)
    first = run_index(photos_root, conn, db_root=db_root, compute_siglip2=False)
    rows = list_assets(conn=conn, limit=100)
    assert len(rows) == 2
    assert first.diagnostics["assets_found"] == 3
    assert first.diagnostics["assets_new"] == 2
    assert first.diagnostics["assets_aliases"] == 1
    assert first.diagnostics["thumbnails_generated"] >= 2
    assert first.diagnostics["thumbnails_reloaded"] == 0

    aliases = [p for r in rows for p in get_asset_alias_paths(conn, r.id)]
    assert len(aliases) == 1
    assert {r.relpath for r in rows} | set(aliases) == {
        "AlbumA/photo1.jpg",
        "AlbumA/photo2.jpg",
        "AlbumB/photo1_copy.jpg",
    }

    conn.execute("DELETE FROM phash")
    conn.commit()
    second = run_index(photos_root, conn, db_root=db_root, compute_siglip2=False)
    conn.close()
    assert second.diagnostics["thumbnails_generated"] == 0
    assert second.diagnostics["thumbnails_reloaded"] >= 2
    assert second.diagnostics["metadata_indexed"] == 0


# ── Embedding backbones & helpers ────────────────────────────────────────────


def test_run_index_batches_clip_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    photos_root, db_root = tmp_path / "photos", tmp_path / "state"
    for idx in range(8):
        _save_jpg(photos_root / f"img{idx}.jpg", (idx * 20, 40, 80), (24, 24))

    conn = open_library_db(db_root)
    batch_sizes: list[int] = []

    class _FakeClipModel:
        def encode_image(self, batch):  # type: ignore[no-untyped-def]
            batch_sizes.append(int(batch.shape[0]))
            out = torch.zeros(batch.shape[0], 768)
            out[:, 0] = 1.0
            return out

    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: True)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (
            _FakeClipModel(),
            lambda _img: torch.zeros(3, 224, 224),
            None,
            torch.device("cpu"),
        ),
    )
    monkeypatch.setenv("TAKEOUT_RATER_CLIP_ACCELERATOR", "torch")
    monkeypatch.delenv("TAKEOUT_RATER_CLIP_BATCH_SIZE", raising=False)

    progress = run_index(photos_root, conn, db_root=db_root)
    assert conn.execute("SELECT COUNT(*) FROM clip_embeddings").fetchone()[0] == 8
    assert batch_sizes and max(batch_sizes) > 1
    assert progress.diagnostics["clip_embeddings_computed"] == 8
    assert progress.diagnostics["clip_batches"] >= 1
    conn.close()


def test_run_index_passes_shared_cache_and_batch_size_to_clip_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    import takeout_rater.config as cfg

    photos_root, db_root = tmp_path / "photos", tmp_path / "db"
    _save_jpg(photos_root / "Album" / "img.jpg", (10, 20, 30), (64, 64))
    conn = open_library_db(db_root)
    monkeypatch.setattr(cfg, "_CONFIG_FILE", tmp_path / "app" / "config.json")

    calls: list[tuple[Path, str, int]] = []

    def _fake_onnx(cache_dir: Path, accelerator: str = "auto", max_batch_size: int = 128) -> None:
        calls.append((cache_dir, accelerator, max_batch_size))
        return None

    class _FakeClipModel:
        def encode_image(self, batch):  # type: ignore[no-untyped-def]
            out = torch.zeros(batch.shape[0], 768)
            out[:, 0] = 1.0
            return out

    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: True)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda: (_FakeClipModel(), lambda _img: None, None, "cpu"),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_onnx_session", _fake_onnx
    )

    run_index(photos_root, conn, db_root=db_root, clip_accelerator="tensorrt", clip_batch_size=96)
    conn.close()
    assert calls == [(tmp_path / "app" / "cache" / "onnxruntime-clip", "tensorrt", 96)]


def test_run_index_computes_siglip2_embeddings_in_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    photos_root, db_root = tmp_path / "photos", tmp_path / "db"
    for idx in range(3):
        _save_jpg(photos_root / "Album" / f"img_{idx}.jpg", (idx * 40, 20, 30), (64, 48))

    conn = open_library_db(db_root)
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_encode(batch_uint8, **_kwargs):  # type: ignore[no-untyped-def]
        seen_shapes.append(tuple(batch_uint8.shape))
        out = np.zeros((len(batch_uint8), 1152), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    class _FakeTrtSession:
        def get_providers(self) -> list[str]:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr("takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: True)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.get_siglip2_trt_session",
        lambda **_kw: (_FakeTrtSession(), lambda x: x),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.encode_siglip2_uint8_batch", _fake_encode
    )

    progress = run_index(
        photos_root, conn, db_root=db_root, clip_accelerator="tensorrt", compute_siglip2=True
    )
    assert progress.diagnostics["siglip2_embeddings_computed"] == 3
    assert progress.diagnostics["siglip2_batches"] >= 1
    assert count_image_embeddings(conn, SIGLIP2_MODEL_KEY) == 3
    ids, mat = load_embedding_matrix(conn, SIGLIP2_MODEL_KEY)
    assert len(ids) == 3 and mat.shape == (3, 1152)
    assert all(shape[1:] == (256, 256, 3) for shape in seen_shapes)
    conn.close()


def test_slow_onnx_guard_warmup_strikes_scaling_and_clamping() -> None:
    guard = _SlowOnnxBatchGuard(seconds_per_batch=10, strikes=3, reference_batch_size=128)
    assert guard.observe(60.0, 128) is False  # warm-up batch never triggers fallback
    assert guard.observe(12.0, 128) is False
    assert guard.observe(12.0, 128) is False
    assert guard.observe(2.0, 128) is False  # fast batch resets streak
    assert guard.streak == 0
    assert [guard.observe(12.0, 128) for _ in range(3)] == [False, False, True]

    scaled = _SlowOnnxBatchGuard(seconds_per_batch=10, strikes=1, reference_batch_size=128)
    assert (scaled.limit_for(16), scaled.limit_for(512)) == (10.0, 40.0)
    assert [scaled.observe(t, 512) for t in (1.0, 30.0, 41.0)] == [False, False, True]

    clamped = _SlowOnnxBatchGuard(seconds_per_batch=0, strikes=0, reference_batch_size=0)
    assert (clamped.seconds_per_batch, clamped.strikes, clamped.reference_batch_size) == (1.0, 1, 1)


def test_env_number_helpers_fall_back_on_bad_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAKEOUT_RATER_TEST_NUM", "10s")
    assert _env_float("TAKEOUT_RATER_TEST_NUM", 10.0) == 10.0
    assert _env_int("TAKEOUT_RATER_TEST_NUM", 3) == 3
    monkeypatch.setenv("TAKEOUT_RATER_TEST_NUM", "2.5")
    assert _env_float("TAKEOUT_RATER_TEST_NUM", 10.0) == 2.5
    monkeypatch.setenv("TAKEOUT_RATER_TEST_NUM", "4")
    assert _env_int("TAKEOUT_RATER_TEST_NUM", 3) == 4
    monkeypatch.delenv("TAKEOUT_RATER_TEST_NUM")
    assert _env_int("TAKEOUT_RATER_TEST_NUM", 3) == 3
