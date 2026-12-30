"""Tests for pHash computation (compute_dhash, hamming_distance, and compute_phash_all)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from PIL import Image

from takeout_rater.clustering.phash import compute_dhash, compute_phash_all, hamming_distance
from takeout_rater.db.queries import (
    get_phash,
    list_asset_ids_without_phash,
    upsert_asset,
    upsert_phash,
)
from takeout_rater.db.schema import migrate
from takeout_rater.indexing.thumbnailer import thumb_path_for_id

# ── Helpers ───────────────────────────────────────────────────────────────────


def _open_in_memory() -> sqlite3.Connection:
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
            "indexed_at": int(time.time()),
        },
    )


def _make_thumbnail(
    thumbs_dir: Path, asset_id: int, color: tuple[int, int, int] = (100, 150, 200)
) -> Path:
    thumb = thumb_path_for_id(thumbs_dir, asset_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(thumb, "JPEG")
    return thumb


# ── compute_dhash & hamming_distance ──────────────────────────────────────────


def test_compute_dhash_format_consistency_and_missing(tmp_path: Path) -> None:
    solid = Image.new("RGB", (64, 64), color=(200, 100, 50))
    solid.save(tmp_path / "a.jpg", "JPEG")
    solid.save(tmp_path / "b.jpg", "JPEG")

    gradient = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            gradient.putpixel((x, y), (255 - x * 4, 255 - y * 4, 128))
    gradient.save(tmp_path / "grad.jpg", "JPEG")

    h_a = compute_dhash(tmp_path / "a.jpg")
    h_b = compute_dhash(tmp_path / "b.jpg")
    h_grad = compute_dhash(tmp_path / "grad.jpg")

    assert isinstance(h_a, str) and len(h_a) == 64
    int(h_a, 16)  # valid hexadecimal
    assert h_a == h_b
    assert h_a != h_grad

    with pytest.raises(OSError):
        compute_dhash(tmp_path / "nonexistent.jpg")


def test_hamming_distance() -> None:
    assert hamming_distance("deadbeef00000000", "deadbeef00000000") == 0
    assert hamming_distance("0000000000000000", "0000000000000001") == 1
    assert hamming_distance("0000000000000000", "ffffffffffffffff") == 64
    a, b = "abcdef1234567890", "fedcba0987654321"
    assert hamming_distance(a, b) == hamming_distance(b, a)


# ── compute_phash_all ─────────────────────────────────────────────────────────


def test_compute_phash_all_stores_skips_missing_and_already_hashed(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    ids = [_add_asset(conn, f"p/{i}.jpg") for i in range(4)]
    for aid in ids[:3]:
        _make_thumbnail(thumbs_dir, aid)
    # ids[3] intentionally has no thumbnail

    assert compute_phash_all(conn, thumbs_dir) == 3

    stored = get_phash(conn, ids[0])
    assert stored is not None
    assert len(stored["phash_hex"]) == 64
    assert stored["algo"] == "dhash16"
    assert get_phash(conn, ids[3]) is None

    # Second pass skips already-hashed assets (and still skips missing thumbnail)
    assert compute_phash_all(conn, thumbs_dir) == 0


def test_compute_phash_all_callbacks_and_cancellation(tmp_path: Path) -> None:
    conn = _open_in_memory()
    thumbs_dir = tmp_path / "thumbs"
    aids = [_add_asset(conn, f"p/{i}.jpg") for i in range(4)]
    for i, aid in enumerate(aids):
        _make_thumbnail(thumbs_dir, aid, color=(i * 50, 100, 200))

    progress: list[tuple[int, int]] = []
    items: list[tuple[int, int, int]] = []
    count = compute_phash_all(
        conn,
        thumbs_dir,
        on_progress=lambda d, t: progress.append((d, t)),
        on_item=lambda aid, d, t: items.append((aid, d, t)),
    )
    assert count == 4
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert {aid for aid, _d, _t in items} == set(aids)
    assert [(d, t) for _aid, d, t in items] == [(1, 4), (2, 4), (3, 4), (4, 4)]

    # Cancel after processing the first item in a fresh DB
    conn2 = _open_in_memory()
    thumbs2 = tmp_path / "thumbs2"
    for i in range(5):
        _make_thumbnail(thumbs2, _add_asset(conn2, f"q/{i}.jpg"))

    processed: list[int] = []
    checks = 0

    def _cancel_after_one() -> bool:
        nonlocal checks
        checks += 1
        return checks > 1

    written = compute_phash_all(
        conn2,
        thumbs2,
        on_item=lambda aid, _d, _t: processed.append(aid),
        cancel_check=_cancel_after_one,
    )
    assert written == 1
    assert len(processed) == 1


def test_list_asset_ids_without_phash_algo_filter() -> None:
    conn = _open_in_memory()
    old_id = _add_asset(conn, "p/old.jpg")
    cur_id = _add_asset(conn, "p/cur.jpg")
    upsert_phash(conn, old_id, "0000000000000000", algo="dhash")
    upsert_phash(conn, cur_id, "0" * 64, algo="dhash16")

    assert list_asset_ids_without_phash(conn) == []
    assert list_asset_ids_without_phash(conn, algo="dhash16") == [old_id]
