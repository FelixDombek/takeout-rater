"""Tests for the thumbnail generator."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from takeout_rater.indexing.thumbnailer import THUMB_MAX_PX, generate_thumbnail, thumb_path_for_id

FIXTURE_ALBUM = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "takeout_tree"
    / "Takeout"
    / "Photos from 2023"
)


def test_thumb_path_for_id_sharding(tmp_path: Path) -> None:
    assert thumb_path_for_id(tmp_path, 0) == tmp_path / "0000" / "0.jpg"
    assert thumb_path_for_id(tmp_path, 999) == tmp_path / "0000" / "999.jpg"
    assert thumb_path_for_id(tmp_path, 1000) == tmp_path / "0001" / "1000.jpg"
    assert thumb_path_for_id(tmp_path, 42).suffix == ".jpg"


def test_generate_thumbnail_formats_and_aspect_ratio(tmp_path: Path) -> None:
    jpeg_out = tmp_path / "nested" / "deep" / "from_jpg.jpg"
    generate_thumbnail(FIXTURE_ALBUM / "IMG_20230615_142301.jpg", jpeg_out)
    assert jpeg_out.exists() and jpeg_out.read_bytes()[:3] == b"\xff\xd8\xff"

    png_out = tmp_path / "from_png.jpg"
    generate_thumbnail(FIXTURE_ALBUM / "screenshot.png", png_out)
    assert png_out.exists() and png_out.read_bytes()[:3] == b"\xff\xd8\xff"

    large_src = tmp_path / "large.jpg"
    Image.new("RGB", (1024, 768), color=(128, 64, 32)).save(large_src, "JPEG")
    large_out = tmp_path / "large_thumb.jpg"
    generate_thumbnail(large_src, large_out)
    with Image.open(large_out) as img:
        w, h = img.size
    assert w <= THUMB_MAX_PX and h <= THUMB_MAX_PX
    assert w / h == pytest.approx(1024 / 768, rel=0.02)

    small_src = tmp_path / "small.jpg"
    Image.new("RGB", (100, 80), color=(200, 200, 200)).save(small_src, "JPEG")
    small_out = tmp_path / "small_thumb.jpg"
    generate_thumbnail(small_src, small_out)
    with Image.open(small_out) as img:
        assert img.size[0] <= 100 and img.size[1] <= 80


@pytest.mark.parametrize(
    ("orientation", "w", "h", "expect_landscape"),
    [
        (1, 100, 200, False),
        (2, 100, 200, False),
        (3, 100, 200, False),
        (4, 100, 200, False),
        (5, 200, 100, False),
        (6, 100, 200, True),
        (7, 100, 200, True),
        (8, 200, 100, False),
    ],
)
def test_generate_thumbnail_exif_orientation(
    tmp_path: Path, orientation: int, w: int, h: int, expect_landscape: bool
) -> None:
    src = tmp_path / f"orient_{orientation}.jpg"
    img = Image.new("RGB", (w, h), color=(200, 100, 50))
    exif = img.getexif()
    exif[0x0112] = orientation
    img.save(src, "JPEG", exif=exif.tobytes())

    out = tmp_path / f"thumb_{orientation}.jpg"
    generate_thumbnail(src, out)
    with Image.open(out) as thumb:
        tw, th = thumb.size
    assert tw <= THUMB_MAX_PX and th <= THUMB_MAX_PX
    assert (tw > th) is expect_landscape


def test_generate_thumbnail_invalid_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        generate_thumbnail(tmp_path / "nonexistent.jpg", tmp_path / "out.jpg")

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not a valid image")
    with pytest.raises(OSError):
        generate_thumbnail(corrupt, tmp_path / "corrupt_out.jpg")
