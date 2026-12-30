"""Tests for the Takeout directory scanner."""

from __future__ import annotations

from pathlib import Path

import pytest

from takeout_rater.indexing.scanner import (
    SIDECAR_SUFFIX,
    AssetFile,
    find_sidecar,
    scan_photos_tree,
)

TREE_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "takeout_tree" / "Takeout"
_LONG = "original_8777a428-8351-4636-ae73-ed9e6d2e7d7f_20220614"


def test_scan_fixture_tree() -> None:
    assets = scan_photos_tree(TREE_FIXTURES)
    assert isinstance(assets, list) and len(assets) >= 2
    assert all(isinstance(a, AssetFile) for a in assets)
    assert all(a.size_bytes > 0 and a.abspath.exists() for a in assets)
    assert all(SIDECAR_SUFFIX not in a.relpath for a in assets)

    relpaths = [a.relpath for a in assets]
    assert relpaths == sorted(relpaths)

    jpg_asset = next((a for a in assets if a.relpath.endswith(".jpg")), None)
    assert jpg_asset is not None
    assert jpg_asset.mime == "image/jpeg"
    assert jpg_asset.sidecar_path is not None

    png_asset = next((a for a in assets if a.relpath.endswith(".png")), None)
    assert png_asset is not None
    assert png_asset.mime == "image/png"
    assert png_asset.sidecar_path is None


def test_scan_dir_filtering_nesting_sidecars_and_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_photos_tree(tmp_path / "nonexistent")

    assert scan_photos_tree(tmp_path) == []

    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\xff")
    primary_sidecar = tmp_path / "photo.jpg.supplemental-metadata.json"
    primary_sidecar.write_text("{}", encoding="utf-8")
    (tmp_path / "document.pdf").write_bytes(b"%PDF")
    (tmp_path / "video.mp4").write_bytes(b"\x00")

    sub = tmp_path / "Photos from 2023"
    sub.mkdir()
    (sub / "img.png").write_bytes(b"\x89PNG")
    fallback_sidecar = sub / "img.supplemental-metadata.json"
    fallback_sidecar.write_text("{}", encoding="utf-8")

    result = scan_photos_tree(tmp_path)
    by_rel = {a.relpath: a for a in result}
    assert list(by_rel) == ["Photos from 2023/img.png", "photo.jpg"]
    assert by_rel["photo.jpg"].sidecar_path == primary_sidecar
    assert by_rel["Photos from 2023/img.png"].sidecar_path == fallback_sidecar


@pytest.mark.parametrize(
    ("image", "sidecar"),
    [
        ("a(1).jpg", "a.jpg.supplemental-metadata(1).json"),
        ("a(1).jpg", "a(1).jpg.supplemental-metadata.json"),
        ("a b(2).jpg", "a b.supplemental-metadata(2).json"),
        ("a-bearbeitet.jpg", "a.jpg.supplemental-metadata.json"),
        ("a-edited.jpg", "a.jpg.supplemental-metadata.json"),
        ("a-edited.jpg", "a.HEIC.supplemental-metadata.json"),
        ("a-EFFECTS-bearbeitet.jpg", "a-EFFECTS.jpg.supplemental-metadata.json"),
        ("a-bearbeitet(1).jpg", "a.jpg.supplemental-metadata(1).json"),
        ("a(1)-bearbeitet.jpg", "a(1).jpg.supplemental-metadata.json"),
        (
            "Screenshot_20200716-111147_NYTimes.jpg",
            "Screenshot_20200716-111147_NYTimes.jpg.supplem.json",
        ),
        (
            "Screenshot_20200716-111147_NYTimes(1).jpg",
            "Screenshot_20200716-111147_NYTimes.jpg.supplem(1).json",
        ),
        (f"{_LONG}.jpg", f"{_LONG}.jpg.supplemental-metadata.json"),
    ],
)
def test_find_sidecar_name_variants(tmp_path: Path, image: str, sidecar: str) -> None:
    (tmp_path / sidecar).write_text("{}", encoding="utf-8")
    assert find_sidecar(tmp_path / image) == tmp_path / sidecar


@pytest.mark.parametrize(
    ("image", "sidecar"),
    [
        ("a(1).jpg", "a.jpg.supplemental-metadata.json"),
        ("a(1).jpg", "a.jpg.supplemental-metadata(2).json"),
        ("a.jpg", "a.jpg.supplemental-metadata(1).json"),
        ("a-bearbeitet(1).jpg", "a.jpg.supplemental-metadata.json"),
        ("a-EFFECTS.jpg", "a.jpg.supplemental-metadata.json"),
        (f"{_LONG}-x.jpg", f"{_LONG[:46]}.json"),
    ],
)
def test_find_sidecar_rejects_other_photos(tmp_path: Path, image: str, sidecar: str) -> None:
    (tmp_path / sidecar).write_text("{}", encoding="utf-8")
    assert find_sidecar(tmp_path / image) is None


def test_find_sidecar_prefers_own_sidecar(tmp_path: Path) -> None:
    for name in ("a.jpg", "a-edited.jpg"):
        (tmp_path / f"{name}.supplemental-metadata.json").write_text("{}", encoding="utf-8")
    assert find_sidecar(tmp_path / "a-edited.jpg") == (
        tmp_path / "a-edited.jpg.supplemental-metadata.json"
    )


def test_on_dir_scanned_callback(tmp_path: Path) -> None:
    album = tmp_path / "Photos from 2023"
    album.mkdir()
    (album / "img.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "empty_album").mkdir()

    # None callback must not raise.
    assert len(scan_photos_tree(tmp_path, on_dir_scanned=None)) == 1

    calls: list[tuple[int, int, str]] = []
    scan_photos_tree(tmp_path, on_dir_scanned=lambda d, t, n: calls.append((d, t, n)))
    assert len(calls) == 3  # root + album + empty_album
    assert [d for d, _, _ in calls] == [1, 2, 3]
    assert {t for _, t, _ in calls} == {3}
    names = {n for _, _, n in calls}
    assert {"Photos from 2023", "empty_album"} <= names
