"""Tests for the sidecar JSON parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from takeout_rater.indexing.sidecar import SidecarData, parse_sidecar

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "takeout_sidecars"


def test_parse_full_sidecar() -> None:
    result = parse_sidecar(FIXTURES_DIR / "photo_full.supplemental-metadata.json")
    assert isinstance(result, SidecarData)
    assert result.title == "IMG_20230615_142301.jpg"
    assert result.description == ""
    assert result.taken_at == 1686836381
    assert result.created_at_sidecar == 1686836581
    assert result.image_views == 42
    assert result.geo_lat == pytest.approx(48.0)
    assert result.geo_lon == pytest.approx(11.0)
    assert result.geo_alt == pytest.approx(520.0)
    assert result.geo_exif_lat == pytest.approx(48.0)
    assert result.geo_exif_lon == pytest.approx(11.0)
    assert result.geo_exif_alt == pytest.approx(520.0)
    assert result.google_photos_url == "https://example.invalid/photo/EXAMPLE"
    assert result.origin_type == "mobileUpload"
    assert result.origin_device_type == "ANDROID_PHONE"
    assert result.favorited is None
    assert result.archived is None
    assert result.trashed is None
    assert result.app_source_package is None


def test_parse_no_geo_sidecar() -> None:
    result = parse_sidecar(FIXTURES_DIR / "photo_no_geo.supplemental-metadata.json")
    assert (result.geo_lat, result.geo_lon, result.geo_alt) == (None, None, None)
    assert (result.geo_exif_lat, result.geo_exif_lon, result.geo_exif_alt) == (None, None, None)
    assert result.origin_type == "mobileUpload"
    assert result.origin_device_type == "IOS_PHONE"


def test_parse_video_no_photo_taken_time() -> None:
    result = parse_sidecar(FIXTURES_DIR / "video_no_photo_taken_time.supplemental-metadata.json")
    assert result.taken_at is None
    assert result.created_at_sidecar == 1646136000
    assert result.origin_type == "webUpload"
    assert result.origin_device_type is None


@pytest.mark.parametrize(
    ("extra", "attr", "expected"),
    [
        ({"favorited": True}, "favorited", True),
        ({"archived": True}, "archived", True),
        (
            {"appSource": {"androidPackageName": "com.example.app"}},
            "app_source_package",
            "com.example.app",
        ),
        ({"googlePhotosOrigin": {"fromPartnerSharing": {}}}, "origin_type", "fromPartnerSharing"),
    ],
)
def test_parse_sidecar_optional_fields_and_errors(
    tmp_path: Path, extra: dict[str, object], attr: str, expected: object
) -> None:
    payload = {
        "title": "t",
        "description": "",
        "url": "u",
        "creationTime": {"timestamp": "100"},
        "imageViews": "0",
        **extra,
    }
    sidecar = tmp_path / "img.jpg.supplemental-metadata.json"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    assert getattr(parse_sidecar(sidecar), attr) == expected


@pytest.mark.parametrize("bad_content", [None, "not json!"])
def test_parse_sidecar_invalid_or_missing_raises(tmp_path: Path, bad_content: str | None) -> None:
    target = tmp_path / "bad.json"
    if bad_content is not None:
        target.write_text(bad_content, encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot parse sidecar"):
        parse_sidecar(target)
