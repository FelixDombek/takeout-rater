"""Tests for the FastAPI browse UI routes."""

from __future__ import annotations

import calendar
import html as html_mod
import io
import json
import re
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import ExifTags, Image, PngImagePlugin
from PIL.TiffImagePlugin import IFDRational

from takeout_rater.api.assets import _PAGE_SIZE, _extract_exif_from_image
from takeout_rater.clustering.builder import build_clusters
from takeout_rater.db.connection import library_state_dir, open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    link_asset_to_album,
    list_assets,
    replace_assets_face_attributes,
    upsert_album,
    upsert_asset,
    upsert_asset_scores,
    upsert_phash,
)
from takeout_rater.db.schema import migrate
from takeout_rater.indexing.run import run_index
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.ui.app import create_app


def _make_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _make_client(
    root: Path, conn: sqlite3.Connection, *, db_root: Path | None = None
) -> TestClient:
    return TestClient(create_app(root, conn, db_root=db_root or root), follow_redirects=True)


def _add_asset(conn: sqlite3.Connection, relpath: str = "Photos/img.jpg", **extra: Any) -> int:
    rec: dict[str, Any] = {
        "relpath": relpath,
        "filename": Path(relpath).name,
        "ext": Path(relpath).suffix.lower(),
        "size_bytes": 512,
        "mime": "image/jpeg",
        "title": Path(relpath).stem,
        "indexed_at": int(time.time()),
    }
    rec.update(extra)
    return upsert_asset(conn, rec)


def _make_jpeg_with_exif(path: Path, make: str = "TestCamera", model: str = "TestModel X1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (4, 4), color=(100, 150, 200))
    exif = img.getexif()
    exif[ExifTags.Base.Make] = make
    exif[ExifTags.Base.Model] = model
    img.save(path, "JPEG", exif=exif.tobytes())


def _write_sidecar(path: Path, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "img.jpg",
        "description": "",
        "url": "",
        "creationTime": {"timestamp": "1771361057"},
        "imageViews": "1",
    }
    payload.update(fields)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ── Shared read-only fixtures ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def empty_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return _make_client(tmp_path_factory.mktemp("ui_empty"), _make_db())


@pytest.fixture(scope="module")
def unconfigured_client() -> TestClient:
    return TestClient(create_app(photos_root=None, db_conn=None), follow_redirects=False)


@pytest.fixture(scope="module")
def assets_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    conn = _make_db()
    for i in range(3):
        _add_asset(conn, f"Photos/img{i}.jpg")
    return _make_client(tmp_path_factory.mktemp("ui_assets"), conn)


@pytest.fixture(scope="module")
def scored_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    conn = _make_db()
    ids = [_add_asset(conn, f"Photos/img{i}.jpg") for i in range(5)]
    upsert_asset_scores(
        conn, "simple", "default", [(aid, "sharpness", float(i * 20)) for i, aid in enumerate(ids)]
    )
    return _make_client(tmp_path_factory.mktemp("ui_scored"), conn)


@pytest.fixture(scope="module")
def clusters_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    conn = _make_db()
    id1, id2 = _add_asset(conn, "Photos/a.jpg"), _add_asset(conn, "Photos/b.jpg")
    upsert_phash(conn, id1, "0000000000000000")
    upsert_phash(conn, id2, "0000000000000001")
    build_clusters(conn, threshold=5)
    return _make_client(tmp_path_factory.mktemp("ui_clusters"), conn)


@pytest.fixture(scope="module")
def albums_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    conn = _make_db()
    id1 = _add_asset(conn, "Vacation 2023/img1.jpg")
    id2 = _add_asset(conn, "Vacation 2023/img2.jpg")
    id3 = _add_asset(conn, "Birthday Party/cake.jpg")
    a1 = upsert_album(conn, "Vacation 2023", "Vacation 2023")
    a2 = upsert_album(conn, "Birthday Party", "Birthday Party")
    link_asset_to_album(conn, a1, id1)
    link_asset_to_album(conn, a1, id2)
    link_asset_to_album(conn, a2, id3)
    return _make_client(tmp_path_factory.mktemp("ui_albums"), conn)


@pytest.fixture(scope="module")
def duplicates_client(tmp_path_factory: pytest.TempPathFactory) -> tuple[TestClient, int, int]:
    conn = _make_db()
    dup_id = _add_asset(conn, "Photos/album1/img.jpg", sha256="cafebabe")
    _add_asset(conn, "Photos/album2/img.jpg", sha256="cafebabe")
    uniq_id = _add_asset(conn, "Photos/unique.jpg", sha256="deadbeef")
    return _make_client(tmp_path_factory.mktemp("ui_dupes"), conn), dup_id, uniq_id


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return _make_client(tmp_path, _make_db())


# ── Root & Browse ─────────────────────────────────────────────────────────────


def test_root_redirects_to_assets(empty_client: TestClient) -> None:
    resp = empty_client.get("/")
    assert resp.status_code == 200 and "/assets" in str(resp.url)


def test_empty_browse_and_nav_links(empty_client: TestClient) -> None:
    resp = empty_client.get("/assets")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    for token in ("No photos", "/clusterings", "/albums"):
        assert token in resp.text
    assert "simple:sharpness" not in resp.text


def test_browse_populated_page_and_lightbox(assets_client: TestClient) -> None:
    resp = assets_client.get("/assets")
    assert resp.status_code == 200 and "3 unique photos" in resp.text
    for token in (
        "data-lb-id=",
        "data-lb-src=",
        "data-lb-title=",
        'id="lightbox"',
        'id="lb-img"',
        'id="lb-stack-bar"',
        'id="lb-details"',
        'id="mlt-panel"',
        'id="lb-hero-spacer"',
        'id="search-mode-image"',
        'id="img-search-drop"',
    ):
        assert token in resp.text
    assert assets_client.get("/assets?page=2").status_code == 200


def test_browse_partial_fragment(assets_client: TestClient) -> None:
    resp = assets_client.get("/assets?partial=1")
    assert resp.status_code == 200 and "text/html" in resp.headers["content-type"]
    assert "<html" not in resp.text and "<header" not in resp.text
    for token in (
        'class="card"',
        "data-lb-id=",
        "data-lb-src=",
        "data-lb-title=",
        "data-partial-meta",
        'data-total-pages="1"',
    ):
        assert token in resp.text


def test_browse_multipage_partial_and_deep_page(tmp_path: Path) -> None:
    conn = _make_db()
    for i in range(_PAGE_SIZE * 2 + 1):
        _add_asset(conn, f"Photos/img{i}.jpg")
    cl = _make_client(tmp_path, conn)

    p1 = cl.get("/assets?partial=1&page=1")
    assert p1.status_code == 200
    assert "data-partial-meta" in p1.text and 'data-total-pages="2"' in p1.text
    assert 'data-has-more="1"' in p1.text and p1.text.count('class="card"') == _PAGE_SIZE

    p3 = cl.get("/assets?partial=1&page=3")
    assert p3.status_code == 200
    assert 'data-has-more="0"' in p3.text and p3.text.count('class="card"') == 1

    deep = cl.get("/assets?page=3").text
    assert 'data-page-anchor="3"' in deep and 'data-page="3"' in deep
    assert 'data-page="1"' not in deep


def test_browse_partial_cursor_returns_same_page_as_offset(tmp_path: Path) -> None:
    conn = _make_db()
    for i in range(_PAGE_SIZE * 2 + 5):
        _add_asset(conn, f"Photos/img{i}.jpg")
    conn.execute("UPDATE assets SET taken_at = 1700000000 - (id / 3)")
    conn.commit()
    cl = _make_client(tmp_path, conn)

    def ids(html: str) -> list[str]:
        return re.findall(r'data-lb-id="(\d+)"', html)

    p1, p2 = cl.get("/assets?partial=1&page=1").text, cl.get("/assets?partial=1&page=2").text
    last_id = ids(p1)[-1]
    last_ts = re.findall(rf'data-lb-id="{last_id}"[^>]*?data-ts="(\d*)"', p1, re.S)[0]
    after = cl.get(
        f"/assets?partial=1&page=2&cursor_dir=after&cursor_key={last_ts}&cursor_id={last_id}"
    ).text
    assert ids(after) == ids(p2) and 'data-has-more="1"' in after

    first_id = ids(p2)[0]
    first_ts = re.findall(rf'data-lb-id="{first_id}"[^>]*?data-ts="(\d*)"', p2, re.S)[0]
    before = cl.get(
        f"/assets?partial=1&page=1&cursor_dir=before&cursor_key={first_ts}&cursor_id={first_id}"
    ).text
    assert ids(before) == ids(p1)

    bad = cl.get("/assets?partial=1&page=2&cursor_dir=after&cursor_key=nan&cursor_id=1").text
    assert ids(bad) == ids(p2)


def test_browse_unscored_sort_shows_helpful_message(assets_client: TestClient) -> None:
    resp = assets_client.get("/assets?sort_by=blur:default:sharpness")
    assert resp.status_code == 200
    assert "No photos indexed yet" not in resp.text
    assert "No scored photos for this metric" in resp.text


def test_browse_score_sort_and_range_filtering(scored_client: TestClient) -> None:
    assert "simple:default:sharpness" in scored_client.get("/assets").text

    sorted_resp = scored_client.get("/assets?sort_by=simple:default:sharpness")
    assert sorted_resp.status_code == 200
    assert "5 photos" in sorted_resp.text and "Save as" in sorted_resp.text

    min_resp = scored_client.get("/assets?sort_by=simple:default:sharpness&min_score=40")
    assert min_resp.status_code == 200
    assert "5 photos" not in min_resp.text and "filtered by range" in min_resp.text

    max_resp = scored_client.get("/assets?sort_by=simple:default:sharpness&max_score=20")
    assert max_resp.status_code == 200 and "5 photos" not in max_resp.text


def test_browse_blank_and_invalid_score_params(scored_client: TestClient) -> None:
    for q in ("min_score=", "max_score=", "min_score=&max_score=", "min_score=abc"):
        resp = scored_client.get(f"/assets?sort_by=simple:default:sharpness&{q}")
        assert resp.status_code == 200 and "5 photos" in resp.text


def test_browse_dedupe_default_and_off(
    duplicates_client: tuple[TestClient, int, int],
) -> None:
    cl, _dup_id, _uniq_id = duplicates_client
    default = cl.get("/assets")
    assert default.status_code == 200 and "2" in default.text and "unique" in default.text
    off = cl.get("/assets?dedupe=0")
    assert off.status_code == 200 and "3" in off.text


# ── Asset Detail & Partial ────────────────────────────────────────────────────


def test_asset_detail_and_partial(assets_client: TestClient, empty_client: TestClient) -> None:
    full = assets_client.get("/assets/1")
    assert full.status_code == 200
    for token in (
        "img0.jpg",
        "lb-standalone",
        "mlt-panel",
        "mlt-method",
        "More like this",
        'id="lb-stack-bar"',
        'id="lb-hero-spacer"',
    ):
        assert token in full.text
    for absent in (
        'data-tab="json"',
        'data-panel="json"',
        'data-tab="exif"',
        'data-panel="exif"',
        'data-tab="pnginfo"',
    ):
        assert absent not in full.text

    partial = assets_client.get("/assets/1?partial=1")
    assert partial.status_code == 200 and "img0.jpg" in partial.text
    assert "<html" not in partial.text and "lb-detail-inner" in partial.text

    assert empty_client.get("/assets/99999").status_code == 404
    assert empty_client.get("/assets/99999?partial=1").status_code == 404


def test_asset_detail_duplicate_and_unique_paths(
    duplicates_client: tuple[TestClient, int, int],
) -> None:
    cl, dup_id, uniq_id = duplicates_client
    dup_resp = cl.get(f"/assets/{dup_id}")
    assert dup_resp.status_code == 200
    assert "album1/img.jpg" in dup_resp.text and "album2/img.jpg" in dup_resp.text
    uniq_resp = cl.get(f"/assets/{uniq_id}")
    assert uniq_resp.status_code == 200 and "Also stored at" not in uniq_resp.text


def test_asset_detail_sidecar_canonical_only(tmp_path: Path) -> None:
    conn = _make_db()
    sidecar_rel = "Photos/album1/img.jpg.supplemental-metadata.json"
    _write_sidecar(
        tmp_path / sidecar_rel,
        description="album1 copy",
        url="https://photos.google.com/x",
        imageViews="7",
    )
    id1 = _add_asset(conn, "Photos/album1/img.jpg", sha256="aabbccdd", sidecar_relpath=sidecar_rel)
    _add_asset(conn, "Photos/album2/img.jpg", sha256="aabbccdd")

    resp = _make_client(tmp_path, conn).get(f"/assets/{id1}")
    assert resp.status_code == 200
    for token in ("album1 copy", "imageViews", "https://photos.google.com/x", "album2/img.jpg"):
        assert token in resp.text


def test_asset_detail_sidecar_with_nested_google_photos_dir(tmp_path: Path) -> None:
    conn = _make_db()
    google_photos = tmp_path / "Takeout" / "Google Photos"
    sidecar_rel = "Photos from 2026/img.jpg.supplemental-metadata.json"
    _write_sidecar(google_photos / sidecar_rel, url="https://photos.google.com/y", imageViews="3")
    aid = _add_asset(conn, "Photos from 2026/img.jpg", sidecar_relpath=sidecar_rel)

    cl = _make_client(google_photos, conn, db_root=tmp_path)
    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        resp = cl.get(url)
        assert resp.status_code == 200
        assert "imageViews" in resp.text and "https://photos.google.com/y" in resp.text


def test_asset_detail_exif_shown_and_hidden(tmp_path: Path) -> None:
    conn = _make_db()
    exif_path = tmp_path / "Photos/with_exif.jpg"
    _make_jpeg_with_exif(exif_path, make="CoolBrand", model="PhotoPro 9")
    exif_id = _add_asset(conn, "Photos/with_exif.jpg", size_bytes=exif_path.stat().st_size)

    plain_path = tmp_path / "Photos/no_exif.jpg"
    Image.new("RGB", (2, 2)).save(str(plain_path), "JPEG")
    plain_id = _add_asset(conn, "Photos/no_exif.jpg", size_bytes=plain_path.stat().st_size)

    cl = _make_client(tmp_path, conn)
    for url in (f"/assets/{exif_id}", f"/assets/{exif_id}?partial=1"):
        resp = cl.get(url)
        assert resp.status_code == 200
        assert "CoolBrand" in resp.text and "PhotoPro 9" in resp.text
        assert "No EXIF data available" not in resp.text

    no_exif = cl.get(f"/assets/{plain_id}")
    assert no_exif.status_code == 200
    assert 'data-tab="exif"' not in no_exif.text and 'data-panel="exif"' not in no_exif.text
    assert 'data-tab="pnginfo"' not in no_exif.text


def test_asset_detail_pnginfo_tab_hidden_when_absent_and_shown_when_present(tmp_path: Path) -> None:
    conn = _make_db()
    (tmp_path / "Photos").mkdir(parents=True, exist_ok=True)

    plain_path = tmp_path / "Photos/plain.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(str(plain_path), "PNG")
    plain_id = _add_asset(
        conn, "Photos/plain.png", mime="image/png", size_bytes=plain_path.stat().st_size
    )

    meta_path = tmp_path / "Photos/generated.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", "a sunset over mountains\nNegative prompt: blurry\nSteps: 20")
    pnginfo.add_text("prompt", '{"1": {"class_type": "KSampler"}}')
    Image.new("RGB", (4, 4), (40, 50, 60)).save(str(meta_path), "PNG", pnginfo=pnginfo)
    meta_id = _add_asset(
        conn, "Photos/generated.png", mime="image/png", size_bytes=meta_path.stat().st_size
    )

    cl = _make_client(tmp_path, conn)
    r_plain = cl.get(f"/assets/{plain_id}")
    assert r_plain.status_code == 200
    assert 'data-tab="pnginfo"' not in r_plain.text and 'data-panel="pnginfo"' not in r_plain.text

    for url in (f"/assets/{meta_id}", f"/assets/{meta_id}?partial=1"):
        r_meta = cl.get(url)
        assert r_meta.status_code == 200
        for token in (
            'data-tab="pnginfo"',
            'data-panel="pnginfo"',
            "a sunset over mountains",
            "KSampler",
        ):
            assert token in r_meta.text


def test_full_pipeline_sidecar_and_exif_shown_in_detail_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )

    photos_root, db_root = tmp_path / "photos", tmp_path / "state"
    album = photos_root / "Photos from 2026"
    _make_jpeg_with_exif(album / "photo.jpg", make="PipelineCamera", model="FullStack 5000")
    _write_sidecar(
        album / "photo.jpg.supplemental-metadata.json",
        title="photo.jpg",
        description="pipeline test",
        photoTakenTime={"timestamp": "1771354888"},
        imageViews="42",
    )

    conn = open_library_db(db_root)
    run_index(photos_root, conn, db_root=db_root)
    rows = list_assets(conn, limit=10)
    assert len(rows) == 1

    resp = _make_client(photos_root, conn, db_root=db_root).get(f"/assets/{rows[0].id}")
    assert resp.status_code == 200
    for token in ("pipeline test", "imageViews", "PipelineCamera", "FullStack 5000"):
        assert token in resp.text


def test_detail_and_partial_show_phash_in_metadata_and_faces_tab(tmp_path: Path) -> None:
    """Detail & partial render pHash in metadata plus Scores, Faces, Text, and Tags tabs."""
    conn = _make_db()
    aid = _add_asset(conn, "Album/family.jpg")
    conn.execute("UPDATE assets SET width = 1024, height = 768 WHERE id = ?", (aid,))
    conn.commit()
    upsert_phash(conn, aid, "0123456789abcdef" * 4)
    replace_assets_face_attributes(
        conn,
        {
            aid: [
                {
                    "face_index": 0,
                    "bbox_x1": 51.2,
                    "bbox_y1": 38.4,
                    "bbox_x2": 153.6,
                    "bbox_y2": 153.6,
                    "det_score": 0.96,
                    "age": 27.4,
                    "gender": 0,
                    "eyes_open": 0.95,
                    "smile": 0.88,
                    "facing_camera": 0.91,
                    "sharpness": 0.84,
                    "visible": 1.0,
                    "quality": 0.90,
                }
            ]
        },
    )

    cl = _make_client(tmp_path, conn)
    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        body = cl.get(url).text
        assert 'data-tab="phash"' not in body
        assert "0123456789abcdef\n" * 3 + "0123456789abcdef" in body

        tabs = set(re.findall(r'role="tab"[^>]*data-tab="([^"]+)"', body))
        assert {"scores", "faces", "ocr", "clip"} <= tabs
        for token in (
            ">Tags</button>",
            'data-model="clip"',
            'data-model="siglip2"',
            "Female · ~27 y",
            "Quality 0.90",
            "Smile 0.88",
        ):
            assert token in body

        m = re.search(r'data-panel="faces"\s+data-faces="([^"]+)"', body)
        assert m is not None
        faces = json.loads(html_mod.unescape(m.group(1)))
        assert len(faces) == 1 and faces[0]["index"] == 1
        assert faces[0]["bbox"] == [0.1, 0.1, 0.3, 0.4]


def test_extract_exif_decodes_utf16_xp_tags_user_comment_and_padding() -> None:
    """UTF-16 XPKeywords, UNICODE UserComment (UTF-16-BE/LE), and 0xea1c Padding decode cleanly."""
    xp_keywords = "aesthetic_score_6.7;sampler_DPM++ 3M SDE;cfg_scale_6;seed_1956609643"
    user_comment = (
        "A detailed portrait.\nNegative prompt: blurry, lowres\nSteps: 30, CFG scale: 6\n"
    )
    padding = b"\x1c\xea\x00\x00\x00\x01" + b"\x00" * 250

    exif = Image.Exif()
    exif[0xEA1C] = padding
    exif[0x9C9E] = (xp_keywords + "\x00").encode("utf-16-le")
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[0xEA1C] = padding
    exif_ifd[0x9286] = b"UNICODE\x00" + user_comment.encode("utf-16-be")
    exif_ifd[0x829A] = IFDRational(1, 250)

    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    with Image.open(buf) as reopened:
        raw_json = _extract_exif_from_image(reopened)

    assert raw_json is not None
    parsed = json.loads(raw_json)
    assert isinstance(parsed["ExifOffset"], int)
    assert parsed["Padding"] == f"<{len(padding)} bytes padding>"
    assert parsed["XPKeywords"] == xp_keywords and "\x00" not in parsed["XPKeywords"]

    sub = parsed["ExifIFD"]
    assert sub["Padding"] == f"<{len(padding)} bytes padding>"
    assert sub["UserComment"] == user_comment and "\x00" not in sub["UserComment"]
    assert sub["ExposureTime"] == pytest.approx(1 / 250)


# ── Thumbnails ────────────────────────────────────────────────────────────────


def test_thumbnails_serving_404_and_cache_headers(tmp_path: Path, empty_client: TestClient) -> None:
    assert empty_client.get("/thumbs/1").status_code == 404

    conn = _make_db()
    asset_id = _add_asset(conn, "Photos/img.jpg")
    cl = _make_client(tmp_path, conn)
    thumb = thumb_path_for_id(library_state_dir(tmp_path) / "thumbs", asset_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(100, 150, 200)).save(thumb, "JPEG")

    match = re.search(rf'src="/thumbs/{asset_id}\?v=([0-9a-f]+)"', cl.get("/assets").text)
    assert match, "browse card should link a versioned thumbnail"
    version = match.group(1)
    assert f"/thumbs/{asset_id}?v={version}" in cl.get("/assets?partial=1").text

    cached = cl.get(f"/thumbs/{asset_id}?v={version}")
    assert cached.status_code == 200 and cached.headers["content-type"] == "image/jpeg"
    assert "immutable" in cached.headers["cache-control"]

    unversioned = cl.get(f"/thumbs/{asset_id}")
    assert unversioned.status_code == 200 and unversioned.headers["content-type"] == "image/jpeg"
    assert unversioned.headers["cache-control"] == "no-cache"
    assert cl.get(f"/thumbs/{asset_id}?v=stale").headers["cache-control"] == "no-cache"


# ── Clusterings & Clusters ────────────────────────────────────────────────────


def test_clusterings_empty_and_not_found(empty_client: TestClient) -> None:
    resp = empty_client.get("/clusterings")
    assert resp.status_code == 200 and "text/html" in resp.headers["content-type"]
    assert "No clustering" in resp.text
    assert empty_client.get("/clusterings/99999").status_code == 404
    assert empty_client.get("/clusters/99999").status_code == 404


def test_clusterings_and_cluster_detail_views(clusters_client: TestClient) -> None:
    assert "1 cluster" in clusters_client.get("/clusterings").text
    assert clusters_client.get("/clusterings?page=2").status_code == 200

    run_resp = clusters_client.get("/clusterings/1")
    assert run_resp.status_code == 200 and "/clusters" in run_resp.text
    assert "a.jpg" in run_resp.text or "b.jpg" in run_resp.text

    cl_resp = clusters_client.get("/clusters/1")
    assert cl_resp.status_code == 200 and "REP" in cl_resp.text and "/clusterings/1" in cl_resp.text
    assert "a.jpg" in cl_resp.text or "b.jpg" in cl_resp.text


def test_delete_clustering_run(tmp_path: Path) -> None:
    conn = _make_db()
    id1, id2 = _add_asset(conn, "Photos/a.jpg"), _add_asset(conn, "Photos/b.jpg")
    upsert_phash(conn, id1, "0000000000000000")
    upsert_phash(conn, id2, "0000000000000001")
    build_clusters(conn, threshold=5)
    cl = _make_client(tmp_path, conn)

    assert cl.delete("/api/clusterings/99999").status_code == 404
    del_resp = cl.delete("/api/clusterings/1")
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] == 1
    assert "No clustering" in cl.get("/clusterings").text


# ── View Presets API ──────────────────────────────────────────────────────────


def test_presets_api_crud_and_browse_dropdown(client: TestClient) -> None:
    assert client.get("/api/presets").json() == []
    assert client.post("/api/presets", json={"name": "   "}).status_code == 422

    r1 = client.post(
        "/api/presets",
        json={
            "name": "High Aesthetic",
            "sort_by": "aesthetic:default:aesthetic_quality",
            "min_score": 7.0,
        },
    )
    assert r1.status_code == 201
    created = r1.json()
    assert created["name"] == "High Aesthetic"
    assert created["sort_by"] == "aesthetic:default:aesthetic_quality"
    assert created["min_score"] == pytest.approx(7.0) and "id" in created

    r2 = client.post(
        "/api/presets", json={"name": "High Aesthetic", "sort_by": "blur:default:sharpness"}
    )
    assert r2.json()["id"] == created["id"] and r2.json()["sort_by"] == "blur:default:sharpness"

    client.post("/api/presets", json={"name": "Second Preset"})
    assert {"High Aesthetic", "Second Preset"} <= {
        p["name"] for p in client.get("/api/presets").json()
    }
    assert "High Aesthetic" in client.get("/assets").text

    assert client.delete(f"/api/presets/{created['id']}").status_code == 204
    assert all(p["id"] != created["id"] for p in client.get("/api/presets").json())
    assert client.delete("/api/presets/99999").status_code == 404


# ── Unconfigured (Setup) State ────────────────────────────────────────────────


def test_unconfigured_returns_503_and_redirects_html_browsers(
    unconfigured_client: TestClient,
) -> None:
    for path in ("/clusterings", "/clusters/1", "/clusterings/1"):
        assert unconfigured_client.get(path).status_code == 503
    for path in ("/clusterings", "/assets"):
        resp = unconfigured_client.get(
            path, headers={"Accept": "text/html,application/xhtml+xml,*/*"}
        )
        assert resp.status_code in (302, 307) and resp.headers["location"] == "/setup"


# ── Timeline & Seek ───────────────────────────────────────────────────────────


def test_timeline_empty_year_range_and_seek(empty_client: TestClient, tmp_path: Path) -> None:
    assert empty_client.get("/api/timeline").json()["has_data"] is False

    conn = _make_db()
    for i in range(60):
        year = 2022 if i < 30 else 2018
        ts = int(calendar.timegm((year, 6, i % 28 + 1, 0, 0, 0, 0, 0, 0)))
        _add_asset(conn, f"a/img{i}.jpg", size_bytes=1, taken_at=ts)

    cl = _make_client(tmp_path, conn)
    tl = cl.get("/api/timeline").json()
    assert tl["has_data"] is True and tl["min_year"] == 2018 and tl["max_year"] == 2022

    ts_after = int(calendar.timegm((2023, 1, 1, 0, 0, 0, 0, 0, 0)))
    ts_recent = int(calendar.timegm((2022, 7, 1, 0, 0, 0, 0, 0, 0)))
    ts_older = int(calendar.timegm((2018, 1, 1, 0, 0, 0, 0, 0, 0)))
    assert cl.get(f"/api/timeline/seek?timestamp={ts_after}").json()["page"] == 1
    assert (
        cl.get(f"/api/timeline/seek?timestamp={ts_older}").json()["page"]
        >= cl.get(f"/api/timeline/seek?timestamp={ts_recent}").json()["page"]
    )


# ── Albums ────────────────────────────────────────────────────────────────────


def test_albums_empty_and_populated_views(
    empty_client: TestClient, albums_client: TestClient
) -> None:
    empty = empty_client.get("/albums")
    assert empty.status_code == 200 and "text/html" in empty.headers["content-type"]
    assert "No albums" in empty.text and empty_client.get("/albums/99999").status_code == 404

    listing = albums_client.get("/albums")
    assert listing.status_code == 200
    for token in ("Vacation 2023", "Birthday Party", "2 photos", "1 photo"):
        assert token in listing.text

    detail = albums_client.get("/albums/1")
    assert detail.status_code == 200 and "Vacation 2023" in detail.text
    assert "img1.jpg" in detail.text or "img2.jpg" in detail.text
    for token in (
        'id="lightbox"',
        'id="lb-img"',
        'id="lb-details"',
        "data-lb-id=",
        "data-lb-src=",
        "/albums",
    ):
        assert token in detail.text
    assert albums_client.get("/albums/1?page=2").status_code == 200


def test_album_detail_infinite_scroll_partial(
    albums_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("takeout_rater.api.albums._PAGE_SIZE", 1)
    full = albums_client.get("/albums/1")
    assert full.status_code == 200
    assert 'id="infinite-sentinel"' in full.text and full.text.count("data-lb-id=") == 1

    p2 = albums_client.get("/albums/1?page=2&partial=1")
    assert p2.status_code == 200 and "<html" not in p2.text
    assert 'data-has-more="0"' in p2.text and p2.text.count("data-lb-id=") == 1

    p3 = albums_client.get("/albums/1?page=3&partial=1")
    assert p3.status_code == 200
    assert 'data-has-more="0"' in p3.text and p3.text.count("data-lb-id=") == 0


# ── Similar Assets API & Browse ?similar_to= ─────────────────────────────────


def test_similar_assets_errors_and_not_found(
    empty_client: TestClient, assets_client: TestClient
) -> None:
    assert empty_client.get("/api/assets/99999/similar").status_code == 404

    no_emb = assets_client.get("/api/assets/1/similar").json()
    assert no_emb["asset_id"] == 1 and no_emb["results"] == [] and no_emb["error"] == "no_embedding"

    no_phash = assets_client.get("/api/assets/1/similar?method=phash").json()
    assert no_phash["asset_id"] == 1 and no_phash["results"] == []
    assert no_phash["error"] == "no_phash" and no_phash["method"] == "phash"


def test_similar_assets_clip_metrics_threshold_and_browse_banner(tmp_path: Path) -> None:
    dim = 768
    conn = _make_db()
    id_ref = _add_asset(conn, "Photos/ref.jpg")
    id_near = _add_asset(conn, "Photos/near.jpg")
    id_far = _add_asset(conn, "Photos/far.jpg")

    vec_ref, vec_near, vec_far = (np.zeros(dim, dtype=np.float32) for _ in range(3))
    vec_ref[0] = 1.0
    vec_near[0], vec_near[1] = 0.98, 0.199
    vec_near /= np.linalg.norm(vec_near)
    vec_far[1] = 1.0

    bulk_upsert_clip_embeddings(
        conn,
        [
            (aid, struct.pack(f"{dim}f", *vec))
            for aid, vec in ((id_ref, vec_ref), (id_near, vec_near), (id_far, vec_far))
        ],
    )
    cl = _make_client(tmp_path, conn)

    cos = cl.get(f"/api/assets/{id_ref}/similar?method=clip&metric=cosine&threshold=0.80").json()
    assert cos["asset_id"] == id_ref and cos["method"] == "clip" and cos["metric"] == "cosine"
    assert len(cos["results"]) == 1 and cos["results"][0]["asset_id"] == id_near
    assert cos["results"][0]["score"] >= 0.80 and cos["results"][0]["filename"] == "near.jpg"
    assert "taken_at" in cos["results"][0]

    euc = cl.get(f"/api/assets/{id_ref}/similar?method=clip&metric=euclidean&threshold=0.45").json()
    assert euc["metric"] == "euclidean" and len(euc["results"]) == 1
    assert euc["results"][0]["score"] < 0.45

    assert cl.get(f"/api/assets/{id_ref}/similar?threshold=0.995").json()["results"] == []

    browse = cl.get(f"/assets?similar_to={id_ref}&similar_method=clip&similar_threshold=0.90")
    assert browse.status_code == 200
    assert "similar-to-banner" in browse.text and "Similar to ref" in browse.text
    assert f'data-lb-id="{id_near}"' in browse.text
    assert (
        f'data-lb-id="{id_far}"' not in browse.text and f'data-lb-id="{id_ref}"' not in browse.text
    )


def test_similar_assets_phash_returns_results(tmp_path: Path) -> None:
    conn = _make_db()
    id1, id2 = _add_asset(conn, "Photos/a.jpg"), _add_asset(conn, "Photos/b.jpg")
    upsert_phash(conn, id1, "0" * 64)
    upsert_phash(conn, id2, "0" * 63 + "1")

    data = (
        _make_client(tmp_path, conn)
        .get(f"/api/assets/{id1}/similar?method=phash&threshold=10")
        .json()
    )
    assert data["method"] == "phash" and data["metric"] is None
    assert len(data["results"]) == 1 and data["results"][0]["asset_id"] == id2
    assert data["results"][0]["score"] == 1
