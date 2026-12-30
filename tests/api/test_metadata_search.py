"""Tests for DB-stored sidecar/EXIF/PNGInfo metadata, SD/SwarmUI parsing, and Metadata search."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    get_asset_metadata,
    get_metadata_stats,
    search_metadata_text,
)
from takeout_rater.indexing.metadata import (
    enrich_pnginfo_entries,
    extract_sd_params_from_exif,
    parse_sd_parameters,
)
from takeout_rater.indexing.prune import delete_assets
from takeout_rater.indexing.run import run_index
from takeout_rater.ui.app import create_app


@pytest.fixture(autouse=True)
def _disable_embedding_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda *a, **kw: (_ for _ in ()).throw(ImportError("disabled in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _shown_ids(html: str) -> list[int]:
    return [int(x) for x in re.findall(r'data-lb-id="(\d+)"', html)]


def _make_exif_jpeg(path: Path, *, make: str, model: str, software: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 24), (100, 120, 140))
    exif = Image.Exif()
    exif[0x010F] = make
    exif[0x0110] = model
    if software:
        exif[0x0131] = software
    img.save(path, "JPEG", exif=exif.tobytes())


def _make_png_with_info(path: Path, chunks: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in chunks.items():
        pnginfo.add_text(k, v)
    Image.new("RGB", (32, 24), (50, 80, 110)).save(path, "PNG", pnginfo=pnginfo)


def test_index_stores_metadata_fts_cascade_and_detail_works_without_originals(
    tmp_path: Path,
) -> None:
    photos = tmp_path / "photos"
    album = photos / "Vacation"
    _make_exif_jpeg(album / "kyoto.jpg", make="Google", model="Pixel 9 Pro", software="HDR+ 1.0")
    (album / "kyoto.jpg.supplemental-metadata.json").write_text(
        json.dumps(
            {
                "title": "kyoto.jpg",
                "description": "Evening walk near Fushimi Inari in Kyoto",
                "people": [{"name": "Alice"}],
            }
        ),
        encoding="utf-8",
    )
    _make_png_with_info(
        album / "render.png",
        {
            "parameters": "neon cyberpunk street in rain\nNegative prompt: blurry\nSteps: 28",
            "prompt": json.dumps({"1": {"class_type": "KSampler", "inputs": {"ckpt": "flux.sft"}}}),
            "workflow": json.dumps({"nodes": [{"id": 1, "note": "workflow_layout_sentinel"}]}),
        },
    )

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    ids = {str(r[1]): int(r[0]) for r in conn.execute("SELECT id, filename FROM assets")}
    kyoto_id = ids["kyoto.jpg"]
    render_id = ids["render.png"]

    kyoto_meta = get_asset_metadata(conn, kyoto_id)
    assert kyoto_meta is not None
    assert kyoto_meta["sidecar_json"] and "Fushimi Inari" in kyoto_meta["sidecar_json"]
    assert kyoto_meta["exif_json"] and "Pixel 9 Pro" in kyoto_meta["exif_json"]
    assert kyoto_meta["pnginfo_json"] is None

    render_meta = get_asset_metadata(conn, render_id)
    assert render_meta is not None
    assert render_meta["pnginfo_json"] and "workflow_layout_sentinel" in render_meta["pnginfo_json"]
    assert "workflow_layout_sentinel" not in render_meta["search_text"]
    assert "cyberpunk" in render_meta["search_text"]
    assert "KSampler" in render_meta["search_text"]

    # Originals removed: detail pages still render stored metadata.
    (album / "kyoto.jpg").unlink()
    (album / "kyoto.jpg.supplemental-metadata.json").unlink()
    (album / "render.png").unlink()

    client = TestClient(create_app(photos, conn, db_root=db_root))

    for url in (f"/assets/{kyoto_id}", f"/assets/{kyoto_id}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert "Fushimi Inari" in r.text
        assert "Pixel 9 Pro" in r.text

    for url in (f"/assets/{render_id}", f"/assets/{render_id}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert "neon cyberpunk street in rain" in r.text
        assert "workflow_layout_sentinel" in r.text

    # Unified metadata search finds EXIF, sidecar, PNGInfo, and ComfyUI prompts (not workflow).
    for q, expected in (
        ("pixel 9", [kyoto_id]),
        ("kyoto", [kyoto_id]),
        ("cyberpunk", [render_id]),
        ("ksampler", [render_id]),
        ("workflow_layout_sentinel", []),
    ):
        r = client.get(
            "/assets", params={"q": q, "search_mode": "text", "search_fields": "metadata"}
        )
        assert r.status_code == 200
        assert _shown_ids(r.text) == expected

    # Deleting an asset cascades to asset_metadata_fts.
    delete_assets(
        conn, [kyoto_id], db_root / "takeout-rater" / "thumbs", photos_root=photos, physical=False
    )
    assert search_metadata_text(conn, "Pixel 9")[1] == 0
    conn.close()


def test_rescan_and_reindex_refresh_stored_metadata(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "Trips"
    _make_exif_jpeg(album / "lake.jpg", make="Canon", model="EOS R5")

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    aid = int(conn.execute("SELECT id FROM assets WHERE filename = 'lake.jpg'").fetchone()[0])
    assert search_metadata_text(conn, "como")[1] == 0

    # Adding a sidecar and re-indexing refreshes stored sidecar + FTS.
    (album / "lake.jpg.supplemental-metadata.json").write_text(
        json.dumps({"title": "lake.jpg", "description": "Morning boat on Lake Como"}),
        encoding="utf-8",
    )
    run_index(photos, conn, db_root=db_root)
    assert search_metadata_text(conn, "como")[1] == 1
    assert "EOS R5" in (get_asset_metadata(conn, aid)["exif_json"] or "")

    # Replacing the image updates EXIF metadata on re-index.
    _make_exif_jpeg(album / "lake.jpg", make="Nikon", model="Z8")
    run_index(photos, conn, db_root=db_root)
    assert search_metadata_text(conn, "nikon")[1] == 1

    # Rescan backfills missing asset_metadata rows for older indexer_version assets.
    conn.execute("DELETE FROM asset_metadata")
    conn.execute("UPDATE assets SET indexer_version = 4")
    conn.execute(
        "INSERT OR REPLACE INTO clip_embeddings (asset_id, embedding, computed_at)"
        " VALUES (?, ?, 1)",
        (aid, b"\x00" * 16),
    )
    conn.commit()
    assert get_metadata_stats(conn)["indexed"] == 0

    client = TestClient(create_app(photos, conn, db_root=db_root))
    assert client.post("/api/jobs/rescan/start", json={"mode": "missing_only"}).status_code == 200
    st: dict = {}
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        st = client.get("/api/jobs/status?job_type=rescan").json()
        if not st["running"]:
            break
        time.sleep(0.02)
    assert st.get("running") is False and st.get("error") is None
    assert get_metadata_stats(conn)["indexed"] == 1
    assert search_metadata_text(conn, "Nikon")[1] == 1
    conn.close()


def test_parse_sd_and_swarmui_parameters() -> None:
    # SD.Next / A1111 format
    sdnext = (
        "aetherpunk style woman adventurer, wide shot\n"
        "Negative prompt: \n"
        r"Steps: 20, Size: 1024x1024, Seed: 1882887168, CFG scale: 6, "
        r"Styles: Reference\aetherpunk style, App: SD.Next, Model: cyberrealisticXL_v31"
    )
    rows = parse_sd_parameters(sdnext)
    assert rows is not None
    as_map = {r["key"]: r["value"] for r in rows}
    assert as_map["Prompt"] == "aetherpunk style woman adventurer, wide shot"
    assert "Negative prompt" not in as_map
    assert as_map["Steps"] == "20"
    assert as_map["Styles"] == r"Reference\aetherpunk style"
    assert as_map["Model"] == "cyberrealisticXL_v31"

    # Multi-line prompt + negative prompt + quoted/unquoted commas
    complex_params = (
        "line one\nline two\n"
        "Negative prompt: blurry, lowres\nugly hands\n"
        'Steps: 30, Styles: photo, cinematic, Lora hashes: "foo: abc, bar: def", Model: sdxl_base'
    )
    m2 = {r["key"]: r["value"] for r in parse_sd_parameters(complex_params) or []}
    assert m2["Prompt"] == "line one\nline two"
    assert m2["Negative prompt"] == "blurry, lowres\nugly hands"
    assert m2["Styles"] == "photo, cinematic"
    assert m2["Lora hashes"] == "foo: abc, bar: def"

    assert parse_sd_parameters("Just a normal PNG comment.\nAuthor: Jane, Location: Paris") is None

    # Enrich attaches parsed_params only when matched
    enriched = enrich_pnginfo_entries(
        [
            {"key": "parameters", "value": sdnext, "is_json": False},
            {"key": "prompt", "value": '{"1": {"class_type": "KSampler"}}', "is_json": True},
            {"key": "Comment", "value": "Plain caption text", "is_json": False},
        ]
    )
    assert enriched is not None
    assert "parsed_params" in enriched[0]
    assert "parsed_params" not in enriched[1]
    assert "parsed_params" not in enriched[2]

    # EXIF UserComment SD parameters + SwarmUI JSON
    exif_sd = json.dumps({"ExifOffset": 26, "ExifIFD": {"UserComment": sdnext}})
    parsed_sd = extract_sd_params_from_exif(exif_sd)
    assert parsed_sd is not None and parsed_sd[0]["source"] == "ExifIFD.UserComment"
    assert extract_sd_params_from_exif(json.dumps({"Make": "Sony", "Model": "ILCE-7M4"})) is None

    swarm_payload = json.dumps(
        {
            "sui_image_params": {
                "prompt": "(selfie)+++, full body, RAW photo",
                "model": "avalonTruvision_v4",
                "seed": 958358299,
                "steps": 60,
                "cfgscale": 7.0,
                "width": 512,
                "height": 512,
                "automaticvae": True,
                "negativeprompt": "",
                "swarm_version": "0.9.7.0",
            },
            "sui_extra_data": {"date": "2025-10-03", "generation_time": "5.64 sec"},
            "sui_models": [{"name": "avalonTruvision_v4.safetensors", "param": "model"}],
        }
    )
    parsed_sw = extract_sd_params_from_exif(json.dumps({"ExifIFD": {"UserComment": swarm_payload}}))
    assert parsed_sw is not None
    sw_rows = {r["key"]: r["value"] for r in parsed_sw[0]["rows"]}  # type: ignore[union-attr]
    assert sw_rows["Prompt"] == "(selfie)+++, full body, RAW photo"
    assert "Negative prompt" not in sw_rows
    assert sw_rows["Size"] == "512x512"
    assert sw_rows["Seed"] == "958358299"
    assert sw_rows["Model file"] == "avalonTruvision_v4.safetensors"
    assert sw_rows["Generation time"] == "5.64 sec"

    sw_enriched = enrich_pnginfo_entries(
        [{"key": "parameters", "value": swarm_payload, "is_json": True}]
    )
    assert sw_enriched is not None and "parsed_params" in sw_enriched[0]


def test_detail_view_parsed_generation_params_title_and_favorite_state(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "AI"
    sdnext = (
        "aetherpunk style woman adventurer\n"
        "Negative prompt: blurry\n"
        "Steps: 20, Size: 1024x1024, Seed: 1882887168, Model: cyberrealisticXL_v31"
    )
    _make_png_with_info(album / "sdnext.png", {"parameters": sdnext})

    # JPEG with EXIF UserComment SD params
    jpg_path = album / "hobbit.jpg"
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = b"ASCII\x00\x00\x00" + (
        b"hobbit girls dancing\nNegative prompt: \nSteps: 20, Seed: 3290214925, Model: sdxl"
    )
    Image.new("RGB", (32, 24), (100, 120, 80)).save(jpg_path, "JPEG", exif=exif.tobytes())

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    ids = {str(r[1]): int(r[0]) for r in conn.execute("SELECT id, filename FROM assets")}
    aid = ids["sdnext.png"]
    hobbit_id = ids["hobbit.jpg"]

    client = TestClient(create_app(photos, conn, db_root=db_root))

    # Parsed PNGInfo & EXIF params render on both full detail and lightbox partial
    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert "cyberrealisticXL_v31" in r.text
        assert "1882887168" in r.text
        # Filename row hidden when title is absent / equal to filename
        assert "<tr><td>Filename</td><td>sdnext.png</td></tr>" not in r.text

    for url in (f"/assets/{hobbit_id}", f"/assets/{hobbit_id}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert "hobbit girls dancing" in r.text
        assert "3290214925" in r.text

    # Distinct title reveals Filename row
    conn.execute("UPDATE assets SET title = 'Aetherpunk Adventurer' WHERE id = ?", (aid,))
    conn.commit()
    r_titled = client.get(f"/assets/{aid}")
    assert "Aetherpunk Adventurer" in r_titled.text
    assert "<tr><td>Filename</td><td>sdnext.png</td></tr>" in r_titled.text

    # Favorite & deletion queue toggles reflect in detail & partial
    assert (
        client.post(
            "/api/selection/favorite", json={"asset_ids": [aid], "favorited": True}
        ).status_code
        == 200
    )
    assert client.post("/api/deletion-candidates", json={"asset_ids": [aid]}).status_code == 200

    r_part = client.get(f"/assets/{aid}?partial=1")
    assert 'data-favorited="1"' in r_part.text
    assert 'data-queued-delete="1"' in r_part.text
    r_full = client.get(f"/assets/{aid}")
    assert 'aria-pressed="true"' in r_full.text
    conn.close()
