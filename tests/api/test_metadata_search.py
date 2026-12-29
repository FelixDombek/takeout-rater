"""Tests for DB-stored sidecar/EXIF/PNGInfo metadata and Metadata FTS5 search."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from takeout_rater.db.connection import open_db, open_library_db
from takeout_rater.db.queries import (
    get_asset_metadata,
    get_metadata_stats,
    search_metadata_text,
)
from takeout_rater.db.schema import CURRENT_SCHEMA_VERSION, migrate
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


def _make_exif_jpeg(path: Path, *, make: str, model: str, software: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 24), (100, 120, 140))
    exif = Image.Exif()
    exif[0x010F] = make  # Make
    exif[0x0110] = model  # Model
    if software:
        exif[0x0131] = software  # Software
    img.save(path, "JPEG", exif=exif.tobytes())


def _make_png_with_info(path: Path, chunks: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in chunks.items():
        pnginfo.add_text(k, v)
    Image.new("RGB", (32, 24), (50, 80, 110)).save(path, "PNG", pnginfo=pnginfo)


def test_migration_v26_to_v27_creates_metadata_table_and_fts_cascade(tmp_path: Path) -> None:
    db_path = tmp_path / "v26.sqlite"
    conn = open_db(db_path)
    migrate(conn)
    conn.execute("DROP TRIGGER asset_metadata_ai")
    conn.execute("DROP TRIGGER asset_metadata_ad")
    conn.execute("DROP TRIGGER asset_metadata_au")
    conn.execute("DROP TABLE asset_metadata_fts")
    conn.execute("DROP TABLE asset_metadata")
    conn.execute("PRAGMA user_version = 26")
    conn.commit()

    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION

    # Insert an asset + metadata and confirm deleting the asset cleans FTS5 too.
    conn.execute(
        "INSERT INTO assets (sha256, relpath, filename, ext, size_bytes, indexed_at)"
        " VALUES ('h1', 'a/p.jpg', 'p.jpg', '.jpg', 10, 1)"
    )
    aid = int(conn.execute("SELECT id FROM assets WHERE sha256 = 'h1'").fetchone()[0])
    from takeout_rater.db.queries import upsert_asset_metadata

    upsert_asset_metadata(
        conn,
        aid,
        sidecar_json=None,
        exif_json='{"Model": "Leica M11"}',
        pnginfo_json=None,
        search_text="Model: Leica M11",
    )
    hits, total = search_metadata_text(conn, "leica")
    assert total == 1 and hits[0]["asset_id"] == aid

    conn.execute("DELETE FROM assets WHERE id = ?", (aid,))
    conn.commit()
    hits_after, total_after = search_metadata_text(conn, "leica")
    assert total_after == 0 and hits_after == []
    conn.close()


def test_index_stores_sidecar_exif_pnginfo_and_detail_works_without_originals(
    tmp_path: Path,
) -> None:
    photos = tmp_path / "photos"
    album = photos / "Vacation"
    _make_exif_jpeg(
        album / "kyoto.jpg",
        make="Google",
        model="Pixel 9 Pro",
        software="HDR+ 1.0",
    )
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

    # Stored in asset_metadata.
    kyoto_meta = get_asset_metadata(conn, kyoto_id)
    assert kyoto_meta is not None
    assert kyoto_meta["sidecar_json"] and "Fushimi Inari" in kyoto_meta["sidecar_json"]
    assert kyoto_meta["exif_json"] and "Pixel 9 Pro" in kyoto_meta["exif_json"]
    assert kyoto_meta["pnginfo_json"] is None

    render_meta = get_asset_metadata(conn, render_id)
    assert render_meta is not None
    assert render_meta["pnginfo_json"] and "workflow_layout_sentinel" in render_meta["pnginfo_json"]
    # Workflow chunk is excluded from FTS search_text to avoid layout bloat.
    assert "workflow_layout_sentinel" not in render_meta["search_text"]
    assert "cyberpunk" in render_meta["search_text"]
    assert "KSampler" in render_meta["search_text"]

    # Even if original files & sidecars are removed/unmounted, detail pages still render all tabs.
    (album / "kyoto.jpg").unlink()
    (album / "kyoto.jpg.supplemental-metadata.json").unlink()
    (album / "render.png").unlink()

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    for url in (f"/assets/{kyoto_id}", f"/assets/{kyoto_id}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert 'data-tab="json"' in r.text
        assert 'data-tab="exif"' in r.text
        assert 'data-tab="pnginfo"' not in r.text
        assert "Fushimi Inari" in r.text
        assert "Pixel 9 Pro" in r.text

    for url in (f"/assets/{render_id}", f"/assets/{render_id}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert 'data-tab="pnginfo"' in r.text
        assert "neon cyberpunk street in rain" in r.text
        assert "workflow_layout_sentinel" in r.text

    # Metadata search API (JSON & HTML partial).
    r_exif = client.get("/api/search?mode=metadata&q=pixel+9")
    assert r_exif.status_code == 200
    d_exif = r_exif.json()
    assert d_exif["mode"] == "metadata"
    assert [x["asset_id"] for x in d_exif["results"]] == [kyoto_id]

    r_sidecar = client.get("/api/search?mode=metadata&q=kyoto")
    assert [x["asset_id"] for x in r_sidecar.json()["results"]] == [kyoto_id]

    r_png = client.get("/api/search?mode=metadata&q=cyberpunk")
    assert [x["asset_id"] for x in r_png.json()["results"]] == [render_id]

    r_comfy = client.get("/api/search?mode=metadata&q=ksampler")
    assert [x["asset_id"] for x in r_comfy.json()["results"]] == [render_id]

    # Workflow layout sentinel should not pollute metadata search.
    r_wf = client.get("/api/search?mode=metadata&q=workflow_layout_sentinel")
    assert r_wf.json()["results"] == []

    # Partial HTML renders highlighted snippet.
    r_partial = client.get("/api/search?mode=metadata&q=cyberpunk&partial=1")
    assert r_partial.status_code == 200
    assert "<mark>cyberpunk</mark>" in r_partial.text

    # Search page accepts mode=metadata.
    r_page = client.get("/search?mode=metadata")
    assert r_page.status_code == 200
    assert 'id="search-mode-text"' in r_page.text
    assert 'id="search-field-metadata" checked' in r_page.text
    conn.close()


def test_rescan_backfills_asset_metadata_for_older_assets(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "Trips"
    _make_exif_jpeg(album / "sony.jpg", make="Sony", model="ILCE-7M4")

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    # Simulate a pre-v5 database with no asset_metadata row and old indexer_version.
    aid = int(conn.execute("SELECT id FROM assets").fetchone()[0])
    conn.execute("DELETE FROM asset_metadata")
    conn.execute("UPDATE assets SET indexer_version = 4")
    # Seed a dummy clip_embeddings row so rescan skips importing torch in this CPU unit test.
    conn.execute(
        "INSERT OR REPLACE INTO clip_embeddings (asset_id, embedding, computed_at)"
        " VALUES (?, ?, 1)",
        (aid, b"\x00" * 16),
    )
    conn.commit()
    assert get_metadata_stats(conn)["indexed"] == 0

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)
    r = client.post("/api/jobs/rescan/start", json={"mode": "missing_only"})
    assert r.status_code == 200

    st: dict = {}
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        st = client.get("/api/jobs/status?job_type=rescan").json()
        if not st["running"]:
            break
        time.sleep(0.02)
    assert st.get("running") is False, f"Rescan did not finish: {st}"
    assert st.get("error") is None

    assert get_metadata_stats(conn)["indexed"] == 1
    hits, total = search_metadata_text(conn, "ILCE-7M4")
    assert total == 1 and len(hits) == 1
    conn.close()


def test_reindex_refreshes_stored_metadata_when_sidecar_added_or_image_changed(
    tmp_path: Path,
) -> None:
    photos = tmp_path / "photos"
    album = photos / "Trips"
    _make_exif_jpeg(album / "lake.jpg", make="Canon", model="EOS R5")

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    aid = int(conn.execute("SELECT id FROM assets WHERE filename = 'lake.jpg'").fetchone()[0])
    meta_before = get_asset_metadata(conn, aid)
    assert meta_before is not None
    assert meta_before["sidecar_json"] is None
    assert search_metadata_text(conn, "como")[1] == 0

    # Add a sidecar after initial indexing and re-run normal run_index().
    (album / "lake.jpg.supplemental-metadata.json").write_text(
        json.dumps({"title": "lake.jpg", "description": "Morning boat on Lake Como"}),
        encoding="utf-8",
    )
    run_index(photos, conn, db_root=db_root)

    meta_after_sidecar = get_asset_metadata(conn, aid)
    assert meta_after_sidecar is not None
    assert meta_after_sidecar["sidecar_json"] is not None
    assert "Lake Como" in meta_after_sidecar["sidecar_json"]
    assert "EOS R5" in (meta_after_sidecar["exif_json"] or "")
    assert search_metadata_text(conn, "como")[1] == 1

    # Replace image with updated EXIF and re-run normal run_index().
    _make_exif_jpeg(album / "lake.jpg", make="Nikon", model="Z8")
    run_index(photos, conn, db_root=db_root)

    meta_after_img = get_asset_metadata(conn, aid)
    assert meta_after_img is not None
    assert "Nikon" in (meta_after_img["exif_json"] or "")
    assert search_metadata_text(conn, "nikon")[1] == 1
    assert search_metadata_text(conn, "como")[1] == 1
    conn.close()


def test_parse_sd_parameters_sdnext_and_edge_cases() -> None:
    from takeout_rater.indexing.metadata import enrich_pnginfo_entries, parse_sd_parameters

    sdnext = (
        "aetherpunk style woman adventurer, wide shot, 35mm lens feel, dynamic pose, "
        "soft rim light and volumetric rays, cinematic composition, salt spray atmosphere, "
        "natural color grading, photoreal finish with a hint of oversaturation, high detail, "
        "sharp focus, film grain subtle.\n"
        "Negative prompt: \n"
        r"Steps: 20, Size: 1024x1024, Seed: 1882887168, CFG scale: 6, "
        r"Styles: Reference\aetherpunk style, App: SD.Next, Version: 7c8f42f, "
        r"Pipeline: StableDiffusionXLPipeline, Operations: txt2img, Model: cyberrealisticXL_v31, "
        r"Model hash: 95d17e744f, CodeFormer visibility: 0.5, CodeFormer weight: 0.2"
    )
    rows = parse_sd_parameters(sdnext)
    assert rows is not None
    as_map = {r["key"]: r["value"] for r in rows}
    assert as_map["Prompt"].startswith("aetherpunk style woman adventurer")
    assert "Negative prompt" not in as_map  # empty negative prompt omitted
    assert as_map["Steps"] == "20"
    assert as_map["Size"] == "1024x1024"
    assert as_map["Seed"] == "1882887168"
    assert as_map["CFG scale"] == "6"
    assert as_map["Styles"] == r"Reference\aetherpunk style"
    assert as_map["App"] == "SD.Next"
    assert as_map["Pipeline"] == "StableDiffusionXLPipeline"
    assert as_map["Model"] == "cyberrealisticXL_v31"
    assert as_map["CodeFormer visibility"] == "0.5"
    assert as_map["CodeFormer weight"] == "0.2"

    # Multi-line prompt + negative prompt + quoted commas + unquoted commas in value.
    complex_params = (
        "line one prompt\nline two prompt\n"
        "Negative prompt: blurry, lowres\nugly hands\n"
        "Steps: 30, Sampler: Euler a, Styles: photo, cinematic, "
        'Lora hashes: "foo: abc123, bar: def456", Model: sdxl_base'
    )
    rows2 = parse_sd_parameters(complex_params)
    assert rows2 is not None
    m2 = {r["key"]: r["value"] for r in rows2}
    assert m2["Prompt"] == "line one prompt\nline two prompt"
    assert m2["Negative prompt"] == "blurry, lowres\nugly hands"
    assert m2["Styles"] == "photo, cinematic"
    assert m2["Lora hashes"] == "foo: abc123, bar: def456"
    assert m2["Model"] == "sdxl_base"

    # Arbitrary plain text should not be misclassified as SD parameters.
    assert parse_sd_parameters("Just a normal PNG comment.\nAuthor: Jane, Location: Paris") is None

    # Enrich keeps JSON entries untouched and attaches parsed_params only when matched.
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


def test_detail_view_parsed_pnginfo_table_and_favorite_toggle(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "AI"
    sdnext = (
        "aetherpunk style woman adventurer, wide shot\n"
        "Negative prompt: blurry\n"
        r"Steps: 20, Size: 1024x1024, Seed: 1882887168, Styles: Reference\aetherpunk style, "
        r"App: SD.Next, Model: cyberrealisticXL_v31"
    )
    _make_png_with_info(album / "sdnext.png", {"parameters": sdnext})

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    aid = int(conn.execute("SELECT id FROM assets WHERE filename = 'sdnext.png'").fetchone()[0])

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        # Parsed PNGInfo table + raw toggle rendered (Prompt & Negative prompt span 2 cols).
        assert "lb-pnginfo-table" in r.text
        assert "data-pnginfo-raw-toggle" in r.text
        assert '<td colspan="2">' in r.text
        assert '<div class="lb-pnginfo-prompt-label">Prompt</div>' in r.text
        assert '<div class="lb-pnginfo-prompt-label">Negative prompt</div>' in r.text
        assert "<td>Steps</td>" in r.text
        assert "<td>cyberrealisticXL_v31</td>" in r.text
        # Favorite & delete state: buttons on detail.html, data attributes on detail_partial.html.
        assert "<td>Favorited</td>" not in r.text
        if "partial=1" in url:
            assert f'data-asset-id="{aid}"' in r.text
            assert 'data-favorited="0"' in r.text
            assert 'data-queued-delete="0"' in r.text
        else:
            assert f'data-favorite-asset-id="{aid}"' in r.text
            assert f'data-delete-asset-id="{aid}"' in r.text
            assert 'aria-pressed="false"' in r.text
            assert 'id="img-overlay-fav"' in r.text
            assert 'id="img-overlay-del"' in r.text
        # Filename row is hidden when no distinct title is set.
        assert "<tr><td>Filename</td><td>sdnext.png</td></tr>" not in r.text

    # When a distinct sidecar title exists, the Filename row should be shown.
    conn.execute("UPDATE assets SET title = 'Aetherpunk Adventurer' WHERE id = ?", (aid,))
    conn.commit()
    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r_titled = client.get(url)
        assert r_titled.status_code == 200
        assert "Aetherpunk Adventurer" in r_titled.text
        assert "<tr><td>Filename</td><td>sdnext.png</td></tr>" in r_titled.text

    # When title matches filename, the Filename row stays hidden.
    conn.execute("UPDATE assets SET title = 'sdnext.png' WHERE id = ?", (aid,))
    conn.commit()
    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r_same = client.get(url)
        assert r_same.status_code == 200
        assert "<tr><td>Filename</td><td>sdnext.png</td></tr>" not in r_same.text

    # Toggle favorite & deletion queue via API and verify both detail views reflect the state.
    r_fav = client.post("/api/selection/favorite", json={"asset_ids": [aid], "favorited": True})
    assert r_fav.status_code == 200
    r_del = client.post("/api/deletion-candidates", json={"asset_ids": [aid]})
    assert r_del.status_code == 200

    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        if "partial=1" in url:
            assert f'data-asset-id="{aid}"' in r.text
            assert 'data-favorited="1"' in r.text
            assert 'data-queued-delete="1"' in r.text
        else:
            assert f'data-favorite-asset-id="{aid}"' in r.text
            assert f'data-delete-asset-id="{aid}"' in r.text
            assert 'aria-pressed="true"' in r.text
            assert "is-favorited" in r.text
            assert "is-queued-delete" in r.text
    conn.close()


def test_exif_usercomment_sd_parameters_parsed_below_exif_panel(tmp_path: Path) -> None:
    from takeout_rater.indexing.metadata import extract_sd_params_from_exif

    user_comment = (
        "Some happy hobbit girls dancing around an apple tree\n"
        "Negative prompt: \n"
        "Steps: 20, Size: 1024x1024, Seed: 3290214925, CFG scale: 6, App: SD.Next, "
        "Version: 7c8f42f, Pipeline: StableDiffusionXLPipeline, Operations: txt2img, "
        "Model: cyberrealisticXL_v31, Model hash: 95d17e744f"
    )
    exif_json = json.dumps(
        {"ExifOffset": 26, "ExifIFD": {"UserComment": user_comment}},
        indent=2,
    )
    parsed = extract_sd_params_from_exif(exif_json)
    assert parsed is not None
    assert len(parsed) == 1
    assert parsed[0]["source"] == "ExifIFD.UserComment"
    rows = {r["key"]: r["value"] for r in parsed[0]["rows"]}  # type: ignore[union-attr]
    assert rows["Prompt"] == "Some happy hobbit girls dancing around an apple tree"
    assert "Negative prompt" not in rows
    assert rows["Steps"] == "20"
    assert rows["Seed"] == "3290214925"
    assert rows["Model"] == "cyberrealisticXL_v31"

    # Normal camera EXIF should produce None.
    normal_exif = json.dumps({"Make": "Sony", "Model": "ILCE-7M4"})
    assert extract_sd_params_from_exif(normal_exif) is None

    # End-to-end detail page + lightbox partial: parsed table rendered after EXIF <pre>.
    photos = tmp_path / "photos"
    album = photos / "AI"
    jpg_path = album / "hobbit.jpg"
    jpg_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 24), (100, 120, 80))
    exif = Image.Exif()
    # Store EXIF UserComment (0x9286) inside ExifIFD with ASCII prefix.
    exif.get_ifd(0x8769)[0x9286] = b"ASCII\x00\x00\x00" + user_comment.encode("utf-8")
    img.save(jpg_path, "JPEG", exif=exif.tobytes())

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    aid = int(conn.execute("SELECT id FROM assets WHERE filename = 'hobbit.jpg'").fetchone()[0])

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert 'data-panel="exif"' in r.text
        assert "has-parsed-params" in r.text
        assert "ExifIFD.UserComment" in r.text
        # The parsed table appears after the EXIF <pre> inside the EXIF panel.
        pre_pos = r.text.index('data-panel="exif"')
        tbl_pos = r.text.index("lb-pnginfo-table", pre_pos)
        pre_end = r.text.index("</pre>", pre_pos)
        assert tbl_pos > pre_end
        assert '<td colspan="2">' in r.text
        assert (
            '<div class="lb-pnginfo-prompt-val">'
            "Some happy hobbit girls dancing around an apple tree</div>" in r.text
        )
        assert "<td>3290214925</td>" in r.text
        assert "<td>cyberrealisticXL_v31</td>" in r.text
    conn.close()


def test_exif_usercomment_swarmui_json_parsed_into_table(tmp_path: Path) -> None:
    from takeout_rater.indexing.metadata import (
        enrich_pnginfo_entries,
        extract_sd_params_from_exif,
    )

    swarm_payload = json.dumps(
        {
            "sui_image_params": {
                "prompt": "(selfie)+++, full body, RAW photo",
                "model": "avalonTruvision_v4",
                "images": 4,
                "seed": 958358299,
                "steps": 60,
                "cfgscale": 7.0,
                "aspectratio": "1:1",
                "width": 512,
                "height": 512,
                "automaticvae": True,
                "negativeprompt": "",
                "swarm_version": "0.9.7.0",
            },
            "sui_extra_data": {
                "date": "2025-10-03",
                "prep_time": "5.97 sec",
                "generation_time": "5.64 sec",
            },
            "sui_models": [
                {
                    "name": "avalonTruvision_v4.safetensors",
                    "param": "model",
                    "hash": "0x9f6776b86e838c3d5ca4c36bdcdc16abb5fe10fc2bff9d02c41637be6950d5b9",
                }
            ],
        },
        indent=2,
    )
    exif_json = json.dumps(
        {"ExifOffset": 26, "ExifIFD": {"UserComment": swarm_payload}},
        indent=2,
    )
    parsed = extract_sd_params_from_exif(exif_json)
    assert parsed is not None
    assert len(parsed) == 1
    assert parsed[0]["source"] == "ExifIFD.UserComment"
    rows = {r["key"]: r["value"] for r in parsed[0]["rows"]}  # type: ignore[union-attr]
    assert rows["Prompt"] == "(selfie)+++, full body, RAW photo"
    assert "Negative prompt" not in rows
    assert rows["Model"] == "avalonTruvision_v4"
    assert rows["Images"] == "4"
    assert rows["Seed"] == "958358299"
    assert rows["Steps"] == "60"
    assert rows["CFG scale"] == "7"
    assert rows["Aspect ratio"] == "1:1"
    assert rows["Size"] == "512x512"
    assert rows["Automatic VAE"] == "true"
    assert rows["SwarmUI version"] == "0.9.7.0"
    assert rows["Date"] == "2025-10-03"
    assert rows["Prep time"] == "5.97 sec"
    assert rows["Generation time"] == "5.64 sec"
    assert rows["Model file"] == "avalonTruvision_v4.safetensors"
    assert (
        rows["Model hash"] == "0x9f6776b86e838c3d5ca4c36bdcdc16abb5fe10fc2bff9d02c41637be6950d5b9"
    )

    # Also parsed when stored as a JSON PNGInfo chunk.
    enriched = enrich_pnginfo_entries(
        [{"key": "parameters", "value": swarm_payload, "is_json": True}]
    )
    assert enriched is not None
    assert "parsed_params" in enriched[0]

    # End-to-end JPEG EXIF rendering in detail view + lightbox partial.
    photos = tmp_path / "photos"
    album = photos / "AI"
    jpg_path = album / "swarm.jpg"
    jpg_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 24), (80, 90, 100))
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = b"ASCII\x00\x00\x00" + swarm_payload.encode("utf-8")
    img.save(jpg_path, "JPEG", exif=exif.tobytes())

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    aid = int(conn.execute("SELECT id FROM assets WHERE filename = 'swarm.jpg'").fetchone()[0])

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    for url in (f"/assets/{aid}", f"/assets/{aid}?partial=1"):
        r = client.get(url)
        assert r.status_code == 200
        assert "has-parsed-params" in r.text
        assert "ExifIFD.UserComment" in r.text
        assert '<div class="lb-pnginfo-prompt-label">Prompt</div>' in r.text
        assert "<td>512x512</td>" in r.text
        assert "<td>958358299</td>" in r.text
        assert "<td>avalonTruvision_v4.safetensors</td>" in r.text
        assert "<td>5.64 sec</td>" in r.text
    conn.close()
