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
    assert 'id="search-mode-metadata"' in r_page.text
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
