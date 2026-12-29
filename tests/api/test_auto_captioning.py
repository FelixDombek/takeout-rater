"""Tests for Phase 1 auto-captioning (Florence-2), schema v28, caption search, and prompt resolution."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from takeout_rater.captioning.prompts import (
    extract_embedded_prompt_from_metadata,
    resolve_asset_prompts,
)
from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    get_asset_caption,
    get_caption_stats,
    list_asset_ids_without_caption,
    search_captions_text,
    upsert_asset_captions,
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


def _make_jpg(path: Path, color: tuple[int, int, int] = (80, 120, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path, "JPEG")


def _make_png_with_sd_prompt(path: Path, prompt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", f"{prompt}\nNegative prompt: blurry\nSteps: 20, Size: 512x512")
    Image.new("RGB", (32, 24), (40, 60, 90)).save(path, "PNG", pnginfo=pnginfo)


def test_schema_v27_to_v28_migration_adds_asset_captions_and_fts() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION

    # Simulate an existing v27 DB before asset_captions existed.
    conn.executescript(
        """
        DROP TRIGGER IF EXISTS asset_captions_ai;
        DROP TRIGGER IF EXISTS asset_captions_ad;
        DROP TRIGGER IF EXISTS asset_captions_au;
        DROP TABLE IF EXISTS asset_captions_fts;
        DROP TABLE IF EXISTS asset_captions;
        PRAGMA user_version = 27;
        """
    )
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION

    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'trigger')"
        ).fetchall()
    }
    assert "asset_captions" in tables
    assert "asset_captions_fts" in tables
    assert "asset_captions_au" in tables
    conn.close()


def test_caption_queries_fts_update_and_prompt_resolution(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "Mix"
    _make_png_with_sd_prompt(album / "ai_png.png", "aetherpunk adventurer on coastal cliffs")
    _make_jpg(album / "ai_exif.jpg", (90, 90, 90))
    _make_jpg(album / "plain.jpg", (120, 140, 100))
    _make_jpg(album / "empty.jpg", (150, 100, 100))

    # Add EXIF UserComment SD prompt to ai_exif.jpg.
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = (
        b"ASCII\x00\x00\x00"
        b"hobbit girls dancing near an apple tree\nNegative prompt: \nSteps: 20, Model: sdxl"
    )
    Image.new("RGB", (32, 24), (90, 90, 90)).save(
        album / "ai_exif.jpg", "JPEG", exif=exif.tobytes()
    )

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    ids = {
        r["filename"]: int(r["id"])
        for r in conn.execute("SELECT id, filename FROM assets").fetchall()
    }
    assert len(list_asset_ids_without_caption(conn)) == 4

    upsert_asset_captions(
        conn,
        [
            (
                ids["ai_png.png"],
                "a woman standing by the sea",
                "<CAPTION>",
                "florence-community/Florence-2-base",
            ),
            (
                ids["plain.jpg"],
                "a bright café with wooden tables",
                "<CAPTION>",
                "florence-community/Florence-2-base",
            ),
        ],
    )
    assert get_caption_stats(conn) == {"total_assets": 4, "captioned": 2, "with_caption": 2}
    assert sorted(list_asset_ids_without_caption(conn)) == sorted(
        [ids["ai_exif.jpg"], ids["empty.jpg"]]
    )

    # Diacritic-folded FTS5 search finds "café" via "cafe".
    hits, total = search_captions_text(conn, "cafe")
    assert total == 1 and hits[0]["asset_id"] == ids["plain.jpg"]

    # Updating a caption via ON CONFLICT DO UPDATE replaces the FTS entry cleanly.
    upsert_asset_captions(
        conn,
        [
            (
                ids["plain.jpg"],
                "a red vintage bicycle near a stone wall",
                "<CAPTION>",
                "florence-community/Florence-2-base",
            )
        ],
    )
    assert search_captions_text(conn, "cafe")[1] == 0
    hits2, total2 = search_captions_text(conn, "bicycle")
    assert total2 == 1 and hits2[0]["asset_id"] == ids["plain.jpg"]
    row = get_asset_caption(conn, ids["plain.jpg"])
    assert row is not None and row["caption"] == "a red vintage bicycle near a stone wall"

    # Prompt resolution prefers embedded PNGInfo / EXIF prompts over captions,
    # falls back to caption when no embedded prompt exists, and omits assets with neither.
    resolved = resolve_asset_prompts(conn, list(ids.values()))
    assert resolved[ids["ai_png.png"]] == ("aetherpunk adventurer on coastal cliffs", "metadata")
    assert resolved[ids["ai_exif.jpg"]] == ("hobbit girls dancing near an apple tree", "metadata")
    assert resolved[ids["plain.jpg"]] == ("a red vintage bicycle near a stone wall", "caption")
    assert ids["empty.jpg"] not in resolved

    assert (
        extract_embedded_prompt_from_metadata({"exif_json": json.dumps({"Make": "Sony"})}) is None
    )
    conn.close()


def test_caption_job_search_and_detail_ui(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "Trip"
    _make_png_with_sd_prompt(album / "prompted.png", "futuristic neon skyline at dusk")
    _make_jpg(album / "beach.jpg", (200, 180, 120))

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    ids = {
        r["filename"]: int(r["id"])
        for r in conn.execute("SELECT id, filename FROM assets").fetchall()
    }

    class _FakeCaptionEngine:
        def __init__(
            self,
            *,
            model_id: str,
            task: str,
            accelerator: str,
            fp16: bool,
        ) -> None:
            self.model_id = model_id
            self.task = task
            self.active_accelerator = "cpu"
            self.closed = False

        def caption_batch(self, images: list[object]) -> list[str]:
            return ["sunny sandy beach with blue ocean waves" for _ in images]

        def close(self) -> None:
            self.closed = True

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # Validation checks.
    assert (
        client.post("/api/jobs/caption/start", json={"model_id": "unknown/model"}).status_code
        == 400
    )
    assert client.post("/api/jobs/caption/start", json={"task": "<BAD>"}).status_code == 400
    assert client.post("/api/jobs/caption/start", json={"batch_size": 0}).status_code == 400

    # Run captioning job skipping assets that already have an embedded prompt.
    with patch("takeout_rater.captioning.engine.CaptionEngine", _FakeCaptionEngine):
        r_start = client.post(
            "/api/jobs/caption/start",
            json={
                "model_id": "florence-community/Florence-2-base",
                "task": "<CAPTION>",
                "batch_size": 4,
                "accelerator": "cpu",
                "skip_with_embedded_prompt": True,
            },
        )
        assert r_start.status_code == 200

        st: dict = {}
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = client.get("/api/jobs/status?job_type=caption").json()
            if not st["running"]:
                break
            time.sleep(0.02)

    assert st.get("running") is False
    assert st.get("error") is None
    assert st.get("processed") == 1  # prompted.png was skipped; only beach.jpg captioned
    assert st.get("diagnostics", {}).get("skipped_embedded") == 1

    # Status endpoint reports coverage.
    r_status = client.get("/api/captions/status")
    assert r_status.status_code == 200
    sdata = r_status.json()
    assert sdata["total_assets"] == 2
    assert sdata["captioned"] == 1
    assert sdata["with_caption"] == 1

    # Caption search (JSON + HTML partial) finds beach.jpg.
    r_json = client.get("/api/search?mode=captions&q=ocean")
    assert r_json.status_code == 200
    jdata = r_json.json()
    assert jdata["mode"] == "captions"
    assert [x["asset_id"] for x in jdata["results"]] == [ids["beach.jpg"]]

    r_partial = client.get("/api/search?mode=captions&q=ocean&partial=1")
    assert r_partial.status_code == 200
    assert "<mark>ocean</mark>" in r_partial.text

    # Unified browse/search page & Jobs page include the new caption UI controls.
    r_search_page = client.get("/search?mode=captions", follow_redirects=True)
    assert r_search_page.status_code == 200
    assert 'id="search-mode-text"' in r_search_page.text
    assert 'id="search-field-captions" checked' in r_search_page.text
    assert 'id="search-caption-coverage"' in r_search_page.text

    r_jobs_page = client.get("/jobs")
    assert r_jobs_page.status_code == 200
    assert 'id="card-caption"' in r_jobs_page.text

    # Detail view & lightbox partial render the stored caption row.
    for url in (f"/assets/{ids['beach.jpg']}", f"/assets/{ids['beach.jpg']}?partial=1"):
        r_det = client.get(url)
        assert r_det.status_code == 200
        assert "<td>Caption</td>" in r_det.text
        assert "sunny sandy beach with blue ocean waves" in r_det.text

    # Uncaptioned asset omits the Caption row.
    r_uncap = client.get(f"/assets/{ids['prompted.png']}")
    assert r_uncap.status_code == 200
    assert "<td>Caption</td>" not in r_uncap.text
    conn.close()


def test_swarmui_json_pnginfo_and_exif_prompts_detected(tmp_path: Path) -> None:
    """SwarmUI JSON in PNGInfo (is_json=True) and EXIF UserComment are both promptable."""
    from takeout_rater.captioning.prompts import list_promptable_asset_ids

    photos = tmp_path / "photos"
    album = photos / "Swarm"
    album.mkdir(parents=True, exist_ok=True)

    # 1) PNG with SwarmUI JSON in parameters text chunk (extract_pnginfo marks is_json=True).
    swarm_png_payload = json.dumps(
        {
            "sui_image_params": {
                "prompt": "emerald dragon perched on obsidian spire",
                "negativeprompt": "blurry",
                "steps": 25,
                "cfgscale": 7.0,
            }
        }
    )
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", swarm_png_payload)
    Image.new("RGB", (32, 24), (20, 80, 60)).save(album / "swarm.png", "PNG", pnginfo=pnginfo)

    # 2) JPEG with SwarmUI JSON in EXIF UserComment (no PNGInfo, no caption).
    swarm_exif_payload = json.dumps(
        {
            "sui_image_params": {
                "prompt": "sunlit cedar library with spiral staircase",
                "steps": 20,
            }
        }
    )
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = b"ASCII\x00\x00\x00" + swarm_exif_payload.encode("utf-8")
    Image.new("RGB", (32, 24), (110, 70, 40)).save(
        album / "swarm_exif.jpg", "JPEG", exif=exif.tobytes()
    )

    # 3) Plain uncaptioned JPEG (not promptable).
    _make_jpg(album / "plain.jpg", (200, 200, 200))

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    ids = {
        r["filename"]: int(r["id"])
        for r in conn.execute("SELECT id, filename FROM assets").fetchall()
    }

    promptable = list_promptable_asset_ids(conn)
    assert promptable == {ids["swarm.png"], ids["swarm_exif.jpg"]}

    resolved = resolve_asset_prompts(conn, list(ids.values()))
    assert resolved[ids["swarm.png"]] == ("emerald dragon perched on obsidian spire", "metadata")
    assert resolved[ids["swarm_exif.jpg"]] == (
        "sunlit cedar library with spiral staircase",
        "metadata",
    )
    assert ids["plain.jpg"] not in resolved

    # Also verify the SQL prefilter branch when some captions already exist.
    upsert_asset_captions(
        conn, [(ids["plain.jpg"], "plain gray square", "florence-2-base", "<CAPTION>")]
    )
    assert list_promptable_asset_ids(conn) == {
        ids["swarm.png"],
        ids["swarm_exif.jpg"],
        ids["plain.jpg"],
    }
    conn.close()
