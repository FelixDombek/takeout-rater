"""Tests for the unified browse + search experience on /assets."""

from __future__ import annotations

import re
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    upsert_asset_captions,
    upsert_asset_metadata,
    upsert_asset_scores,
    upsert_ocr_texts,
)
from takeout_rater.indexing.run import run_index
from takeout_rater.ui.app import create_app


@pytest.fixture(autouse=True)
def _disable_embedding_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _shown_ids(html: str) -> list[int]:
    return [int(m) for m in re.findall(r'data-lb-id="(\d+)"', html)]


def _make_library(tmp_path: Path):
    photos = tmp_path / "photos"
    specs = [
        ("Trip/beach.jpg", (220, 180, 100), 1_700_000_100, 1, 8.5),
        ("Trip/mountain.jpg", (80, 120, 200), 1_700_000_200, 0, 9.2),
        ("Work/invoice.jpg", (240, 240, 240), 1_700_000_300, 0, 4.1),
        ("Work/beach_note.jpg", (180, 190, 210), 1_700_000_400, 1, 6.0),
    ]
    for rel, color, _ts, _fav, _score in specs:
        p = photos / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), color).save(p, "JPEG")

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)

    ids: dict[str, int] = {}
    for rel, _color, ts, fav, score in specs:
        fname = Path(rel).name
        row = conn.execute("SELECT id FROM assets WHERE filename = ?", (fname,)).fetchone()
        assert row is not None
        aid = int(row[0])
        ids[fname] = aid
        conn.execute("UPDATE assets SET taken_at = ?, favorited = ? WHERE id = ?", (ts, fav, aid))
        upsert_asset_scores(
            conn, "aesthetic", "laion_v2", [(aid, "aesthetic", score)], scorer_version="1"
        )
    conn.commit()
    return photos, db_root, conn, ids


def _unit(vec: list[float]) -> bytes:
    arr = np.zeros(768, dtype=np.float32)
    arr[: len(vec)] = vec
    arr /= np.linalg.norm(arr)
    return arr.astype("<f4").tobytes()


def test_search_redirect_preserves_query_and_mode(tmp_path: Path) -> None:
    photos, db_root, conn, _ids = _make_library(tmp_path)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    r = client.get(
        "/search?q=sunset&mode=captions&model=clip-vit-l-14",
        follow_redirects=False,
    )
    assert r.status_code == 307
    loc = r.headers["location"]
    assert loc.startswith("/assets?")
    assert "q=sunset" in loc
    assert "search_mode=text" in loc
    assert "search_fields=captions" in loc
    assert "search_model=clip-vit-l-14" in loc

    r_all = client.get("/search?q=hello&mode=all", follow_redirects=False)
    assert r_all.status_code == 307
    assert "search_mode=text" in r_all.headers["location"]
    assert "search_fields=" not in r_all.headers["location"]
    conn.close()


def test_composable_visual_search_filters_sorting_and_range(tmp_path: Path) -> None:
    photos, db_root, conn, ids = _make_library(tmp_path)
    # Give each asset a distinct 768-dim CLIP embedding so cosine similarities are deterministic:
    # beach.jpg: 1.0, beach_note.jpg: 0.8, mountain.jpg: 0.5, invoice.jpg: 0.0
    bulk_upsert_clip_embeddings(
        conn,
        [
            (ids["beach.jpg"], _unit([1.0, 0.0])),
            (ids["beach_note.jpg"], _unit([0.8, 0.6])),
            (ids["mountain.jpg"], _unit([0.5, 0.866])),
            (ids["invoice.jpg"], _unit([0.0, 1.0])),
        ],
    )
    q_vec = np.zeros(768, dtype=np.float32)
    q_vec[0] = 1.0

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    with patch("takeout_rater.embeddings.search_backbones.encode_text", return_value=q_vec):
        # 1) Default relevance order across all 4 photos.
        r_all = client.get("/assets", params={"q": "beach", "search_mode": "visual"})
        assert r_all.status_code == 200
        assert _shown_ids(r_all.text) == [
            ids["beach.jpg"],
            ids["beach_note.jpg"],
            ids["mountain.jpg"],
            ids["invoice.jpg"],
        ]
        assert 'class="sim-badge"' in r_all.text
        assert "— search relevance —" in r_all.text
        assert 'value="date"' in r_all.text

        # 2) Compose with folder filter (Trip) + min_sim cutoff.
        r_trip = client.get(
            "/assets",
            params={
                "q": "beach",
                "search_mode": "visual",
                "view": "fs",
                "folder": "Trip",
                "min_sim": "0.6",
            },
        )
        assert r_trip.status_code == 200
        assert _shown_ids(r_trip.text) == [ids["beach.jpg"]]

        # 3) Compose with Favorites only.
        r_fav = client.get(
            "/assets", params={"q": "beach", "search_mode": "visual", "favorited": "1"}
        )
        assert _shown_ids(r_fav.text) == [ids["beach.jpg"], ids["beach_note.jpg"]]

        # 4) Explicit score sort + top_k=2 re-orders top 2 visual matches by aesthetic score.
        r_score = client.get(
            "/assets",
            params={
                "q": "beach",
                "search_mode": "visual",
                "sort_by": "aesthetic:laion_v2:aesthetic",
                "top_k": "2",
            },
        )
        assert _shown_ids(r_score.text) == [ids["beach.jpg"], ids["beach_note.jpg"]]

        # With top_k=3, mountain.jpg (aesthetic 9.2) rises to #1 above beach.jpg (8.5)!
        r_score3 = client.get(
            "/assets",
            params={
                "q": "beach",
                "search_mode": "visual",
                "sort_by": "aesthetic:laion_v2:aesthetic",
                "top_k": "3",
            },
        )
        assert _shown_ids(r_score3.text) == [
            ids["mountain.jpg"],
            ids["beach.jpg"],
            ids["beach_note.jpg"],
        ]

        # 5) Explicit date sort ascending on min_sim >= 0.5.
        r_date = client.get(
            "/assets",
            params={
                "q": "beach",
                "search_mode": "visual",
                "min_sim": "0.5",
                "sort_by": "date",
                "sort_desc": "0",
            },
        )
        assert _shown_ids(r_date.text) == [
            ids["beach.jpg"],
            ids["mountain.jpg"],
            ids["beach_note.jpg"],
        ]

        # 6) Shift-click range selection works over visual search results.
        r_range = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "range_start": 1, "range_end": 2},
        )
        assert r_range.status_code == 200
        assert r_range.json() == {"asset_ids": [ids["beach_note.jpg"], ids["mountain.jpg"]]}

        # 7) Infinite scroll partial works over visual search results.
        r_partial = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "partial": "1", "page": "1"},
        )
        assert r_partial.status_code == 200
        assert _shown_ids(r_partial.text) == [
            ids["beach.jpg"],
            ids["beach_note.jpg"],
            ids["mountain.jpg"],
            ids["invoice.jpg"],
        ]

        # 8) Global invert works on Visual search: hides matches >= min_sim, or reverses order.
        r_vis_inv_cut = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "min_sim": "0.6", "search_invert": "1"},
        )
        assert r_vis_inv_cut.status_code == 200
        assert _shown_ids(r_vis_inv_cut.text) == [ids["invoice.jpg"], ids["mountain.jpg"]]

        r_vis_inv_all = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "search_invert": "1"},
        )
        assert _shown_ids(r_vis_inv_all.text) == [
            ids["invoice.jpg"],
            ids["mountain.jpg"],
            ids["beach_note.jpg"],
            ids["beach.jpg"],
        ]
    conn.close()


def test_composable_fts_search_modes_filters_sorting_and_snippets(tmp_path: Path) -> None:
    photos, db_root, conn, ids = _make_library(tmp_path)
    now = int(time.time())
    upsert_ocr_texts(
        conn,
        [
            (ids["beach.jpg"], "SUNNY BEACH CAFE", "thumbnail", 0.95, 1, now),
            (ids["beach_note.jpg"], "Beach resort invoice #42", "thumbnail", 0.9, 1, now),
            (ids["invoice.jpg"], "Office invoice #99", "thumbnail", 0.92, 1, now),
        ],
    )
    upsert_asset_captions(
        conn,
        [
            (ids["beach.jpg"], "golden sunset over sandy beach", "<CAPTION>", "florence-2-base"),
            (
                ids["mountain.jpg"],
                "snowy alpine mountain peak at sunset",
                "<CAPTION>",
                "florence-2-base",
            ),
        ],
    )
    upsert_asset_metadata(
        conn,
        ids["beach.jpg"],
        sidecar_json=None,
        exif_json='{"Model": "Sony A7"}',
        pnginfo_json=None,
        search_text="Model: Sony A7",
    )
    upsert_asset_metadata(
        conn,
        ids["mountain.jpg"],
        sidecar_json=None,
        exif_json='{"Model": "Sony A7R"}',
        pnginfo_json=None,
        search_text="Model: Sony A7R",
    )

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # UI exposes only Visual | Text at top level + 4 individually toggleable text fields + global invert.
    r_ui = client.get("/assets")
    assert r_ui.status_code == 200
    assert 'id="search-mode-visual"' in r_ui.text
    assert 'id="search-mode-text"' in r_ui.text
    assert 'id="search-mode-captions"' not in r_ui.text
    assert 'id="search-mode-metadata"' not in r_ui.text
    assert 'id="search-mode-filename"' not in r_ui.text
    for field in ("ocr", "captions", "metadata", "filename"):
        assert f'id="search-field-{field}"' in r_ui.text
    assert 'id="filter-name-not"' in r_ui.text

    # All text mode (search_mode=text with no search_fields) matches regex across all 4 sources.
    r_all_text = client.get(
        "/assets",
        params={"q": r"invoice\s+#99|alpine|Sony\s+A7$|beach_note", "search_mode": "text"},
    )
    assert r_all_text.status_code == 200
    assert set(_shown_ids(r_all_text.text)) == {
        ids["beach.jpg"],
        ids["mountain.jpg"],
        ids["invoice.jpg"],
        ids["beach_note.jpg"],
    }
    assert "OCR: " in r_all_text.text
    assert "Caption: " in r_all_text.text
    assert "Metadata: " in r_all_text.text

    # Global invert across All text hides every photo matching any enabled source.
    r_all_inv = client.get(
        "/assets",
        params={"q": r"beach|Sony", "search_mode": "text", "search_invert": "1"},
    )
    assert r_all_inv.status_code == 200
    assert _shown_ids(r_all_inv.text) == [ids["invoice.jpg"]]

    # Custom subset of text fields (OCR + Captions only) with regex and invert.
    r_subset = client.get(
        "/assets",
        params={
            "q": r"#\d+|alpine",
            "search_mode": "text",
            "search_fields": "ocr,captions",
        },
    )
    assert set(_shown_ids(r_subset.text)) == {
        ids["beach_note.jpg"],
        ids["invoice.jpg"],
        ids["mountain.jpg"],
    }
    r_subset_inv = client.get(
        "/assets",
        params={
            "q": r"#\d+|alpine",
            "search_mode": "text",
            "search_fields": "ocr,captions",
            "search_invert": "1",
        },
    )
    assert _shown_ids(r_subset_inv.text) == [ids["beach.jpg"]]

    # OCR composed with folder filter (Work only) using regex.
    r_ocr = client.get(
        "/assets",
        params={
            "q": r"beach\s+resort",
            "search_mode": "text",
            "search_fields": "ocr",
            "view": "fs",
            "folder": "Work",
        },
    )
    assert r_ocr.status_code == 200
    assert _shown_ids(r_ocr.text) == [ids["beach_note.jpg"]]
    assert "<mark>Beach resort</mark>" in r_ocr.text

    # OCR inverted includes photos that have no OCR row at all (mountain.jpg).
    r_ocr_inv = client.get(
        "/assets",
        params={
            "q": r"invoice",
            "search_mode": "text",
            "search_fields": "ocr",
            "search_invert": "1",
        },
    )
    assert set(_shown_ids(r_ocr_inv.text)) == {ids["beach.jpg"], ids["mountain.jpg"]}

    # Captions (including legacy search_mode=captions) composed with explicit aesthetic sort.
    r_cap = client.get(
        "/assets",
        params={
            "q": "sunset",
            "search_mode": "captions",
            "sort_by": "aesthetic:laion_v2:aesthetic",
        },
    )
    assert r_cap.status_code == 200
    assert _shown_ids(r_cap.text) == [ids["mountain.jpg"], ids["beach.jpg"]]
    assert "<mark>sunset</mark>" in r_cap.text

    # Metadata regex composed with Favorites only.
    r_meta = client.get(
        "/assets",
        params={
            "q": r"Sony\s+A7",
            "search_mode": "text",
            "search_fields": "metadata",
            "favorited": "1",
        },
    )
    assert r_meta.status_code == 200
    assert _shown_ids(r_meta.text) == [ids["beach.jpg"]]
    assert "<mark>Sony A7</mark>" in r_meta.text

    # Filename mode (both normal and inverted, legacy search_mode=filename + search_invert=1).
    r_fn = client.get("/assets", params={"q": "^beach", "search_mode": "filename"})
    assert set(_shown_ids(r_fn.text)) == {ids["beach.jpg"], ids["beach_note.jpg"]}
    r_fn_inv = client.get(
        "/assets", params={"q": "^beach", "search_mode": "filename", "search_invert": "1"}
    )
    assert set(_shown_ids(r_fn_inv.text)) == {ids["mountain.jpg"], ids["invoice.jpg"]}

    # Invalid regex in Text mode is reported cleanly without failing.
    r_bad = client.get("/assets", params={"q": "[unclosed", "search_mode": "text"})
    assert r_bad.status_code == 200
    assert "Not a valid regex" in r_bad.text
    assert len(_shown_ids(r_bad.text)) == 4
    conn.close()


def test_empty_ocr_and_caption_indexes_link_to_jobs(tmp_path: Path) -> None:
    photos, db_root, conn, _ids = _make_library(tmp_path)
    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    r_ocr = client.get(
        "/assets", params={"q": "menu", "search_mode": "text", "search_fields": "ocr"}
    )
    assert r_ocr.status_code == 200
    assert "/jobs#card-ocr" in r_ocr.text

    r_cap = client.get(
        "/assets", params={"q": "sunset", "search_mode": "text", "search_fields": "captions"}
    )
    assert r_cap.status_code == 200
    assert "/jobs#card-caption" in r_cap.text

    r_jobs = client.get("/jobs")
    assert r_jobs.status_code == 200
    assert 'id="card-ocr"' in r_jobs.text
    assert 'id="card-caption"' in r_jobs.text
    assert 'href="/search"' not in r_jobs.text
    conn.close()


def test_text_search_deduplicates_after_applying_filters(tmp_path: Path) -> None:
    """A non-matching earlier duplicate copy must not hide a matching later copy."""
    photos, db_root, conn, ids = _make_library(tmp_path)
    # Give beach.jpg (id=1, non-matching filename 'beach.jpg', favorited=1) and a new copy
    # 'special_copy.jpg' (higher id, favorited=1) the exact same sha256 hash.
    shared_hash = "deadbeef" * 8
    conn.execute(
        "UPDATE assets SET sha256 = ?, favorited = 0 WHERE id = ?", (shared_hash, ids["beach.jpg"])
    )
    cur = conn.execute(
        "INSERT INTO assets (relpath, filename, ext, size_bytes, mime, sha256, favorited, indexed_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "Work/special_copy.jpg",
            "special_copy.jpg",
            ".jpg",
            1234,
            "image/jpeg",
            shared_hash,
            1,
            int(time.time()),
        ),
    )
    copy_id = int(cur.lastrowid or 0)
    conn.commit()

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    # Searching for "special_copy" with dedupe=1 (default) must find copy_id!
    r = client.get(
        "/assets",
        params={"q": "special_copy", "search_mode": "text", "search_fields": "filename"},
    )
    assert r.status_code == 200
    assert _shown_ids(r.text) == [copy_id]

    # Searching with favorited=1 (only copy_id is favorited) must also find copy_id!
    r_fav = client.get(
        "/assets",
        params={
            "q": "special_copy|beach",
            "search_mode": "text",
            "search_fields": "filename",
            "favorited": "1",
        },
    )
    assert r_fav.status_code == 200
    assert _shown_ids(r_fav.text) == [ids["beach_note.jpg"], copy_id]

    # When BOTH copies match the active filters, dedupe collapses them to the lowest matching id.
    r_both = client.get(
        "/assets",
        params={
            "q": "special_copy|beach\\.jpg",
            "search_mode": "text",
            "search_fields": "filename",
        },
    )
    assert r_both.status_code == 200
    assert _shown_ids(r_both.text) == [ids["beach.jpg"]]
    conn.close()
