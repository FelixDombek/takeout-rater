"""Tests for the unified browse + search experience on /assets."""

from __future__ import annotations

import re
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    upsert_asset,
    upsert_asset_captions,
    upsert_asset_metadata,
    upsert_asset_scores,
    upsert_ocr_texts,
)
from takeout_rater.ui.app import create_app


def _shown_ids(html: str) -> list[int]:
    return [int(m) for m in re.findall(r'data-lb-id="(\d+)"', html)]


def _make_library(tmp_path: Path):
    photos = tmp_path / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)

    specs = [
        ("Trip/beach.jpg", 1_700_000_100, 1, 8.5),
        ("Trip/mountain.jpg", 1_700_000_200, 0, 9.2),
        ("Work/invoice.jpg", 1_700_000_300, 0, 4.1),
        ("Work/beach_note.jpg", 1_700_000_400, 1, 6.0),
    ]
    ids: dict[str, int] = {}
    now = int(time.time())
    for i, (rel, ts, fav, score) in enumerate(specs, start=1):
        fname = Path(rel).name
        aid = upsert_asset(
            conn,
            {
                "relpath": rel,
                "filename": fname,
                "ext": ".jpg",
                "size_bytes": 1000 + i,
                "mime": "image/jpeg",
                "sha256": f"{i:064x}",
                "taken_at": ts,
                "favorited": fav,
                "indexed_at": now,
            },
        )
        ids[fname] = aid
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


def test_composable_visual_search_filters_sorting_and_range(tmp_path: Path) -> None:
    photos, db_root, conn, ids = _make_library(tmp_path)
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

    client = TestClient(create_app(photos, conn, db_root=db_root))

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
        assert _shown_ids(r_trip.text) == [ids["beach.jpg"]]

        # 3) Compose with Favorites only.
        r_fav = client.get(
            "/assets", params={"q": "beach", "search_mode": "visual", "favorited": "1"}
        )
        assert _shown_ids(r_fav.text) == [ids["beach.jpg"], ids["beach_note.jpg"]]

        # 4) Explicit score sort + top_k re-orders top K visual matches by aesthetic score.
        r_score2 = client.get(
            "/assets",
            params={
                "q": "beach",
                "search_mode": "visual",
                "sort_by": "aesthetic:laion_v2:aesthetic",
                "top_k": "2",
            },
        )
        assert _shown_ids(r_score2.text) == [ids["beach.jpg"], ids["beach_note.jpg"]]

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

        # 6) Shift-click range selection & infinite scroll partial work over visual results.
        r_range = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "range_start": 1, "range_end": 2},
        )
        assert r_range.json() == {"asset_ids": [ids["beach_note.jpg"], ids["mountain.jpg"]]}

        r_partial = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "partial": "1", "page": "1"},
        )
        assert _shown_ids(r_partial.text) == [
            ids["beach.jpg"],
            ids["beach_note.jpg"],
            ids["mountain.jpg"],
            ids["invoice.jpg"],
        ]

        # 7) Global invert on Visual search: hides matches >= min_sim, or reverses order.
        r_vis_inv_cut = client.get(
            "/assets",
            params={"q": "beach", "search_mode": "visual", "min_sim": "0.6", "search_invert": "1"},
        )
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


def test_composable_text_search_fields_invert_sorting_and_snippets(tmp_path: Path) -> None:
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

    client = TestClient(create_app(photos, conn, db_root=db_root))

    # All-text regex matches across all 4 sources.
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
    assert _shown_ids(r_all_inv.text) == [ids["invoice.jpg"]]

    # Custom subset of text fields (OCR + Captions only) with regex and invert.
    r_subset = client.get(
        "/assets",
        params={"q": r"#\d+|alpine", "search_mode": "text", "search_fields": "ocr,captions"},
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

    # OCR composed with folder filter + inverted OCR includes photos without OCR rows.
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
    assert _shown_ids(r_ocr.text) == [ids["beach_note.jpg"]]
    assert "<mark>Beach resort</mark>" in r_ocr.text

    r_ocr_inv = client.get(
        "/assets",
        params={
            "q": "invoice",
            "search_mode": "text",
            "search_fields": "ocr",
            "search_invert": "1",
        },
    )
    assert set(_shown_ids(r_ocr_inv.text)) == {ids["beach.jpg"], ids["mountain.jpg"]}

    # Captions composed with explicit aesthetic sort.
    r_cap = client.get(
        "/assets",
        params={
            "q": "sunset",
            "search_mode": "text",
            "search_fields": "captions",
            "sort_by": "aesthetic:laion_v2:aesthetic",
        },
    )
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
    assert _shown_ids(r_meta.text) == [ids["beach.jpg"]]
    assert "<mark>Sony A7</mark>" in r_meta.text

    # Filename mode (normal and inverted) + invalid regex reported cleanly.
    r_fn = client.get(
        "/assets", params={"q": "^beach", "search_mode": "text", "search_fields": "filename"}
    )
    assert set(_shown_ids(r_fn.text)) == {ids["beach.jpg"], ids["beach_note.jpg"]}
    r_fn_inv = client.get(
        "/assets",
        params={
            "q": "^beach",
            "search_mode": "text",
            "search_fields": "filename",
            "search_invert": "1",
        },
    )
    assert set(_shown_ids(r_fn_inv.text)) == {ids["mountain.jpg"], ids["invoice.jpg"]}

    r_bad = client.get("/assets", params={"q": "[unclosed", "search_mode": "text"})
    assert r_bad.status_code == 200
    assert "Not a valid regex" in r_bad.text
    assert len(_shown_ids(r_bad.text)) == 4
    conn.close()


def test_empty_ocr_and_caption_indexes_link_to_jobs(tmp_path: Path) -> None:
    photos, db_root, conn, _ids = _make_library(tmp_path)
    client = TestClient(create_app(photos, conn, db_root=db_root))

    r_ocr = client.get(
        "/assets", params={"q": "menu", "search_mode": "text", "search_fields": "ocr"}
    )
    assert "/jobs#card-ocr" in r_ocr.text

    r_cap = client.get(
        "/assets", params={"q": "sunset", "search_mode": "text", "search_fields": "captions"}
    )
    assert "/jobs#card-caption" in r_cap.text
    conn.close()


def test_text_search_deduplicates_after_applying_filters(tmp_path: Path) -> None:
    """A non-matching earlier duplicate copy must not hide a matching later copy."""
    photos, db_root, conn, ids = _make_library(tmp_path)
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

    client = TestClient(create_app(photos, conn, db_root=db_root))

    r = client.get(
        "/assets",
        params={"q": "special_copy", "search_mode": "text", "search_fields": "filename"},
    )
    assert _shown_ids(r.text) == [copy_id]

    r_fav = client.get(
        "/assets",
        params={
            "q": "special_copy|beach",
            "search_mode": "text",
            "search_fields": "filename",
            "favorited": "1",
        },
    )
    assert _shown_ids(r_fav.text) == [ids["beach_note.jpg"], copy_id]

    r_both = client.get(
        "/assets",
        params={
            "q": r"special_copy|beach\.jpg",
            "search_mode": "text",
            "search_fields": "filename",
        },
    )
    assert _shown_ids(r_both.text) == [ids["beach.jpg"]]
    conn.close()
