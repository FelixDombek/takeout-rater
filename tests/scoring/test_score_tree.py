"""Tests for the collapsible detail-sidebar score tree builder and template rendering."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import upsert_asset, upsert_asset_scores
from takeout_rater.scoring.score_tree import build_score_tree
from takeout_rater.ui.app import create_app


def _row(scorer_id: str, variant_id: str, metric_key: str, value: float) -> dict[str, object]:
    return {
        "scorer_id": scorer_id,
        "variant_id": variant_id,
        "metric_key": metric_key,
        "value": value,
    }


def test_build_score_tree_grouping_flattening_and_summaries() -> None:
    scores = [
        # Single-variant / single-metric -> leaf directly under Aesthetics
        _row("aesthetic", "laion_v2", "aesthetic", 7.5),
        # Multi-variant / single-metric with 2 variants scored -> Scorer -> Variant leaves
        _row("pyiqa", "musiq", "iqa_quality", 0.82),
        _row("pyiqa", "niqe", "iqa_quality", 0.45),
        # Single-variant / multi-metric -> Scorer -> Metric leaves (skipping 'default')
        _row("simple", "default", "sharpness", 80.0),
        _row("simple", "default", "noise", 10.0),
        # 1-scorer category (Safety) -> flattens NSFW wrapper to variant nodes directly
        _row("nsfw", "freepik_eva02", "nsfw", 0.72),
        _row("nsfw", "freepik_eva02", "nsfw_high", 0.65),
        _row("nsfw", "marqo_384", "nsfw", 0.12),
        # Style Classifier summary picks highest class
        _row("cafe_style", "cafeai_v1", "real_life", 0.94),
        _row("cafe_style", "cafeai_v1", "anime", 0.04),
        # Face Quality summary prefers face_quality over face_count
        _row("face_quality", "buffalo_l", "face_count", 2.0),
        _row("face_quality", "buffalo_l", "face_quality", 0.88),
        # Library multi-variant prefers siglip2 in collapsed summary
        _row("personal_taste", "clip_l14", "taste", 0.40),
        _row("personal_taste", "clip_l14", "taste_z", -0.20),
        _row("personal_taste", "siglip2", "taste", 0.85),
        _row("personal_taste", "siglip2", "taste_z", 1.50),
        # Unknown/legacy scorer falls into Other
        _row("legacy_custom", "v1", "score", 42.0),
    ]

    tree = build_score_tree(scores)
    assert tree["has_scores"] is True
    assert tree["total_metrics"] == len(scores)

    cats = {c["key"]: c for c in tree["categories"]}
    assert list(cats) == [
        "cat:aesthetics",
        "cat:technical",
        "cat:safety",
        "cat:style_faces",
        "cat:library",
        "cat:other",
    ]
    # All top-level scored categories default to open
    assert all(c["default_open"] is True for c in tree["categories"])

    # Aesthetics: single-variant single-metric flattened to a leaf
    aes_children = cats["cat:aesthetics"]["children"]
    assert len(aes_children) == 1
    assert aes_children[0]["label"] == "Aesthetic Score"
    assert aes_children[0]["children"] == []
    assert aes_children[0]["value_text"] == "7.50"
    assert aes_children[0]["bar_pct"] == 75.0
    assert aes_children[0]["bar_tone"] == "good"
    assert "aesthetic:laion_v2:aesthetic" in aes_children[0]["tooltip"]

    # Technical: simple flattened past 'default'; pyiqa has 2 variant leaves
    tech_by_key = {n["key"]: n for n in cats["cat:technical"]["children"]}
    simple_node = tech_by_key["scorer:simple"]
    assert simple_node["default_open"] is False
    assert simple_node["summary_text"] == "80.00"
    assert [m["label"] for m in simple_node["children"]] == ["Blur/Sharpness", "Noise Level"]
    # Lower noise is better -> 10/100 noise has 90% goodness -> good tone
    assert simple_node["children"][1]["bar_tone"] == "good"

    pyiqa_node = tech_by_key["scorer:pyiqa"]
    assert pyiqa_node["default_open"] is False
    assert len(pyiqa_node["children"]) == 2
    assert all(v["children"] == [] for v in pyiqa_node["children"])

    # Safety: flattened past NSFW Detector directly to Freepik branch + Marqo leaf
    safety = cats["cat:safety"]
    assert safety["summary_text"] == "0.72"
    assert safety["summary_tone"] == "warn"
    safety_labels = [n["label"] for n in safety["children"]]
    assert safety_labels == ["Freepik EVA-02 (448px)", "Marqo ViT-Tiny (384px)"]
    assert len(safety["children"][0]["children"]) == 2
    assert safety["children"][1]["children"] == []

    # Style & Faces summaries
    sf_by_key = {n["key"]: n for n in cats["cat:style_faces"]["children"]}
    assert sf_by_key["scorer:cafe_style"]["summary_text"] == "Photo 0.94"
    assert sf_by_key["scorer:cafe_style"]["summary_tone"] == "neutral"
    assert sf_by_key["scorer:face_quality"]["summary_text"] == "0.88"

    # Personal taste prefers siglip2 summary
    pt = cats["cat:library"]["children"][0]
    assert pt["summary_text"] == "0.85"
    assert len(pt["children"]) == 2

    # Unscored section exists, defaults collapsed, lists unscored scorers + missing variants
    unscored = tree["unscored"]
    assert unscored is not None
    assert unscored["key"] == "cat:unscored"
    assert unscored["default_open"] is False
    unscored_keys = {u["key"] for u in unscored["children"]}
    assert "unscored:brisque" in unscored_keys
    assert "unscored:nsfw:nudenet_640m" in unscored_keys
    assert "unscored:pyiqa:topiq_nr" in unscored_keys
    assert "unscored:simple" not in unscored_keys
    assert "unscored:aesthetic" not in unscored_keys


def test_build_score_tree_flattens_single_scored_variant_of_multi_variant_scorer() -> None:
    scores = [
        _row("pyiqa", "musiq", "iqa_quality", 0.77),
        _row("personal_taste", "siglip2", "taste", 0.61),
        _row("personal_taste", "siglip2", "taste_z", 0.42),
    ]
    tree = build_score_tree(scores)
    cats = {c["key"]: c for c in tree["categories"]}

    # Single scored variant with 1 metric -> single qualified leaf
    pyiqa_leaf = cats["cat:technical"]["children"][0]
    assert pyiqa_leaf["children"] == []
    assert "MUSIQ" in pyiqa_leaf["label"]
    assert pyiqa_leaf["value_text"] == "0.77"

    # Single scored variant with 2 metrics -> promoted directly under scorer node
    pt_node = cats["cat:library"]["children"][0]
    assert pt_node["key"] == "scorer:personal_taste"
    assert "SigLIP 2" in pt_node["label"]
    assert len(pt_node["children"]) == 2


def test_detail_sidebar_renders_score_tree_and_empty_state(tmp_path: Path) -> None:
    conn = open_library_db(tmp_path)
    try:
        now = int(time.time())
        aid_scored = upsert_asset(
            conn,
            {
                "relpath": "a/scored.jpg",
                "filename": "scored.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "sha256": "1" * 64,
                "indexed_at": now,
            },
        )
        aid_empty = upsert_asset(
            conn,
            {
                "relpath": "a/empty.jpg",
                "filename": "empty.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "sha256": "2" * 64,
                "indexed_at": now,
            },
        )
        upsert_asset_scores(
            conn,
            "simple",
            "default",
            [(aid_scored, "sharpness", 72.5), (aid_scored, "noise", 8.0)],
        )
        upsert_asset_scores(conn, "aesthetic", "laion_v2", [(aid_scored, "aesthetic", 6.9)])
        conn.commit()

        client = TestClient(create_app(tmp_path, conn, db_root=tmp_path))

        for url in (f"/assets/{aid_scored}", f"/assets/{aid_scored}?partial=1"):
            resp = client.get(url)
            assert resp.status_code == 200
            html = resp.text
            assert "data-score-tree" in html
            assert 'data-st-action="expand-all"' in html
            assert 'data-st-action="collapse-all"' in html
            assert 'data-node-key="cat:aesthetics"' in html
            assert 'data-node-key="cat:technical"' in html
            assert 'data-node-key="scorer:simple"' in html
            assert 'data-node-key="cat:unscored"' in html
            assert "Aesthetic Score" in html
            assert "6.90" in html
            assert "Blur/Sharpness" in html
            assert "72.50" in html
            assert "st-bar-fill" in html
            assert "aesthetic:laion_v2:aesthetic" in html

        r_empty = client.get(f"/assets/{aid_empty}?partial=1")
        assert r_empty.status_code == 200
        assert "No scores recorded yet." in r_empty.text
        assert 'data-node-key="cat:unscored"' in r_empty.text
    finally:
        conn.close()
