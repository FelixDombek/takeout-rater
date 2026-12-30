"""Tests for the 4-mode tag cloud system (vocab, harvested, WD-EVA02 tagger, caption keywords)."""

from __future__ import annotations

import sqlite3
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from takeout_rater import config
from takeout_rater.db.queries import (
    get_asset_tagger_stats,
    get_asset_tags,
    upsert_asset,
    upsert_asset_captions,
    upsert_asset_metadata,
    upsert_asset_tags,
)
from takeout_rater.db.schema import migrate
from takeout_rater.indexing.metadata import serialize_pnginfo
from takeout_rater.tagging.harvest import extract_photo_keywords, harvest_library_terms
from takeout_rater.tagging.vocabularies import (
    _parse_openimages_csv_bytes,
    _parse_ram_bytes,
    get_vocab_matrix,
)
from takeout_rater.tagging.wd_tagger import WD_TAGGER_MODEL_ID
from takeout_rater.ui.app import create_app


def _make_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _add_asset(conn: sqlite3.Connection, relpath: str = "AI/knight.png") -> int:
    return upsert_asset(
        conn,
        {
            "relpath": relpath,
            "filename": Path(relpath).name,
            "ext": Path(relpath).suffix.lower(),
            "size_bytes": 1024,
            "mime": "image/png",
            "indexed_at": int(time.time()),
        },
    )


def test_tag_cloud_config_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.json")
    assert config.get_tag_cloud_settings() == {
        "mode": "vocab",
        "vocab": "small",
        "tagger_threshold": 0.35,
    }
    updated = config.set_tag_cloud_settings(mode="vocab", vocab="ram", tagger_threshold=0.45)
    assert updated == {"mode": "vocab", "vocab": "ram", "tagger_threshold": 0.45}
    assert config.get_tag_cloud_settings() == updated

    with pytest.raises(ValueError):
        config.set_tag_cloud_settings(mode="bogus")
    with pytest.raises(ValueError):
        config.set_tag_cloud_settings(vocab="bogus")


def test_vocab_parsers_and_disk_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.json")

    ram_terms = _parse_ram_bytes(b"knight\narmor\nKnight\n  sword  \n\n")
    assert ram_terms == ["knight", "armor", "sword"]

    oi_csv = b"LabelName,DisplayName\n/m/01,Armor\n/m/02,Knight\n/m/03,armor\n"
    oi_terms = _parse_openimages_csv_bytes(oi_csv)
    assert oi_terms == ["armor", "knight"]

    # Pre-populate cached ram_terms.txt so no network access is needed.
    vocab_dir = config.get_model_cache_dir("vocab")
    vocab_dir.mkdir(parents=True, exist_ok=True)
    (vocab_dir / "ram_terms.txt").write_text("knight\narmor\nsword\n", encoding="utf-8")

    calls = 0

    def fake_encode(terms: list[str], model_key: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        assert model_key == "clip-vit-l-14"
        return np.eye(len(terms), 4, dtype=np.float32)

    res1 = get_vocab_matrix("ram", "clip-vit-l-14", fake_encode, use_disk_cache=True)
    assert res1 is not None
    assert calls == 1
    assert res1[1] == ["knight", "armor", "sword"]

    # Second load should hit the on-disk .npy cache without re-encoding.
    res2 = get_vocab_matrix("ram", "clip-vit-l-14", fake_encode, use_disk_cache=True)
    assert res2 is not None
    assert calls == 1
    assert res2[0].shape == (3, 4)


def test_harvest_and_caption_keyword_extraction() -> None:
    conn = _make_db()
    for i in range(3):
        aid = _add_asset(conn, f"AI/knight_{i}.png")
        upsert_asset_captions(
            conn,
            [
                (
                    aid,
                    "A young knight wearing silver plate armor holding a red rose in a castle courtyard.",
                    "<CAPTION>",
                    "florence-2-base",
                )
            ],
        )
        upsert_asset_metadata(
            conn,
            aid,
            sidecar_json=None,
            exif_json=None,
            pnginfo_json=serialize_pnginfo(
                [
                    {
                        "key": "parameters",
                        "value": (
                            "masterpiece, best quality, (plate armor:1.2), knight portrait, "
                            "floral engravings, <lora:detail:0.8>\n"
                            "Negative prompt: blurry\n"
                            "Steps: 20, Seed: 42"
                        ),
                    }
                ]
            ),
            search_text="",
        )

    terms, harvested_count = harvest_library_terms(conn, min_doc_freq=2)
    assert harvested_count > 0
    low_terms = {t.lower() for t in terms}
    assert "plate armor" in low_terms or "armor" in low_terms
    assert "knight" in low_terms or "knight portrait" in low_terms
    assert "masterpiece" not in low_terms
    assert "best quality" not in low_terms

    # Single-photo open-vocabulary extraction (Mode 4)
    kws = extract_photo_keywords(
        "A young knight in silver plate armor holding a red rose.",
        [
            {
                "key": "parameters",
                "value": "knight, floral engravings",
                "parsed_params": [{"key": "Prompt", "value": "knight, floral engravings"}],
            }
        ],
        None,
        top_k=20,
    )
    words = {w["word"] for w in kws}
    assert "knight" in words
    assert "floral engravings" in words
    assert any("armor" in w for w in words)


def test_all_four_tag_modes_via_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_CONFIG_FILE", tmp_path / "config.json")

    db_root = tmp_path / "state"
    from takeout_rater.db.connection import open_library_db

    conn = open_library_db(db_root)
    aid = _add_asset(conn, "AI/knight.png")
    vec = [1.0, 0.0, 0.0, 0.0] + [0.0] * 764
    conn.execute(
        "INSERT INTO clip_embeddings (asset_id, embedding, computed_at) VALUES (?, ?, ?)",
        (aid, struct.pack("768f", *vec), int(time.time())),
    )
    upsert_asset_captions(
        conn,
        [
            (
                aid,
                "A knight wearing intricately engraved steel armor in a rose garden.",
                "<CAPTION>",
                "florence-2-base",
            )
        ],
    )
    upsert_asset_tags(
        conn,
        aid,
        WD_TAGGER_MODEL_ID,
        [
            {"word": "armor", "score": 0.94, "category": "general"},
            {"word": "knight", "score": 0.81, "category": "general"},
            {"word": "flower", "score": 0.25, "category": "general"},
        ],
    )
    assert get_asset_tagger_stats(conn, WD_TAGGER_MODEL_ID) == {"total_assets": 1, "tagged": 1}
    assert len(get_asset_tags(conn, aid, WD_TAGGER_MODEL_ID) or []) == 3

    app = create_app(tmp_path, conn, db_root=db_root)
    # Inject a small deterministic mock matrix for embedding vocab tests
    mock_mat = np.zeros((2, 768), dtype=np.float32)
    mock_mat[0, 0] = 1.0
    mock_mat[1, 1] = 1.0
    app.state.vocab_matrices = {("small", "clip-vit-l-14"): (mock_mat, ["castle", "beach"])}

    client = TestClient(app)

    # Semantics page renders Tag Cloud Source settings
    clip_page = client.get("/semantics")
    assert clip_page.status_code == 200
    assert "Tag Cloud Source" in clip_page.text
    assert 'data-vocab-pill="ram"' in clip_page.text
    assert 'data-vocab-pill="openimages"' in clip_page.text

    # Mode 1: Embedding vocabulary (small)
    r_cfg = client.get("/api/clip/tag-settings")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["settings"]["mode"] == "vocab"

    r1 = client.get(f"/api/assets/{aid}/clip-words?model=clip")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["mode"] == "vocab"
    assert d1["words"][0]["word"] == "castle"

    # Mode 3: WD-EVA02 Tagger respects configured threshold
    r_set3 = client.post(
        "/api/clip/tag-settings",
        json={"mode": "tagger", "tagger_threshold": 0.50},
    )
    assert r_set3.status_code == 200
    r3 = client.get(f"/api/assets/{aid}/clip-words?model=clip")
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["mode"] == "tagger"
    assert [w["word"] for w in d3["words"]] == ["armor", "knight"]

    # Mode 4: Caption & prompt keywords
    r_set4 = client.post("/api/clip/tag-settings", json={"mode": "caption"})
    assert r_set4.status_code == 200
    r4 = client.get(f"/api/assets/{aid}/clip-words?model=clip")
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["mode"] == "caption"
    words4 = {w["word"] for w in d4["words"]}
    assert "knight" in words4
    assert any("armor" in w for w in words4)

    # Mode 2: Library-harvested vocabulary (scoped by active db_path + model_key)
    lib_key = str(app.state.db_path)
    app.state.harvested_vocab_matrices = {
        (lib_key, "clip-vit-l-14"): (mock_mat, ["plate armor", "sunset"], 1)
    }
    r_set2 = client.post("/api/clip/tag-settings", json={"mode": "harvested"})
    assert r_set2.status_code == 200
    r2 = client.get(f"/api/assets/{aid}/clip-words?model=clip")
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["mode"] == "harvested"
    assert d2["words"][0]["word"] == "plate armor"

    # Switching to another library invalidates harvested caches
    lib2_root = tmp_path / "state2"
    conn2 = open_library_db(lib2_root)
    conn2.close()
    r_sw = client.post(
        "/api/config/switch-library",
        json={"db_root": str(lib2_root), "photos_root": str(tmp_path)},
    )
    assert r_sw.status_code == 200
    assert app.state.harvested_vocab_matrices == {}
    assert app.state.harvested_term_counts == {}

    conn.close()
