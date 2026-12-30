"""Unit and API tests for SigLIP 2 Similar Photos, Tag Cloud, and Embedding Viewer."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from takeout_rater.clustering.similarity import find_similar_by_asset, find_similar_by_embedding
from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    bulk_upsert_image_embeddings,
    upsert_asset,
)
from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY
from takeout_rater.ui.app import create_app


def _unit_vec(dim: int, idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype="<f4")
    v[idx] = 1.0
    return v


def _seed_assets(lib_root: Path) -> tuple[sqlite3.Connection, list[int]]:
    conn = open_library_db(lib_root)
    aids = []
    for i in range(3):
        aid = upsert_asset(
            conn,
            {
                "relpath": f"Photos/img{i}.jpg",
                "filename": f"img{i}.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "sha256": f"{i + 1:064x}",
                "taken_at": 1_700_000_000 + i * 60,
            },
        )
        aids.append(aid)

    # CLIP (768-d): 0 and 2 are close, 1 is orthogonal
    c0 = _unit_vec(768, 0)
    c1 = _unit_vec(768, 1)
    c2 = (0.95 * _unit_vec(768, 0) + 0.3122499 * _unit_vec(768, 2)).astype("<f4")
    bulk_upsert_clip_embeddings(
        conn,
        [(aids[0], c0.tobytes()), (aids[1], c1.tobytes()), (aids[2], c2.tobytes())],
    )

    # SigLIP 2 (1152-d): 0 and 1 are close, 2 is orthogonal
    s0 = _unit_vec(1152, 0)
    s1 = (0.95 * _unit_vec(1152, 0) + 0.3122499 * _unit_vec(1152, 1)).astype("<f4")
    s2 = _unit_vec(1152, 2)
    bulk_upsert_image_embeddings(
        conn,
        SIGLIP2_MODEL_KEY,
        [(aids[0], s0.tobytes()), (aids[1], s1.tobytes()), (aids[2], s2.tobytes())],
    )
    return conn, aids


class TestSiglip2Similarity:
    def test_find_similar_by_asset_siglip2(self, tmp_path: Path) -> None:
        conn, aids = _seed_assets(tmp_path)
        try:
            clip_res = find_similar_by_asset(conn, aids[0], method="clip", threshold=0.85)
            assert [r["asset_id"] for r in clip_res] == [aids[2]]

            s2_res = find_similar_by_asset(conn, aids[0], method="siglip2", threshold=0.80)
            assert [r["asset_id"] for r in s2_res] == [aids[1]]
            assert s2_res[0]["score"] == pytest.approx(0.95, abs=1e-3)
        finally:
            conn.close()

    def test_find_similar_by_embedding_siglip2(self, tmp_path: Path) -> None:
        conn, aids = _seed_assets(tmp_path)
        try:
            query_blob = _unit_vec(1152, 0).tobytes()
            res = find_similar_by_embedding(
                conn,
                query_blob,
                threshold=0.80,
                model_key=SIGLIP2_MODEL_KEY,
            )
            assert [r["asset_id"] for r in res] == [aids[0], aids[1]]
        finally:
            conn.close()

    def test_similar_api_and_search_by_image_siglip2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        conn, aids = _seed_assets(tmp_path)
        try:
            app = create_app(tmp_path, conn, db_root=tmp_path)
            client = TestClient(app)

            resp = client.get(f"/api/assets/{aids[0]}/similar?method=siglip2&threshold=0.80")
            assert resp.status_code == 200
            data = resp.json()
            assert data["method"] == "siglip2"
            assert data["metric"] == "cosine"
            assert [r["asset_id"] for r in data["results"]] == [aids[1]]

            # Reverse image search with method=siglip2
            monkeypatch.setattr(
                "takeout_rater.embeddings.search_backbones.encode_images",
                lambda _key, imgs: np.stack([_unit_vec(1152, 0) for _ in imgs]),
            )
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="JPEG")
            resp2 = client.post(
                "/api/search-by-image?method=siglip2&threshold=0.80",
                files={"file": ("query.jpg", buf.getvalue(), "image/jpeg")},
            )
            assert resp2.status_code == 200
            data2 = resp2.json()
            assert data2["method"] == "siglip2"
            assert [r["asset_id"] for r in data2["results"]] == [aids[0], aids[1]]
        finally:
            conn.close()


class TestSiglip2TagCloudAndEmbedding:
    def test_clip_words_and_embedding_switch_between_siglip2_and_clip(self, tmp_path: Path) -> None:
        conn, aids = _seed_assets(tmp_path)
        try:
            app = create_app(tmp_path, conn, db_root=tmp_path)

            # Seed both vocab caches so no model weights are loaded
            from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

            clip_vocab = np.stack([_unit_vec(768, 0), _unit_vec(768, 1)])
            s2_vocab = np.stack([_unit_vec(1152, 0), _unit_vec(1152, 1)])
            app.state.vocab_matrices = {
                ("small", CLIP_L14_MODEL_KEY): (clip_vocab, ["clip-match", "clip-other"]),
                ("small", SIGLIP2_MODEL_KEY): (s2_vocab, ["siglip2-match", "siglip2-other"]),
            }

            client = TestClient(app)

            # Auto prefers SigLIP 2 when stored
            r_auto = client.get(f"/api/assets/{aids[0]}/clip-words?top_k=5")
            assert r_auto.status_code == 200
            d_auto = r_auto.json()
            assert d_auto["model"] == "siglip2"
            assert set(d_auto["available_models"]) == {"siglip2", "clip"}
            assert d_auto["words"][0]["word"] == "siglip2-match"

            # Explicit CLIP returns CLIP tags
            r_clip = client.get(f"/api/assets/{aids[0]}/clip-words?top_k=5&model=clip")
            assert r_clip.status_code == 200
            d_clip = r_clip.json()
            assert d_clip["model"] == "clip"
            assert d_clip["words"][0]["word"] == "clip-match"

            # Embedding endpoint returns 1152-d for auto/siglip2 and 768-d for clip
            e_s2 = client.get(f"/api/assets/{aids[0]}/clip-embedding").json()
            assert e_s2["model"] == "siglip2"
            assert e_s2["dim"] == 1152
            assert len(e_s2["values"]) == 1152

            e_clip = client.get(f"/api/assets/{aids[0]}/clip-embedding?model=clip").json()
            assert e_clip["model"] == "clip"
            assert e_clip["dim"] == 768
            assert len(e_clip["values"]) == 768

            # Adding a custom tag invalidates both CLIP and SigLIP 2 user-tag caches
            app.state.clip_user_tags_matrix = (frozenset(), clip_vocab, [])
            app.state.siglip2_user_tags_matrix = (frozenset(), s2_vocab, [])
            add_r = client.post("/api/clip/tags", json={"term": "sonnenuntergang"})
            assert add_r.status_code == 201
            assert app.state.clip_user_tags_matrix is None
            assert app.state.siglip2_user_tags_matrix is None
        finally:
            conn.close()
