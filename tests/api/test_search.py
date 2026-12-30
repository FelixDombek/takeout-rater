"""Tests for CLIP embeddings, user tags API, /semantics page, and CLIP backbone."""

from __future__ import annotations

import struct
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_clip_embeddings,
    count_clip_embeddings,
    delete_clip_user_tag,
    insert_clip_user_tag,
    list_asset_ids_without_embedding,
    list_clip_user_tags,
    load_all_clip_embeddings,
    upsert_clip_embedding,
)
from takeout_rater.ui.app import create_app

_DIM = 768


def _make_embedding(seed: int = 0) -> bytes:
    rng = np.random.RandomState(seed)
    vec = rng.randn(_DIM).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return struct.pack(f"{_DIM}f", *vec)


def _insert_asset(conn, relpath: str = "photo.jpg") -> int:
    cur = conn.execute(
        "INSERT INTO assets (relpath, filename, ext, indexed_at) VALUES (?, ?, ?, ?)",
        (relpath, relpath, ".jpg", int(time.time())),
    )
    conn.commit()
    return cur.lastrowid


@pytest.fixture()
def db_conn(tmp_path: Path):
    conn = open_library_db(tmp_path)
    yield conn
    conn.close()


@pytest.fixture()
def client_with_db(tmp_path: Path) -> TestClient:
    conn = open_library_db(tmp_path)
    app = create_app(tmp_path, conn, db_root=tmp_path)
    return TestClient(app, follow_redirects=False)


def test_clip_embedding_queries_crud_and_ordering(db_conn) -> None:
    assert count_clip_embeddings(db_conn) == 0
    a1 = _insert_asset(db_conn, "a.jpg")
    a2 = _insert_asset(db_conn, "b.jpg")
    b1, b2, b3 = _make_embedding(1), _make_embedding(2), _make_embedding(3)

    upsert_clip_embedding(db_conn, a1, b1)
    db_conn.commit()
    assert count_clip_embeddings(db_conn) == 1
    assert list_asset_ids_without_embedding(db_conn) == [a2]

    # Overwrite + bulk upsert
    bulk_upsert_clip_embeddings(db_conn, [(a2, b2), (a1, b3)])
    assert count_clip_embeddings(db_conn) == 2
    assert list_asset_ids_without_embedding(db_conn) == []
    loaded = load_all_clip_embeddings(db_conn)
    assert loaded == [(a1, b3), (a2, b2)]


def test_clip_user_tag_queries_and_api(client_with_db: TestClient, db_conn) -> None:
    # DB-level CRUD
    assert list_clip_user_tags(db_conn) == []
    assert insert_clip_user_tag(db_conn, "beach sunset") is True
    assert insert_clip_user_tag(db_conn, "beach sunset") is False
    assert list_clip_user_tags(db_conn) == ["beach sunset"]
    assert delete_clip_user_tag(db_conn, "beach sunset") is True
    assert delete_clip_user_tag(db_conn, "missing") is False

    # HTTP API
    assert client_with_db.get("/api/clip/tags").json() == {"tags": []}
    assert client_with_db.post("/api/clip/tags", json={"term": "  "}).status_code == 400
    r_add = client_with_db.post("/api/clip/tags", json={"term": "golden retriever"})
    assert r_add.status_code == 201
    assert "golden retriever" in r_add.json()["tags"]
    assert (
        client_with_db.post("/api/clip/tags", json={"term": "golden retriever"}).status_code == 409
    )
    assert client_with_db.delete("/api/clip/tags/golden retriever").status_code == 200
    assert client_with_db.delete("/api/clip/tags/golden retriever").status_code == 404


def test_semantics_page_loads_and_redirects_without_db(client_with_db: TestClient) -> None:
    resp = client_with_db.get("/semantics")
    assert resp.status_code == 200
    assert b"Custom Tag Terms" in resp.content
    assert b'id="viz-method"' in resp.content

    no_db = TestClient(create_app(None, None), follow_redirects=False)
    assert no_db.get("/semantics").status_code in (302, 307)


def test_clip_backbone_fast_preprocess_and_quick_gelu(monkeypatch: pytest.MonkeyPatch) -> None:
    import open_clip
    import torch
    from PIL import Image

    import takeout_rater.scoring.scorers.clip_backbone as backbone

    tensor = backbone.preprocess_clip_image_fast(Image.new("RGB", (512, 320), color=(96, 128, 160)))
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    create_calls: list[dict] = []

    def fake_create(model_name, pretrained=None, **kwargs):
        create_calls.append({"model_name": model_name, "pretrained": pretrained, **kwargs})
        return MagicMock(), None, MagicMock()

    monkeypatch.setattr(backbone, "_clip_model", None)
    monkeypatch.setattr(backbone, "_preprocess", None)
    monkeypatch.setattr(backbone, "_tokenizer", None)
    monkeypatch.setattr(backbone, "_device", None)
    monkeypatch.setattr(open_clip, "create_model_and_transforms", fake_create)
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda _name: MagicMock())

    backbone.get_clip_model()
    assert len(create_calls) == 1
    assert create_calls[0].get("force_quick_gelu") is True
