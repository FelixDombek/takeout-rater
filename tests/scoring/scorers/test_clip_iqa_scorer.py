"""Tests for the CLIPIQAScorer adapter."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from takeout_rater.scoring.scorers.clip_iqa import CLIPIQAScorer


def _make_mock_scorer(good_prob: float = 0.75) -> CLIPIQAScorer:
    """Return a CLIPIQAScorer with a fully mocked CLIP backbone."""
    import torch

    scorer = CLIPIQAScorer.create()
    dim = 16

    fake_clip = MagicMock()

    def fake_encode_image(tensor):  # type: ignore[no-untyped-def]
        emb = torch.zeros(tensor.shape[0], dim)
        emb[:, 0] = 1.0
        return emb

    fake_clip.encode_image.side_effect = fake_encode_image

    bad_prob = 1.0 - good_prob
    logit_good = (torch.log(torch.tensor(good_prob)) - torch.log(torch.tensor(bad_prob))).item()
    text_features = torch.zeros(2, dim)
    text_features[0, 0] = logit_good

    scorer._clip_model = fake_clip
    scorer._preprocess = lambda _img: torch.zeros(3, 224, 224)
    scorer._text_features = text_features
    scorer._logit_scale = torch.tensor(1.0)
    scorer._device = torch.device("cpu")
    return scorer


def test_score_batch_score_one_and_missing_file(tmp_path: Path) -> None:
    from PIL import Image

    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (32, 32), color=(i * 80, 100, 200)).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer(good_prob=0.75)
    results = scorer.score_batch(paths)
    assert len(results) == 3
    assert all(r["clip_quality"] == pytest.approx(0.75, abs=1e-5) for r in results)

    assert scorer.score_one(paths[0])["clip_quality"] == pytest.approx(0.75, abs=1e-5)
    assert scorer.score_batch([tmp_path / "does_not_exist.jpg"]) == [
        {"clip_quality": pytest.approx(0.0)}
    ]


def test_score_clip_embeddings_matches_image_path(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    assert CLIPIQAScorer.consumes_clip_embeddings is True

    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(img_path, "JPEG")
    scorer = _make_mock_scorer(good_prob=0.8)

    from_image = scorer.score_batch([img_path])[0]["clip_quality"]
    emb = np.zeros((2, 16), dtype=np.float32)
    emb[:, 0] = 1.0
    from_embedding = scorer.score_clip_embeddings(emb)

    assert from_image == pytest.approx(0.8, abs=1e-5)
    assert [r["clip_quality"] for r in from_embedding] == [pytest.approx(from_image, abs=1e-6)] * 2
    scorer._clip_model.encode_image.assert_called_once()


def test_siglip2_variant_metadata_and_stored_embeddings(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    from takeout_rater.db.connection import open_library_db
    from takeout_rater.db.queries import (
        bulk_upsert_image_embeddings,
        get_asset_scores,
        upsert_asset,
    )
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id
    from takeout_rater.scoring.pipeline import run_scorer

    spec = CLIPIQAScorer.spec()
    assert "siglip2_so400m" in [v.variant_id for v in spec.variants]
    assert CLIPIQAScorer.gpu_memory_share_key("siglip2_so400m") == "siglip2-so400m"

    scorer = CLIPIQAScorer(variant_id="siglip2_so400m")
    assert scorer.embedding_model_key() == SIGLIP2_MODEL_KEY
    assert scorer.embedding_dim() == 1152

    dim = 1152
    good_vec = torch.zeros(dim, dtype=torch.float32)
    good_vec[0] = 1.0
    bad_vec = torch.zeros(dim, dtype=torch.float32)
    bad_vec[1] = 1.0
    scorer._clip_model = MagicMock()
    scorer._device = torch.device("cpu")
    scorer._input_dtype = torch.float32
    scorer._text_features = torch.stack([good_vec, bad_vec], dim=0)
    scorer._logit_scale = torch.tensor(math.log(0.75 / 0.25), dtype=torch.float32)

    conn = open_library_db(tmp_path)
    try:
        aid = upsert_asset(
            conn,
            {
                "relpath": "Photos/a.jpg",
                "filename": "a.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "sha256": "a" * 64,
            },
        )
        thumbs_dir = tmp_path / "thumbs"
        thumb = thumb_path_for_id(thumbs_dir, aid)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32)).save(thumb, "JPEG")

        vec = np.zeros(dim, dtype="<f4")
        vec[0] = 1.0
        bulk_upsert_image_embeddings(conn, SIGLIP2_MODEL_KEY, [(aid, vec.tobytes())])

        scored = run_scorer(conn, scorer, thumbs_dir)
        assert scored == 1
        scores = get_asset_scores(conn, aid)
        assert len(scores) == 1
        assert scores[0]["scorer_id"] == "clip_iqa"
        assert scores[0]["variant_id"] == "siglip2_so400m"
        assert scores[0]["metric_key"] == "clip_quality"
        assert scores[0]["value"] == pytest.approx(0.75, abs=1e-4)
        scorer._clip_model.encode_image.assert_not_called()
    finally:
        conn.close()
