"""Tests for the AestheticScorer adapter (LAION Aesthetic Predictor v2)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from takeout_rater.scoring.scorers import laion
from takeout_rater.scoring.scorers.laion import (
    _EMBEDDING_DIM,
    AestheticScorer,
    _build_mlp,
)


def _make_mock_scorer() -> AestheticScorer:
    """Return an AestheticScorer whose CLIP backbone and MLP are mocked."""
    import torch

    scorer = AestheticScorer.create()

    fake_clip = MagicMock()

    def fake_encode_image(batch):  # type: ignore[no-untyped-def]
        emb = torch.zeros(batch.shape[0], _EMBEDDING_DIM)
        emb[:, 0] = 1.0
        return emb

    fake_clip.encode_image.side_effect = fake_encode_image

    fake_mlp = MagicMock()
    fake_mlp.side_effect = lambda x: torch.full((x.shape[0], 1), 7.5)

    scorer._clip_model = fake_clip
    scorer._preprocess = lambda _img: torch.zeros(3, 224, 224)
    scorer._mlp = fake_mlp
    scorer._device = torch.device("cpu")
    return scorer


def test_hf_repo_candidates_env_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAKEOUT_RATER_AESTHETIC_REPO", "custom/repo")
    candidates = laion.AestheticScorer._hf_repo_candidates()
    assert candidates[0] == "custom/repo"
    assert len(candidates) == len(set(candidates))


def test_download_mlp_weights_uses_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub

    repos = ("broken/repo", "working/repo")
    monkeypatch.setattr(
        laion.AestheticScorer,
        "_hf_repo_candidates",
        staticmethod(lambda: repos),
    )

    calls: list[str] = []

    def fake_download(*, repo_id: str, filename: str) -> str:
        calls.append(repo_id)
        if repo_id == "working/repo":
            dest = tmp_path / filename
            dest.write_bytes(b"ok")
            return str(dest)
        raise RuntimeError("not found")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    weights_path = laion.AestheticScorer._download_mlp_weights()
    assert weights_path == tmp_path / laion._HF_FILENAME
    assert calls == list(repos)


def test_score_batch_and_score_one(tmp_path: Path) -> None:
    """score_batch batches images into one CLIP call and returns expected scores."""
    from PIL import Image

    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 60, 100, 200)).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer()
    results = scorer.score_batch(paths)

    assert len(results) == 3
    assert all(r["aesthetic"] == pytest.approx(7.5) for r in results)
    assert scorer._clip_model.encode_image.call_count == 1

    single = scorer.score_one(paths[0])
    assert single["aesthetic"] == pytest.approx(7.5)


def test_score_batch_clamping_and_missing_file(tmp_path: Path) -> None:
    """Scores are clamped to [0, 10] and missing files yield 0.0 without raising."""
    import torch
    from PIL import Image

    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(img_path, "JPEG")

    scorer = _make_mock_scorer()

    missing_res = scorer.score_batch([tmp_path / "does_not_exist.jpg"])
    assert missing_res == [{"aesthetic": pytest.approx(0.0)}]

    scorer._mlp.side_effect = lambda x: torch.full((x.shape[0], 1), 15.0)
    assert scorer.score_batch([img_path])[0]["aesthetic"] == pytest.approx(10.0)

    scorer._mlp.side_effect = lambda x: torch.full((x.shape[0], 1), -3.0)
    assert scorer.score_batch([img_path])[0]["aesthetic"] == pytest.approx(0.0)


def test_score_batch_multiple_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """encode_image is called once per chunk when inputs exceed _SCORE_BATCH_SIZE."""
    from PIL import Image

    monkeypatch.setattr(laion, "_SCORE_BATCH_SIZE", 2)
    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 70, 100, 200)).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer()
    results = scorer.score_batch(paths)

    assert len(results) == 3
    assert scorer._clip_model.encode_image.call_count == 2


def test_build_mlp_architecture_and_checkpoint_round_trip(tmp_path: Path) -> None:
    """_build_mlp maps (1, 768)->(1, 1), prefixes keys with 'layers.', and reloads cleanly."""
    import torch

    mlp = _build_mlp(_EMBEDDING_DIM)
    mlp.eval()
    with torch.no_grad():
        assert mlp(torch.randn(1, _EMBEDDING_DIM)).shape == (1, 1)

    keys = list(mlp.state_dict().keys())
    assert keys
    assert all(k.startswith("layers.") for k in keys)

    weights_path = tmp_path / "weights.pth"
    torch.save(mlp.state_dict(), str(weights_path))

    mlp2 = _build_mlp(_EMBEDDING_DIM)
    mlp2.load_state_dict(torch.load(str(weights_path), map_location="cpu", weights_only=True))


def test_score_clip_embeddings_matches_image_path(tmp_path: Path) -> None:
    """Stored embeddings score identically to encoding the image; empty input returns []."""
    import numpy as np
    import torch
    from PIL import Image

    assert AestheticScorer.consumes_clip_embeddings is True

    img_path = tmp_path / "test.jpg"
    Image.new("RGB", (64, 64), color=(100, 150, 200)).save(img_path, "JPEG")

    torch.manual_seed(0)
    scorer = _make_mock_scorer()
    mlp = _build_mlp(_EMBEDDING_DIM)
    mlp.eval()
    scorer._mlp = mlp

    vec = torch.randn(_EMBEDDING_DIM)
    vec = vec / vec.norm()
    scorer._clip_model.encode_image.side_effect = lambda batch: vec.repeat(batch.shape[0], 1)

    assert scorer.score_clip_embeddings(np.zeros((0, _EMBEDDING_DIM), dtype=np.float32)) == []
    from_image = scorer.score_batch([img_path])[0]["aesthetic"]
    from_embedding = scorer.score_clip_embeddings(np.asarray([vec.numpy()], dtype=np.float32))
    assert from_embedding == [{"aesthetic": pytest.approx(from_image, abs=1e-6)}]


def test_score_clip_embeddings_does_not_load_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scoring stored embeddings only needs the MLP, never the CLIP backbone."""
    import numpy as np
    import torch

    from takeout_rater.scoring.scorers import clip_backbone

    def _fail() -> None:
        raise AssertionError("CLIP backbone must not load for stored embeddings")

    monkeypatch.setattr(clip_backbone, "get_clip_model", _fail)
    mlp = _build_mlp(_EMBEDDING_DIM)
    monkeypatch.setattr(AestheticScorer, "_download_mlp_weights", classmethod(lambda cls: None))
    monkeypatch.setattr(torch, "load", lambda *a, **k: mlp.state_dict())

    scorer = AestheticScorer.create()
    out = scorer.score_clip_embeddings(np.zeros((3, _EMBEDDING_DIM), dtype=np.float32))
    assert len(out) == 3
    assert all(0.0 <= r["aesthetic"] <= 10.0 for r in out)
    assert scorer._clip_model is None
