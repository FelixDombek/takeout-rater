"""Tests for the NIMAScorer adapter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from takeout_rater.scoring.scorers.nima import NIMAScorer


def _make_mock_scorer(fixed_score: float = 7.0, variant_id: str = "aesthetic") -> NIMAScorer:
    """Return a NIMAScorer whose pyiqa metric returns a fixed score."""
    import torch

    scorer = NIMAScorer.create(variant_id=variant_id)
    fake_metric = MagicMock()
    fake_metric.side_effect = lambda batch_tensor: torch.full((batch_tensor.shape[0],), fixed_score)
    scorer._model = fake_metric
    return scorer


def test_ensure_loaded_unknown_variant_raises() -> None:
    scorer = NIMAScorer.create(variant_id="aesthetic")
    scorer.variant_id = "unknown_variant"  # type: ignore[misc]
    with pytest.raises(ValueError, match="Unknown NIMA variant"):
        scorer._ensure_loaded()


def test_score_batch_score_one_and_missing_file(tmp_path: Path) -> None:
    from PIL import Image

    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (32, 32), color=(i * 60, 100, 200)).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer(fixed_score=7.0)
    results = scorer.score_batch(paths)
    assert len(results) == 3
    assert all(r["nima_score"] == pytest.approx(7.0) for r in results)

    assert scorer.score_one(paths[0])["nima_score"] == pytest.approx(7.0)
    assert scorer.score_batch([tmp_path / "does_not_exist.jpg"]) == [
        {"nima_score": pytest.approx(1.0)}
    ]


@pytest.mark.parametrize(
    ("variant_id", "raw_score", "expected"),
    [
        ("aesthetic", 7.0, 7.0),
        ("aesthetic-vgg16", 8.0, 8.0),
        ("technical", 0.5, 5.5),
        ("technical-spaq", 5.5, 1.4090909090909092),
    ],
)
def test_score_batch_variant_rescaling(
    tmp_path: Path, variant_id: str, raw_score: float, expected: float
) -> None:
    """Each variant rescales its native pyiqa range cleanly onto [1, 10]."""
    from PIL import Image

    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(img_path, "JPEG")

    scorer = _make_mock_scorer(fixed_score=raw_score, variant_id=variant_id)
    results = scorer.score_batch([img_path])
    assert results[0]["nima_score"] == pytest.approx(expected)
    assert 1.0 <= results[0]["nima_score"] <= 10.0


def test_score_batch_mixed_sizes_batches_by_shape(tmp_path: Path) -> None:
    """Thumbnails of different aspect ratios are batched per shape, not one by one."""
    from PIL import Image

    paths = []
    for i, size in enumerate([(64, 48), (48, 64), (64, 48), (48, 64), (64, 48)]):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", size).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer(fixed_score=7.0)
    results = scorer.score_batch(paths)

    assert len(results) == 5
    batch_sizes = sorted(call.args[0].shape[0] for call in scorer._model.call_args_list)
    assert batch_sizes == [2, 3]
    expected = scorer.score_batch([paths[0]])[0]["nima_score"]
    assert all(r["nima_score"] == pytest.approx(expected) for r in results)
