"""Tests for the PyIQAScorer adapter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from takeout_rater.scoring.scorers.pyiqa_adapter import PyIQAScorer, _to_higher_is_better


def _make_mock_scorer(raw_score: float = 70.0, variant_id: str = "musiq") -> PyIQAScorer:
    """Return a PyIQAScorer with a mocked pyiqa metric that returns *raw_score*."""
    import torch

    scorer = PyIQAScorer.create(variant_id=variant_id)
    scorer._metric = MagicMock(side_effect=lambda t: torch.full((t.shape[0], 1), raw_score))
    return scorer


def test_to_higher_is_better_normalisation() -> None:
    """MUSIQ scales [0, 100] with clamping, TOPIQ passes through, NIQE inverts monotonically."""
    assert _to_higher_is_better("musiq", 50.0) == pytest.approx(0.5)
    assert _to_higher_is_better("musiq", 100.0) == pytest.approx(1.0)
    assert _to_higher_is_better("musiq", 150.0) == pytest.approx(1.0)

    assert _to_higher_is_better("topiq_nr", 0.6) == pytest.approx(0.6)

    assert _to_higher_is_better("niqe", 0.0) == pytest.approx(1.0)
    assert _to_higher_is_better("niqe", 999.0) < 0.01
    assert _to_higher_is_better("niqe", 5.0) > _to_higher_is_better("niqe", 10.0)


@pytest.mark.parametrize(
    ("variant_id", "raw_score", "expected"),
    [
        ("musiq", 70.0, 0.7),
        ("topiq_nr", 0.85, 0.85),
        ("niqe", 0.0, 1.0),
    ],
)
def test_score_batch_variant_scoring_and_missing_file(
    tmp_path: Path, variant_id: str, raw_score: float, expected: float
) -> None:
    from PIL import Image

    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(img_path, "JPEG")

    scorer = _make_mock_scorer(raw_score=raw_score, variant_id=variant_id)
    results = scorer.score_batch([img_path, tmp_path / "does_not_exist.jpg"])
    assert results == [
        {"iqa_quality": pytest.approx(expected, abs=1e-4)},
        {"iqa_quality": pytest.approx(0.0)},
    ]
    assert scorer.score_one(img_path)["iqa_quality"] == pytest.approx(expected, abs=1e-4)


def test_score_batch_mixed_sizes_batches_by_shape(tmp_path: Path) -> None:
    """Thumbnails of different aspect ratios are batched per shape, not one by one."""
    from PIL import Image

    paths = []
    for i, size in enumerate([(64, 48), (48, 64), (64, 48), (48, 64)]):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", size).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer(raw_score=50.0, variant_id="musiq")
    results = scorer.score_batch(paths)

    assert len(results) == 4
    assert [c.args[0].shape[0] for c in scorer._metric.call_args_list] == [2, 2]
