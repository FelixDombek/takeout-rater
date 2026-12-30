"""Tests for the CafeStyleScorer adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from takeout_rater.scoring.scorers.cafe_style import CafeStyleScorer, _preds_to_scores

_EXPECTED_METRIC_KEYS = {"anime", "real_life", "3d", "manga_like", "other"}


def _make_mock_scorer(photo_prob: float = 0.8) -> CafeStyleScorer:
    """Return a CafeStyleScorer with a lightweight fake pipeline injected."""
    scorer = CafeStyleScorer()
    remaining = (1.0 - photo_prob) / 4.0

    def fake_pipeline(imgs: Any, batch_size: int | None = None) -> list[list[dict[str, Any]]]:
        single_result = [
            {"label": "real_life", "score": photo_prob},
            {"label": "anime", "score": remaining},
            {"label": "manga_like", "score": remaining},
            {"label": "3d", "score": remaining},
            {"label": "other", "score": remaining},
        ]
        if isinstance(imgs, list):
            return [single_result for _ in imgs]
        return single_result

    scorer._pipeline = fake_pipeline
    return scorer


def test_preds_to_scores() -> None:
    """_preds_to_scores handles full predictions, case-insensitivity, missing, and unknown labels."""
    full = _preds_to_scores(
        [
            {"label": "real_life", "score": 0.7},
            {"label": "anime", "score": 0.1},
            {"label": "manga_like", "score": 0.1},
            {"label": "3d", "score": 0.05},
            {"label": "other", "score": 0.05},
        ]
    )
    assert full == {
        "real_life": pytest.approx(0.7),
        "anime": pytest.approx(0.1),
        "manga_like": pytest.approx(0.1),
        "3d": pytest.approx(0.05),
        "other": pytest.approx(0.05),
    }

    mixed_case = _preds_to_scores([{"label": "REAL_LIFE", "score": 0.95}])
    assert mixed_case["real_life"] == pytest.approx(0.95)
    assert all(mixed_case[k] == 0.0 for k in _EXPECTED_METRIC_KEYS - {"real_life"})

    unknown = _preds_to_scores([{"label": "unknown_category", "score": 0.9}])
    assert set(unknown) == _EXPECTED_METRIC_KEYS
    assert all(v == 0.0 for v in unknown.values())

    empty = _preds_to_scores([])
    assert set(empty) == _EXPECTED_METRIC_KEYS
    assert all(v == 0.0 for v in empty.values())


def test_score_batch_score_one_and_missing_file(tmp_path: Path) -> None:
    from PIL import Image

    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (32, 32), color=(i * 80, 100, 200)).save(p, "JPEG")
        paths.append(p)

    scorer = _make_mock_scorer(photo_prob=0.8)
    results = scorer.score_batch(paths)

    assert len(results) == 3
    for row in results:
        assert set(row) == _EXPECTED_METRIC_KEYS
        assert row["real_life"] == pytest.approx(0.8)
        assert all(0.0 <= v <= 1.0 for v in row.values())

    single = scorer.score_one(paths[0])
    assert single["real_life"] == pytest.approx(0.8)

    missing = scorer.score_batch([tmp_path / "does_not_exist.jpg"])
    assert len(missing) == 1
    assert set(missing[0]) == _EXPECTED_METRIC_KEYS
    assert all(v == 0.0 for v in missing[0].values())
