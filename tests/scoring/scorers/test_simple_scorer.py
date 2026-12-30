"""Tests for the SimpleScorer — single-pass Pillow-only heuristic scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

from takeout_rater.scoring.scorers.simple import SimpleScorer

_METRIC_KEYS = ("sharpness", "brightness", "contrast", "noise")


def test_invalid_variant_raises() -> None:
    scorer = SimpleScorer.create(variant_id="invalid")
    with pytest.raises(ValueError, match="Unknown SimpleScorer variant"):
        scorer.score_batch([])


def test_score_batch_missing_file_returns_zeros(tmp_path: Path) -> None:
    scorer = SimpleScorer.create()
    try:
        result = scorer.score_batch([tmp_path / "does_not_exist.jpg"])
    finally:
        scorer.close()
    assert result == [{k: pytest.approx(0.0) for k in _METRIC_KEYS}]


def test_pixel_heuristics_sharpness_contrast_luminosity_and_noise(tmp_path: Path) -> None:
    """Real pixel stats: checkerboard > uniform on sharpness/contrast; bright > dark luminosity."""
    from PIL import Image

    uniform = tmp_path / "uniform.png"
    checker = tmp_path / "checker.png"
    dark = tmp_path / "dark.jpg"
    bright = tmp_path / "bright.jpg"

    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(uniform, "PNG")
    img = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            img.putpixel((x, y), (0, 0, 0) if (x + y) % 2 == 0 else (255, 255, 255))
    img.save(checker, "PNG")
    Image.new("RGB", (64, 64), color=(20, 20, 20)).save(dark, "JPEG")
    Image.new("RGB", (64, 64), color=(235, 235, 235)).save(bright, "JPEG")

    scorer = SimpleScorer.create()
    try:
        scores = scorer.score_batch([uniform, checker, dark, bright])
        single = scorer.score_one(bright)
    finally:
        scorer.close()

    for row in [*scores, single]:
        assert set(row) == set(_METRIC_KEYS)
        assert all(0.0 <= row[k] <= 100.0 for k in _METRIC_KEYS)

    assert scores[1]["sharpness"] > scores[0]["sharpness"]
    assert scores[1]["contrast"] > scores[0]["contrast"]
    assert scores[0]["noise"] < 20.0
    assert scores[3]["brightness"] > scores[2]["brightness"]


def test_score_batch_length_and_order_matches_input(tmp_path: Path) -> None:
    from PIL import Image

    paths = []
    for i in range(6):
        p = tmp_path / f"img{i}.png"
        val = 20 + i * 40
        Image.new("RGB", (32, 32), color=(val, val, val)).save(p, "PNG")
        paths.append(p)

    scorer = SimpleScorer.create()
    try:
        results = scorer.score_batch(paths)
    finally:
        scorer.close()

    assert len(results) == len(paths)
    brightnesses = [r["brightness"] for r in results]
    assert brightnesses == sorted(brightnesses)
