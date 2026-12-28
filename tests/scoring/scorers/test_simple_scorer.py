"""Tests for the SimpleScorer — single-pass Pillow-only heuristic scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

from takeout_rater.scoring.scorers.simple import SimpleScorer

# ---------------------------------------------------------------------------
# Spec / metadata
# ---------------------------------------------------------------------------


def test_spec_scorer_id() -> None:
    assert SimpleScorer.spec().scorer_id == "simple"


def test_spec_has_single_default_variant() -> None:
    spec = SimpleScorer.spec()
    assert [v.variant_id for v in spec.variants] == ["default"]
    assert spec.default_variant_id == "default"


def test_spec_has_all_metrics_with_display_names() -> None:
    metrics = {m.key: m for m in SimpleScorer.spec().all_metrics()}
    assert set(metrics) == {"sharpness", "brightness", "contrast", "noise"}
    assert metrics["sharpness"].display_name == "Blur/Sharpness"
    assert metrics["brightness"].display_name == "Luminosity"
    assert metrics["contrast"].display_name == "Contrast"
    assert metrics["noise"].display_name == "Noise Level"


def test_spec_metric_ranges_and_directions() -> None:
    metrics = {m.key: m for m in SimpleScorer.spec().all_metrics()}
    for key in ("sharpness", "brightness", "contrast"):
        assert metrics[key].min_value == 0.0
        assert metrics[key].max_value == 100.0
        assert metrics[key].higher_is_better is True
    assert metrics["noise"].min_value == 0.0
    assert metrics["noise"].max_value == 100.0
    assert metrics["noise"].higher_is_better is False


def test_is_available_returns_bool() -> None:
    assert isinstance(SimpleScorer.is_available(), bool)


# ---------------------------------------------------------------------------
# Scoring behaviour
# ---------------------------------------------------------------------------


def test_score_batch_empty() -> None:
    scorer = SimpleScorer.create()
    assert scorer.score_batch([]) == []


def test_score_batch_missing_file_returns_zeros(tmp_path: Path) -> None:
    scorer = SimpleScorer.create()
    result = scorer.score_batch([tmp_path / "does_not_exist.jpg"])
    assert len(result) == 1
    assert result[0] == {
        "sharpness": pytest.approx(0.0),
        "brightness": pytest.approx(0.0),
        "contrast": pytest.approx(0.0),
        "noise": pytest.approx(0.0),
    }


def test_score_batch_all_metrics_in_range(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "test.jpg"
    img = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            img.putpixel((x, y), (x * 4, y * 4, 128))
    img.save(img_path, "JPEG")

    scorer = SimpleScorer.create()
    result = scorer.score_batch([img_path])
    assert len(result) == 1
    for key in ("sharpness", "brightness", "contrast", "noise"):
        assert 0.0 <= result[0][key] <= 100.0


def test_uniform_vs_checkerboard_sharpness_and_contrast(tmp_path: Path) -> None:
    from PIL import Image

    uniform = tmp_path / "uniform.png"
    checker = tmp_path / "checker.png"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(uniform, "PNG")
    img = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            color = (0, 0, 0) if (x + y) % 2 == 0 else (255, 255, 255)
            img.putpixel((x, y), color)
    img.save(checker, "PNG")

    scorer = SimpleScorer.create()
    try:
        scores = scorer.score_batch([uniform, checker])
    finally:
        scorer.close()

    assert scores[1]["sharpness"] > scores[0]["sharpness"]
    assert scores[1]["contrast"] > scores[0]["contrast"]
    assert scores[0]["noise"] < 20.0


def test_dark_vs_bright_luminosity(tmp_path: Path) -> None:
    from PIL import Image

    dark = tmp_path / "dark.jpg"
    bright = tmp_path / "bright.jpg"
    Image.new("RGB", (64, 64), color=(20, 20, 20)).save(dark, "JPEG")
    Image.new("RGB", (64, 64), color=(235, 235, 235)).save(bright, "JPEG")

    scorer = SimpleScorer.create()
    try:
        scores = scorer.score_batch([dark, bright])
    finally:
        scorer.close()
    assert scores[1]["brightness"] > scores[0]["brightness"]


def test_invalid_variant_raises() -> None:
    scorer = SimpleScorer.create(variant_id="invalid")
    with pytest.raises(ValueError, match="Unknown SimpleScorer variant"):
        scorer.score_batch([])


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


def test_score_one(tmp_path: Path) -> None:
    from PIL import Image

    p = tmp_path / "img.jpg"
    Image.new("RGB", (32, 32), color=(200, 150, 100)).save(p, "JPEG")
    scorer = SimpleScorer.create()
    result = scorer.score_one(p)
    assert set(result) == {"sharpness", "brightness", "contrast", "noise"}
    assert 0.0 <= result["sharpness"] <= 100.0
