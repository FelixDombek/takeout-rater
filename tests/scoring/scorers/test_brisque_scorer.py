"""Tests for the BRISQUEScorer heuristic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from takeout_rater.scoring.scorers.brisque import BRISQUEScorer

# ---------------------------------------------------------------------------
# Spec tests — no dependencies needed
# ---------------------------------------------------------------------------


def test_spec_scorer_id() -> None:
    assert BRISQUEScorer.spec().scorer_id == "brisque"


def test_spec_has_brisque_quality_metric() -> None:
    spec = BRISQUEScorer.spec()
    assert len(spec.all_metrics()) == 1
    assert spec.all_metrics()[0].key == "brisque_quality"


def test_spec_range() -> None:
    m = BRISQUEScorer.spec().all_metrics()[0]
    assert m.min_value == 0.0
    assert m.max_value == 100.0
    assert m.higher_is_better is True


def test_spec_has_default_variant() -> None:
    spec = BRISQUEScorer.spec()
    assert any(v.variant_id == "default" for v in spec.variants)
    assert spec.default_variant_id == "default"


def test_spec_display_name_not_empty() -> None:
    spec = BRISQUEScorer.spec()
    assert spec.display_name
    assert spec.description


def test_spec_requires_no_extras() -> None:
    assert BRISQUEScorer.spec().requires_extras == ()


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------


def test_is_available_returns_bool() -> None:
    result = BRISQUEScorer.is_available()
    assert isinstance(result, bool)


def test_is_available_false_when_piq_missing() -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def _mock_find_spec(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "piq":
            return None
        return real_find_spec(name, *args, **kwargs)

    with patch("importlib.util.find_spec", side_effect=_mock_find_spec):
        assert BRISQUEScorer.is_available() is False


# ---------------------------------------------------------------------------
# score_batch edge cases (no model required)
# ---------------------------------------------------------------------------


def test_score_batch_empty_returns_empty() -> None:
    if not BRISQUEScorer.is_available():
        pytest.skip("piq not available")
    scorer = BRISQUEScorer.create()
    assert scorer.score_batch([]) == []


def test_score_batch_missing_file_returns_zero(tmp_path: Path) -> None:
    if not BRISQUEScorer.is_available():
        pytest.skip("piq not available")
    scorer = BRISQUEScorer.create()
    result = scorer.score_batch([tmp_path / "does_not_exist.jpg"])
    assert len(result) == 1
    assert result[0]["brisque_quality"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# score_batch with mocked piq (avoids heavy computation in unit tests)
# ---------------------------------------------------------------------------


def _make_mock_scorer() -> BRISQUEScorer:
    """Return a BRISQUEScorer with piq.brisque mocked to return a fixed raw score."""
    scorer = BRISQUEScorer.create()
    return scorer


def _save_non_uniform_image(
    path: Path, size: tuple[int, int] = (64, 64), base: tuple[int, int, int] = (100, 150, 200)
) -> None:
    """Save a small PNG with non-zero variance so the constant-colour fast-path is bypassed."""
    from PIL import Image

    img = Image.new("RGB", size, color=base)
    img.putpixel((0, 0), ((base[0] + 100) % 256, (base[1] + 50) % 256, (base[2] + 25) % 256))
    img.save(path, "PNG")


def test_score_batch_inverts_raw_score(tmp_path: Path) -> None:
    """Raw BRISQUE=20 should yield quality=80."""
    img_path = tmp_path / "img.png"
    _save_non_uniform_image(img_path, (64, 64), (100, 150, 200))

    scorer = _make_mock_scorer()

    import torch

    mock_tensor = MagicMock(return_value=torch.tensor(20.0))
    with patch("piq.brisque", mock_tensor):
        results = scorer.score_batch([img_path])

    assert len(results) == 1
    assert results[0]["brisque_quality"] == pytest.approx(80.0)


def test_score_batch_clamps_raw_above_100(tmp_path: Path) -> None:
    """Raw BRISQUE > 100 should be clamped, yielding quality=0."""
    img_path = tmp_path / "img.png"
    _save_non_uniform_image(img_path)

    scorer = _make_mock_scorer()

    import torch

    with patch("piq.brisque", return_value=torch.tensor(150.0)):
        results = scorer.score_batch([img_path])

    assert results[0]["brisque_quality"] == pytest.approx(0.0)


def test_score_batch_raw_zero_yields_quality_100(tmp_path: Path) -> None:
    """Raw BRISQUE=0 (perfect) should invert to quality=100."""
    img_path = tmp_path / "img.png"
    _save_non_uniform_image(img_path)

    scorer = _make_mock_scorer()

    import torch

    with patch("piq.brisque", return_value=torch.tensor(0.0)):
        results = scorer.score_batch([img_path])

    assert results[0]["brisque_quality"] == pytest.approx(100.0)


def test_score_batch_length_matches_input(tmp_path: Path) -> None:
    """score_batch must return one result per input path."""
    import torch

    paths = []
    for i in range(4):
        p = tmp_path / f"img{i}.png"
        _save_non_uniform_image(p, (32, 32), (i * 60, 100, 200))
        paths.append(p)

    scorer = _make_mock_scorer()
    with patch("piq.brisque", return_value=torch.tensor(50.0)):
        results = scorer.score_batch(paths)

    assert len(results) == len(paths)
    for r in results:
        assert "brisque_quality" in r
        assert 0.0 <= r["brisque_quality"] <= 100.0


def test_score_batch_assertion_error_returns_zero(tmp_path: Path) -> None:
    """AssertionError from piq (e.g. AGGD assertion) is caught gracefully."""
    img_path = tmp_path / "uniform.png"
    _save_non_uniform_image(img_path)

    scorer = _make_mock_scorer()

    with patch(
        "piq.brisque",
        side_effect=AssertionError(
            "Expected input tensor (pairwise products of neighboring MSCN coefficients)"
            "  with values below zero to compute parameters of AGGD"
        ),
    ):
        results = scorer.score_batch([img_path])

    assert len(results) == 1
    assert results[0]["brisque_quality"] == pytest.approx(0.0)


def test_score_batch_assertion_error_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """AssertionError from piq is logged at WARNING with scorer id and asset path."""
    import logging

    img_path = tmp_path / "degenerate.png"
    _save_non_uniform_image(img_path)

    scorer = _make_mock_scorer()

    with (
        caplog.at_level(logging.WARNING, logger="takeout_rater.scoring.scorers.brisque"),
        patch("piq.brisque", side_effect=AssertionError("AGGD assertion")),
    ):
        scorer.score_batch([img_path])

    assert any("brisque" in r.message and str(img_path) in r.message for r in caplog.records)


def test_score_one(tmp_path: Path) -> None:
    import torch

    p = tmp_path / "img.png"
    _save_non_uniform_image(p, (32, 32), (200, 150, 100))
    scorer = _make_mock_scorer()
    with patch("piq.brisque", return_value=torch.tensor(30.0)):
        result = scorer.score_one(p)
    assert "brisque_quality" in result
    assert 0.0 <= result["brisque_quality"] <= 100.0


def test_score_batch_uses_batched_reduction_none_and_falls_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal-shape images are batched in one piq.brisque(..., reduction='none') call."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    paths = []
    for i in range(3):
        p = tmp_path / f"same_{i}.png"
        _save_non_uniform_image(p, (48, 32), (i * 70, 80, 120))
        paths.append(p)

    calls: list[tuple[int, str | None]] = []

    def _fake_brisque(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        calls.append(
            (
                x.shape[0],
                kwargs.get("reduction") if isinstance(kwargs.get("reduction"), str) else None,
            )
        )
        return torch.tensor([10.0, 25.0, 40.0][: x.shape[0]], device=x.device)

    scorer = _make_mock_scorer()
    with patch("piq.brisque", side_effect=_fake_brisque):
        results = scorer.score_batch(paths)

    assert calls == [(3, "none")]
    assert [r["brisque_quality"] for r in results] == pytest.approx([90.0, 75.0, 60.0])

    # When one image in a batch triggers AssertionError, fallback still scores the valid neighbours.
    def _flaky_brisque(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        if x.shape[0] > 1:
            raise AssertionError("uniform image in batch")
        if float(x[0, 0, 1, 1]) < 0.05:
            raise AssertionError("uniform image")
        return torch.tensor(20.0, device=x.device)

    with patch("piq.brisque", side_effect=_flaky_brisque):
        fallback = scorer.score_batch(paths)

    assert fallback[0]["brisque_quality"] == pytest.approx(0.0)
    assert fallback[1]["brisque_quality"] == pytest.approx(80.0)
    assert fallback[2]["brisque_quality"] == pytest.approx(80.0)


def test_score_batch_constant_image_skips_piq_without_spoiling_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """All-black / constant images score 0.0 silently without breaking the GPU batch."""
    import logging

    import torch
    from PIL import Image

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    black = tmp_path / "black.png"
    Image.new("RGB", (48, 32), color=(0, 0, 0)).save(black, "PNG")
    valid1 = tmp_path / "valid1.png"
    valid2 = tmp_path / "valid2.png"
    _save_non_uniform_image(valid1, (48, 32), (80, 90, 100))
    _save_non_uniform_image(valid2, (48, 32), (160, 170, 180))

    seen_batch_sizes: list[int] = []

    def _fake_brisque(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        seen_batch_sizes.append(x.shape[0])
        return torch.tensor([15.0, 35.0][: x.shape[0]], device=x.device)

    scorer = _make_mock_scorer()
    with (
        caplog.at_level(logging.WARNING, logger="takeout_rater.scoring.scorers.brisque"),
        patch("piq.brisque", side_effect=_fake_brisque),
    ):
        results = scorer.score_batch([valid1, black, valid2])

    assert seen_batch_sizes == [2]
    assert [r["brisque_quality"] for r in results] == pytest.approx([85.0, 0.0, 65.0])
    assert caplog.records == []


def test_score_batch_skips_tiny_or_skinny_images_and_catches_index_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Images with a side < 8 px (which trigger piq reflect_padding IndexError) score 0.0."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    skinny3 = tmp_path / "skinny3.png"
    skinny6 = tmp_path / "skinny6.png"
    valid = tmp_path / "valid.png"
    _save_non_uniform_image(skinny3, (3, 64), (40, 80, 120))
    _save_non_uniform_image(skinny6, (64, 6), (40, 80, 120))
    _save_non_uniform_image(valid, (48, 32), (80, 90, 100))

    scorer = _make_mock_scorer()
    with patch("piq.brisque", return_value=torch.tensor([20.0])):
        results = scorer.score_batch([skinny3, valid, skinny6])

    assert [r["brisque_quality"] for r in results] == pytest.approx([0.0, 80.0, 0.0])

    # Unexpected IndexError from piq is also caught gracefully.
    with patch("piq.brisque", side_effect=IndexError("index 3 is out of bounds")):
        err_res = scorer.score_batch([valid])
    assert err_res[0]["brisque_quality"] == pytest.approx(0.0)
