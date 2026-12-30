"""Tests for the BRISQUEScorer heuristic."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from takeout_rater.scoring.scorers.brisque import BRISQUEScorer


def _save_non_uniform_image(
    path: Path, size: tuple[int, int] = (64, 64), base: tuple[int, int, int] = (100, 150, 200)
) -> None:
    """Save a small PNG with non-zero variance so the constant-colour fast-path is bypassed."""
    from PIL import Image

    img = Image.new("RGB", size, color=base)
    img.putpixel((0, 0), ((base[0] + 100) % 256, (base[1] + 50) % 256, (base[2] + 25) % 256))
    img.save(path, "PNG")


@pytest.mark.parametrize(("raw", "expected"), [(20.0, 80.0), (150.0, 0.0), (0.0, 100.0)])
def test_score_batch_inverts_and_clamps_raw_score(
    tmp_path: Path, raw: float, expected: float
) -> None:
    import torch

    img_path = tmp_path / "img.png"
    _save_non_uniform_image(img_path)

    scorer = BRISQUEScorer.create()
    with patch("piq.brisque", return_value=torch.tensor(raw)):
        assert scorer.score_batch([img_path]) == [{"brisque_quality": pytest.approx(expected)}]
        assert scorer.score_one(img_path) == {"brisque_quality": pytest.approx(expected)}


def test_score_batch_missing_file_and_assertion_error_handling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Missing files and piq AGGD AssertionErrors return 0.0; AssertionError logs a warning."""
    img_path = tmp_path / "degenerate.png"
    _save_non_uniform_image(img_path)

    scorer = BRISQUEScorer.create()
    assert scorer.score_batch([tmp_path / "does_not_exist.jpg"]) == [
        {"brisque_quality": pytest.approx(0.0)}
    ]

    with (
        caplog.at_level(logging.WARNING, logger="takeout_rater.scoring.scorers.brisque"),
        patch("piq.brisque", side_effect=AssertionError("AGGD assertion")),
    ):
        results = scorer.score_batch([img_path])

    assert results == [{"brisque_quality": pytest.approx(0.0)}]
    assert any("brisque" in r.message and str(img_path) in r.message for r in caplog.records)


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

    scorer = BRISQUEScorer.create()
    with patch("piq.brisque", side_effect=_fake_brisque):
        results = scorer.score_batch(paths)

    assert calls == [(3, "none")]
    assert [r["brisque_quality"] for r in results] == pytest.approx([90.0, 75.0, 60.0])

    # When one image in a batch triggers AssertionError, fallback still scores valid neighbours.
    def _flaky_brisque(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        if x.shape[0] > 1:
            raise AssertionError("uniform image in batch")
        if float(x[0, 0, 1, 1]) < 0.05:
            raise AssertionError("uniform image")
        return torch.tensor(20.0, device=x.device)

    with patch("piq.brisque", side_effect=_flaky_brisque):
        fallback = scorer.score_batch(paths)

    assert [r["brisque_quality"] for r in fallback] == pytest.approx([0.0, 80.0, 80.0])


def test_score_batch_constant_image_skips_piq_without_spoiling_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """All-black / constant images score 0.0 silently without breaking the GPU batch."""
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

    scorer = BRISQUEScorer.create()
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

    scorer = BRISQUEScorer.create()
    with patch("piq.brisque", return_value=torch.tensor([20.0])):
        results = scorer.score_batch([skinny3, valid, skinny6])

    assert [r["brisque_quality"] for r in results] == pytest.approx([0.0, 80.0, 0.0])

    with patch("piq.brisque", side_effect=IndexError("index 3 is out of bounds")):
        err_res = scorer.score_batch([valid])
    assert err_res[0]["brisque_quality"] == pytest.approx(0.0)
