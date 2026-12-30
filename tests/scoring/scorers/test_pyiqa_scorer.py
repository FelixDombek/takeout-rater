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


def test_gpu_memory_estimate_mb_reflects_measured_vram() -> None:
    """Neural pyiqa variants should report realistic peak VRAM estimates."""
    assert PyIQAScorer.gpu_memory_estimate_mb("musiq") >= 2000
    assert PyIQAScorer.gpu_memory_estimate_mb("topiq_nr") >= 1500
    assert PyIQAScorer.gpu_memory_estimate_mb("niqe") >= 100


def test_score_batch_cuda_oom_splits_sub_batch_and_recovers(tmp_path: Path) -> None:
    """CUDA OOM on a batch clears cache, splits the batch in half, and recovers."""
    import torch
    from PIL import Image

    paths = []
    for i in range(4):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 40, 100, 150)).save(p, "JPEG")
        paths.append(p)

    seen_sizes: list[int] = []

    def _oom_above_two(t: torch.Tensor) -> torch.Tensor:
        seen_sizes.append(t.shape[0])
        if t.shape[0] > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return torch.full((t.shape[0], 1), 0.65)

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(side_effect=_oom_above_two)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty_cache,
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
    ):
        results = scorer.score_batch(paths)

    assert seen_sizes == [4, 2, 2]
    assert mock_empty_cache.call_count == 1
    assert [r["iqa_quality"] for r in results] == pytest.approx([0.65, 0.65, 0.65, 0.65], abs=1e-4)


def test_score_batch_cuda_oom_at_batch_size_one_raises(tmp_path: Path) -> None:
    """CUDA OOM even at batch size 1 must raise instead of returning 0.0."""
    from PIL import Image

    p = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(p, "JPEG")

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(side_effect=RuntimeError("CUDA out of memory"))

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty_cache,
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
        pytest.raises(RuntimeError, match="out of memory"),
    ):
        scorer.score_batch([p])

    assert mock_empty_cache.call_count == 1


def test_score_batch_non_oom_runtime_error_raises_instead_of_zero(tmp_path: Path) -> None:
    """Unrecoverable inference RuntimeErrors must fail loudly, not poison scores with 0.0."""
    from PIL import Image

    paths = []
    for i in range(2):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64)).save(p, "JPEG")
        paths.append(p)

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(
        side_effect=RuntimeError("CUDA error: an illegal memory access was encountered")
    )

    with pytest.raises(RuntimeError, match="illegal memory access"):
        scorer.score_batch(paths)

    assert scorer._metric.call_count == 1


def test_score_batch_scalar_output_falls_back_to_per_image(tmp_path: Path) -> None:
    """Metrics that only return a scalar fall back cleanly to per-image scoring."""
    import torch
    from PIL import Image

    paths = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64)).save(p, "JPEG")
        paths.append(p)

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(side_effect=lambda _t: torch.tensor(0.75))
    results = scorer.score_batch(paths)

    assert [r["iqa_quality"] for r in results] == pytest.approx([0.75, 0.75, 0.75], abs=1e-4)
    assert [c.args[0].shape[0] for c in scorer._metric.call_args_list] == [3, 1, 1, 1]


def test_score_batch_non_finite_fp16_retries_in_fp32(tmp_path: Path) -> None:
    """Non-finite FP16 outputs retry in FP32 before failing."""
    import torch
    from PIL import Image

    p = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(p, "JPEG")

    calls = 0

    def _nan_once(t: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 1:
            return torch.full((t.shape[0], 1), float("nan"))
        return torch.full((t.shape[0], 1), 0.72)

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(side_effect=_nan_once)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=True),
    ):
        results = scorer.score_batch([p])

    assert calls == 2
    assert results[0]["iqa_quality"] == pytest.approx(0.72, abs=1e-4)


def test_score_batch_non_finite_fp32_raises_for_neural_variants(tmp_path: Path) -> None:
    """Persistent NaN in FP32 raises instead of silently clamping to 1.0."""
    import torch
    from PIL import Image

    p = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(p, "JPEG")

    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock(side_effect=lambda t: torch.full((t.shape[0], 1), float("nan")))

    with (
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
        pytest.raises(RuntimeError, match="non-finite"),
    ):
        scorer.score_batch([p])


def test_score_batch_niqe_degenerate_image_isolates_and_keeps_others(tmp_path: Path) -> None:
    """A degenerate image in a NIQE batch falls back per-image without poisoning valid images."""
    import torch
    from PIL import Image

    p_bad = tmp_path / "solid.jpg"
    p_good = tmp_path / "normal.jpg"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(p_bad, "JPEG")
    Image.new("RGB", (64, 64), color=(200, 100, 50)).save(p_good, "JPEG")

    def _niqe_with_svd_fail(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] > 1 or float(t.max().item()) == 0.0:
            raise torch.linalg.LinAlgError("linalg.svd failed to converge")
        return torch.full((t.shape[0], 1), 4.0)

    scorer = PyIQAScorer.create(variant_id="niqe")
    scorer._metric = MagicMock(side_effect=_niqe_with_svd_fail)
    results = scorer.score_batch([p_bad, p_good])

    assert results[0]["iqa_quality"] == pytest.approx(0.0)
    assert results[1]["iqa_quality"] == pytest.approx(0.2, abs=1e-4)


def test_close_releases_metric_and_clears_cuda_cache() -> None:
    """close() drops the loaded metric and clears cached CUDA memory."""
    scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scorer._metric = MagicMock()

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty_cache,
    ):
        scorer.close()

    assert scorer._metric is None
    assert mock_empty_cache.call_count == 1
