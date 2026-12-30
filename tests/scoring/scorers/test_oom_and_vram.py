"""Parametrized tests for scorer CUDA OOM recovery, RuntimeError propagation, and VRAM estimates."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from takeout_rater.scoring.scorers.brisque import BRISQUEScorer
from takeout_rater.scoring.scorers.cafe_style import CafeStyleScorer
from takeout_rater.scoring.scorers.clip_iqa import CLIPIQAScorer
from takeout_rater.scoring.scorers.laion import AestheticScorer
from takeout_rater.scoring.scorers.nima import NIMAScorer
from takeout_rater.scoring.scorers.nsfw import NSFWScorer
from takeout_rater.scoring.scorers.personal_taste import PersonalTasteScorer
from takeout_rater.scoring.scorers.pyiqa_adapter import PyIQAScorer
from takeout_rater.scoring.scorers.semantic_outlier import SemanticOutlierScorer
from takeout_rater.scoring.scorers.simple import SimpleScorer


def _make_images(tmp_path: Path, count: int) -> list[Path]:
    from PIL import Image

    paths: list[Path] = []
    for i in range(count):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 40 + 20, 100, 150)).save(p, "JPEG")
        paths.append(p)
    return paths


def _build_mocked_adapter(kind: str, mode: str) -> tuple[Any, str, float, Any]:
    """Build a scorer with a mocked backend for OOM-split, OOM-bs1, or fatal-error tests.

    Returns ``(scorer, metric_key, expected_value, extra_context_manager)``.
    """
    import torch

    def _maybe_raise(n: int) -> None:
        if mode == "oom_split" and n > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
        if mode == "oom_bs1":
            raise RuntimeError("CUDA out of memory")
        if mode == "fatal":
            raise RuntimeError("CUDA error: illegal memory access")

    if kind == "pyiqa":
        scorer = PyIQAScorer.create(variant_id="topiq_nr")

        def _metric(t: torch.Tensor) -> torch.Tensor:
            _maybe_raise(t.shape[0])
            return torch.full((t.shape[0], 1), 0.65)

        scorer._metric = MagicMock(side_effect=_metric)
        return (
            scorer,
            "iqa_quality",
            0.65,
            patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
        )

    if kind == "nima":
        scorer = NIMAScorer.create(variant_id="aesthetic")

        def _model(t: torch.Tensor) -> torch.Tensor:
            _maybe_raise(t.shape[0])
            return torch.full((t.shape[0], 1), 7.5)

        scorer._model = MagicMock(side_effect=_model)
        return (
            scorer,
            "nima_score",
            7.5,
            patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
        )

    if kind == "brisque":
        scorer = BRISQUEScorer.create()

        def _fake_brisque(t: torch.Tensor, data_range: float = 1.0, reduction: str = "mean"):
            _maybe_raise(t.shape[0])
            if reduction == "none":
                return torch.full((t.shape[0],), 25.0)
            return torch.tensor(25.0)

        return scorer, "brisque_quality", 75.0, patch("piq.brisque", side_effect=_fake_brisque)

    if kind == "laion":
        scorer = AestheticScorer.create()
        scorer._device = torch.device("cpu")
        scorer._preprocess = lambda _img: torch.zeros(3, 8, 8)

        def _encode(t: torch.Tensor) -> torch.Tensor:
            _maybe_raise(t.shape[0])
            return torch.ones(t.shape[0], 4)

        scorer._clip_model = MagicMock()
        scorer._clip_model.encode_image = MagicMock(side_effect=_encode)
        scorer._mlp = MagicMock(side_effect=lambda e: torch.full((e.shape[0], 1), 6.2))
        return scorer, "aesthetic", 6.2, nullcontext()

    if kind == "clip_iqa":
        scorer = CLIPIQAScorer.create(variant_id="vit_l14_openai")
        scorer._device = torch.device("cpu")
        scorer._clip_model = MagicMock()
        scorer._preprocess = lambda _img: torch.zeros(3, 8, 8)
        scorer._text_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        scorer._logit_scale = 1.0

        def _encode_batch(t: torch.Tensor) -> torch.Tensor:
            _maybe_raise(t.shape[0])
            return torch.tensor([[1.0, 0.0]] * t.shape[0])

        scorer._encode_image_batch = _encode_batch  # type: ignore[method-assign]
        # softmax([1.0, 0.0])[0] ≈ 0.7310586
        return scorer, "clip_quality", 0.73106, nullcontext()

    if kind == "cafe_style":
        scorer = CafeStyleScorer.create()

        def _pipeline(imgs: list[Any], batch_size: int = 32) -> list[list[dict[str, Any]]]:
            _maybe_raise(len(imgs))
            return [[{"label": "real_life", "score": 0.88}] for _ in imgs]

        scorer._pipeline = MagicMock(side_effect=_pipeline)
        return scorer, "real_life", 0.88, nullcontext()

    if kind == "nsfw_freepik":
        scorer = NSFWScorer.create(variant_id="freepik_eva02")
        scorer._device = torch.device("cpu")
        scorer._dtype = torch.float32
        scorer._transform = lambda _img: torch.zeros(3, 8, 8)

        def _forward(t: torch.Tensor) -> torch.Tensor:
            _maybe_raise(t.shape[0])
            # Logits favoring class 0 (neutral) -> very low nsfw
            return torch.tensor([[10.0, 0.0, 0.0, 0.0]] * t.shape[0])

        scorer._torch_model = MagicMock(side_effect=_forward)
        return scorer, "nsfw_low", 0.000136, nullcontext()

    raise ValueError(kind)


_ADAPTER_KINDS = [
    "pyiqa",
    "nima",
    "brisque",
    "laion",
    "clip_iqa",
    "cafe_style",
    "nsfw_freepik",
]


@pytest.mark.parametrize("kind", _ADAPTER_KINDS)
def test_adapters_recover_from_oom_and_propagate_fatal_errors(tmp_path: Path, kind: str) -> None:
    """Every adapter halves batches on CUDA OOM and re-raises unrecoverable RuntimeErrors."""
    paths = _make_images(tmp_path, 4)

    # 1) CUDA OOM on batch of 4 -> empties cache, splits to 2+2, returns real scores (not 0.0).
    scorer, key, expected, extra_ctx = _build_mocked_adapter(kind, "oom_split")
    with (
        extra_ctx,
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty,
    ):
        results = scorer.score_batch(paths)
    assert mock_empty.call_count >= 1
    assert [r[key] for r in results] == pytest.approx([expected] * 4, abs=1e-3)

    # 2) CUDA OOM at batch size 1 -> empties cache and raises (never silently writes default).
    scorer_bs1, _, _, extra_ctx_bs1 = _build_mocked_adapter(kind, "oom_bs1")
    with (
        extra_ctx_bs1,
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty_bs1,
        pytest.raises(RuntimeError, match="out of memory"),
    ):
        scorer_bs1.score_batch(paths[:1])
    assert mock_empty_bs1.call_count >= 1

    # 3) Non-OOM RuntimeError -> raises immediately instead of poisoning scores.
    scorer_fatal, _, _, extra_ctx_fatal = _build_mocked_adapter(kind, "fatal")
    with extra_ctx_fatal, pytest.raises(RuntimeError, match="illegal memory access"):
        scorer_fatal.score_batch(paths[:2])


def test_pyiqa_edge_cases_scalar_nan_niqe_and_close(tmp_path: Path) -> None:
    """PyIQA handles scalar outputs, FP16 NaN retry, persistent NaN, NIQE SVD errors, and close."""
    import torch
    from PIL import Image

    paths = _make_images(tmp_path, 2)

    # Scalar output falls back to per-image scoring.
    scalar_scorer = PyIQAScorer.create(variant_id="topiq_nr")
    scalar_scorer._metric = MagicMock(side_effect=lambda _t: torch.tensor(0.75))
    assert [r["iqa_quality"] for r in scalar_scorer.score_batch(paths)] == pytest.approx(
        [0.75, 0.75], abs=1e-4
    )

    # Non-finite FP16 retries in FP32 and succeeds.
    calls = 0

    def _nan_then_valid(t: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        val = float("nan") if calls == 1 else 0.72
        return torch.full((t.shape[0], 1), val)

    fp16_scorer = PyIQAScorer.create(variant_id="topiq_nr")
    fp16_scorer._metric = MagicMock(side_effect=_nan_then_valid)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=True),
    ):
        assert fp16_scorer.score_batch(paths[:1])[0]["iqa_quality"] == pytest.approx(0.72, abs=1e-4)
    assert calls == 2

    # Persistent NaN in FP32 raises instead of silently clamping to 1.0.
    nan_scorer = PyIQAScorer.create(variant_id="topiq_nr")
    nan_scorer._metric = MagicMock(side_effect=lambda t: torch.full((t.shape[0], 1), float("nan")))
    with (
        patch("takeout_rater.scoring.scorers.trt_utils.use_fp16", return_value=False),
        pytest.raises(RuntimeError, match="non-finite"),
    ):
        nan_scorer.score_batch(paths[:1])

    # NIQE isolates degenerate (solid-color) images without losing valid neighbours.
    p_solid = tmp_path / "solid.jpg"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(p_solid, "JPEG")

    def _niqe_svd(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] > 1 or float(t.max().item()) == 0.0:
            raise torch.linalg.LinAlgError("linalg.svd failed to converge")
        return torch.full((t.shape[0], 1), 4.0)

    niqe_scorer = PyIQAScorer.create(variant_id="niqe")
    niqe_scorer._metric = MagicMock(side_effect=_niqe_svd)
    niqe_res = niqe_scorer.score_batch([p_solid, paths[0]])
    assert [r["iqa_quality"] for r in niqe_res] == pytest.approx([0.0, 0.2], abs=1e-4)

    # close() releases loaded model and clears CUDA cache for PyIQA and NIMA.
    nima_scorer = NIMAScorer.create(variant_id="aesthetic")
    nima_scorer._model = MagicMock()
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache") as mock_empty,
    ):
        niqe_scorer.close()
        nima_scorer.close()
    assert niqe_scorer._metric is None
    assert nima_scorer._model is None
    assert mock_empty.call_count == 2


def test_gpu_memory_estimates_reflect_measured_footprints() -> None:
    """VRAM estimates distinguish CPU-only scorers and reflect peak GPU footprints."""
    assert SimpleScorer.gpu_memory_estimate_mb() == 0
    assert PersonalTasteScorer.gpu_memory_estimate_mb("clip_l14") == 0
    assert SemanticOutlierScorer.gpu_memory_estimate_mb("clip_l14") <= 500

    assert PyIQAScorer.gpu_memory_estimate_mb("musiq") >= 2500
    assert PyIQAScorer.gpu_memory_estimate_mb("topiq_nr") >= 1800
    assert PyIQAScorer.gpu_memory_estimate_mb("niqe") >= 1400
    assert BRISQUEScorer.gpu_memory_estimate_mb() >= 1000
    assert NIMAScorer.gpu_memory_estimate_mb("aesthetic") >= 900
    assert NIMAScorer.gpu_memory_estimate_mb("aesthetic-vgg16") >= 1000
    assert NSFWScorer.gpu_memory_estimate_mb("freepik_eva02") >= 2400
    assert NSFWScorer.gpu_memory_estimate_mb("nudenet_640m") >= 4000
    assert CLIPIQAScorer.gpu_memory_estimate_mb("siglip2_so400m") >= 2500
    assert (
        AestheticScorer.gpu_memory_estimate_mb()
        == CLIPIQAScorer.gpu_memory_estimate_mb("vit_l14_openai")
        >= 2300
    )
