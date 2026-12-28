"""Unit tests for shared TensorRT/ONNX scorer helpers and scorer TRT paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from takeout_rater.scoring.scorers import trt_utils


def test_scorer_accelerator_respects_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trt_utils, "is_tensorrt_available", lambda: True)
    monkeypatch.delenv("TAKEOUT_RATER_SCORER_ACCELERATOR", raising=False)
    assert trt_utils.scorer_accelerator() == "tensorrt"

    monkeypatch.setenv("TAKEOUT_RATER_SCORER_ACCELERATOR", "torch")
    assert trt_utils.scorer_accelerator() == "torch"

    monkeypatch.setenv("TAKEOUT_RATER_SCORER_ACCELERATOR", "auto")
    monkeypatch.setattr(trt_utils, "is_tensorrt_available", lambda: False)
    assert trt_utils.scorer_accelerator() == "torch"


def test_build_trt_provider_entry_configures_caches_and_shapes(tmp_path: Path) -> None:
    cache_dir = tmp_path / "trt-cache"
    name, opts = trt_utils.build_trt_provider_entry(
        cache_dir,
        engine_subdir="bs32",
        min_shapes="x:1x3x224x224",
        opt_shapes="x:32x3x224x224",
        max_shapes="x:32x3x224x224",
        fp16=True,
    )
    assert name == "TensorrtExecutionProvider"
    assert opts["trt_fp16_enable"] is True
    assert opts["trt_engine_cache_enable"] is True
    assert opts["trt_engine_cache_path"] == str(cache_dir / "bs32")
    assert opts["trt_timing_cache_enable"] is True
    assert opts["trt_timing_cache_path"] == str(cache_dir)
    assert opts["trt_profile_min_shapes"] == "x:1x3x224x224"
    assert opts["trt_profile_opt_shapes"] == "x:32x3x224x224"
    assert opts["trt_profile_max_shapes"] == "x:32x3x224x224"
    assert (cache_dir / "bs32").is_dir()


def test_predict_hf_classifier_trt_softmax_and_labels() -> None:
    class _FakeSession:
        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            arr = feed["pixel_values"]
            assert arr.shape == (2, 3, 224, 224)
            # Logits strongly favouring class 1 ("real_life") for img 0 and class 0 ("anime") for img 1
            return [np.array([[0.0, 4.0], [3.0, 0.0]], dtype=np.float32)]

    trt = trt_utils.HfClassifierTrt(
        session=_FakeSession(),
        input_name="pixel_values",
        output_name="logits",
        id2label={0: "anime", 1: "real_life"},
        width=224,
        height=224,
        do_center_crop=False,
        rescale_factor=1.0 / 255.0,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    imgs = [Image.new("RGB", (64, 64), (10, 20, 30)), Image.new("RGB", (64, 64), (200, 100, 50))]
    preds = trt_utils.predict_hf_classifier_trt(trt, imgs)

    assert len(preds) == 2
    assert preds[0][0]["label"] == "real_life"
    assert preds[0][0]["score"] > 0.95
    assert preds[0][0]["score"] + preds[0][1]["score"] == pytest.approx(1.0)
    assert preds[1][0]["label"] == "anime"
    assert preds[1][0]["score"] > 0.90


def test_cafe_style_and_nsfw_scorers_use_trt_when_loaded(tmp_path: Path) -> None:
    from takeout_rater.scoring.scorers.cafe_style import CafeStyleScorer
    from takeout_rater.scoring.scorers.nsfw import NSFWScorer

    img_path = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 64), (120, 130, 140)).save(img_path, "JPEG")

    class _FakeStyleSession:
        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            n = feed["pixel_values"].shape[0]
            return [np.tile(np.array([[0.0, 5.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))]

    style_scorer = CafeStyleScorer()
    style_scorer._trt = trt_utils.HfClassifierTrt(
        session=_FakeStyleSession(),
        input_name="pixel_values",
        output_name="logits",
        id2label={0: "anime", 1: "real_life", 2: "3d", 3: "manga_like", 4: "other"},
        width=224,
        height=224,
        do_center_crop=False,
        rescale_factor=1.0 / 255.0,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    style_out = style_scorer.score_batch([img_path])
    assert len(style_out) == 1
    assert style_out[0]["real_life"] > 0.95
    style_scorer.close()
    assert style_scorer._trt is None

    class _FakeNsfwSession:
        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            n = feed["pixel_values"].shape[0]
            return [np.tile(np.array([[4.0, 0.0]], dtype=np.float32), (n, 1))]

    nsfw_scorer = NSFWScorer()
    nsfw_scorer._trt = trt_utils.HfClassifierTrt(
        session=_FakeNsfwSession(),
        input_name="pixel_values",
        output_name="logits",
        id2label={0: "normal", 1: "nsfw"},
        width=224,
        height=224,
        do_center_crop=False,
        rescale_factor=1.0 / 255.0,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    nsfw_out = nsfw_scorer.score_batch([img_path])
    assert len(nsfw_out) == 1
    assert nsfw_out[0]["nsfw"] < 0.05
    nsfw_scorer.close()
    assert nsfw_scorer._trt is None


def test_face_quality_onnx_providers_prefers_tensorrt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from takeout_rater.scoring.scorers import face_quality

    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    )
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(trt_utils, "preload_ort_dlls", lambda: None)
    monkeypatch.setattr(trt_utils, "scorer_accelerator", lambda: "tensorrt")
    monkeypatch.setattr("takeout_rater.config.get_model_cache_dir", lambda sub: tmp_path / sub)

    providers = face_quality._onnx_providers(use_tensorrt=True)
    assert isinstance(providers[0], tuple)
    assert providers[0][0] == "TensorrtExecutionProvider"
    assert providers[1] == "CUDAExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"
    assert face_quality._has_gpu_provider(providers) is True

    cuda_only = face_quality._onnx_providers(use_tensorrt=False)
    assert cuda_only == ["CUDAExecutionProvider", "CPUExecutionProvider"]
