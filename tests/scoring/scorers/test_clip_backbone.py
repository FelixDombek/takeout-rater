"""Tests for CLIP ONNX/TensorRT session caching and profile configuration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from takeout_rater.scoring.scorers import clip_backbone


def _install_fake_ort(
    monkeypatch: pytest.MonkeyPatch,
    available_providers: list[str],
    captured: dict[str, object],
) -> None:
    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.log_severity_level = 2
            self.log_verbosity_level = 0

    class _FakeInferenceSession:
        def __init__(
            self, path: str, sess_options: object = None, providers: object = None
        ) -> None:
            captured["path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers

        def get_providers(self) -> list[str]:
            return list(available_providers)

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: list(available_providers),
        set_default_logger_severity=lambda _level: None,
        preload_dlls=lambda: captured.__setitem__("preloaded", True),
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeInferenceSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)


def test_get_clip_onnx_session_tensorrt_creates_cache_and_sets_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    # DLLs are preloaded once per process; make this test see that happen.
    monkeypatch.setattr("takeout_rater.scoring.scorers.trt_utils._dlls_preloaded", False)
    _install_fake_ort(
        monkeypatch,
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        captured,
    )
    onnx_file = tmp_path / "clip.onnx"
    onnx_file.write_bytes(b"fake")
    monkeypatch.setattr(
        clip_backbone, "get_clip_model", lambda: (object(), object(), object(), "cuda")
    )
    monkeypatch.setattr(clip_backbone, "export_clip_image_onnx", lambda _dir: onnx_file)

    result = clip_backbone.get_clip_onnx_session(
        tmp_path, accelerator="tensorrt", max_batch_size=96
    )

    assert result is not None
    assert captured.get("preloaded") is True
    providers = captured["providers"]
    assert isinstance(providers, list)
    trt_name, trt_opts = providers[0]
    assert trt_name == "TensorrtExecutionProvider"

    expected_timing_dir = tmp_path / "tensorrt"
    expected_engine_dir = expected_timing_dir / "bs96"
    assert expected_engine_dir.is_dir()

    assert trt_opts["device_id"] == 0
    assert trt_opts["trt_fp16_enable"] is True
    assert trt_opts["trt_engine_cache_enable"] is True
    assert trt_opts["trt_engine_cache_path"] == str(expected_engine_dir)
    assert trt_opts["trt_timing_cache_enable"] is True
    assert trt_opts["trt_timing_cache_path"] == str(expected_timing_dir)
    assert trt_opts["trt_profile_min_shapes"] == "image:1x3x224x224"
    assert trt_opts["trt_profile_opt_shapes"] == "image:96x3x224x224"
    assert trt_opts["trt_profile_max_shapes"] == "image:96x3x224x224"


def test_get_clip_onnx_session_tensorrt_disables_cache_if_mkdir_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    _install_fake_ort(
        monkeypatch,
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        captured,
    )
    onnx_file = tmp_path / "clip.onnx"
    onnx_file.write_bytes(b"fake")
    monkeypatch.setattr(
        clip_backbone, "get_clip_model", lambda: (object(), object(), object(), "cuda")
    )
    monkeypatch.setattr(clip_backbone, "export_clip_image_onnx", lambda _dir: onnx_file)

    def _fail_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(Path, "mkdir", _fail_mkdir)

    result = clip_backbone.get_clip_onnx_session(
        tmp_path, accelerator="tensorrt", max_batch_size=64
    )

    assert result is not None
    providers = captured["providers"]
    assert isinstance(providers, list)
    trt_name, trt_opts = providers[0]
    assert trt_name == "TensorrtExecutionProvider"
    assert "trt_engine_cache_enable" not in trt_opts
    assert "trt_timing_cache_enable" not in trt_opts
    # Dynamic profiles are still configured even without a writable cache directory.
    assert trt_opts["trt_profile_min_shapes"] == "image:1x3x224x224"
    assert trt_opts["trt_profile_opt_shapes"] == "image:64x3x224x224"
    assert trt_opts["trt_profile_max_shapes"] == "image:64x3x224x224"
