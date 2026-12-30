"""Unit tests for shared TensorRT/ONNX scorer helpers and scorer TRT paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from takeout_rater.scoring.scorers import trt_utils


def test_scorer_accelerator_respects_env_and_setup_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trt_utils, "is_tensorrt_available", lambda: True)
    monkeypatch.delenv("TAKEOUT_RATER_SCORER_ACCELERATOR", raising=False)
    monkeypatch.setattr(
        "takeout_rater.config.get_performance_settings",
        lambda: {"accelerator": "tensorrt"},
    )
    assert trt_utils.scorer_accelerator() == "tensorrt"

    monkeypatch.setattr(
        "takeout_rater.config.get_performance_settings",
        lambda: {"accelerator": "cuda"},
    )
    assert trt_utils.scorer_accelerator() == "torch"

    # Env var overrides the saved Setup setting.
    monkeypatch.setenv("TAKEOUT_RATER_SCORER_ACCELERATOR", "tensorrt")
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


def test_cafe_style_scorer_uses_trt_when_loaded(tmp_path: Path) -> None:
    from takeout_rater.scoring.scorers.cafe_style import CafeStyleScorer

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


def test_run_trt_session_synchronizes_cuda_stream_before_iobinding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    events: list[str] = []

    class _FakeStream:
        def synchronize(self) -> None:
            events.append("sync")

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            current_stream=lambda dev: (events.append(f"stream:{dev.index}"), _FakeStream())[1]
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    class _FakeBinding:
        def bind_input(self, **kwargs: Any) -> None:
            events.append(f"bind_input:dev{kwargs['device_id']}")

        def bind_output(self, name: str, device: str) -> None:
            events.append(f"bind_output:{name}:{device}")

        def copy_outputs_to_cpu(self) -> list[np.ndarray]:
            return [np.array([[1.0, 2.0]], dtype=np.float32)]

    class _FakeSession:
        def io_binding(self) -> _FakeBinding:
            return _FakeBinding()

        def run_with_iobinding(self, _binding: Any) -> None:
            events.append("run")

    class _FakeCudaTensor:
        is_cuda = True
        shape = (1, 3, 224, 224)
        device = types.SimpleNamespace(index=0)

        def contiguous(self) -> _FakeCudaTensor:
            return self

        def data_ptr(self) -> int:
            return 123456

    out = trt_utils.run_trt_session(_FakeSession(), "x", "y", _FakeCudaTensor())
    assert out.shape == (1, 2)
    assert events.index("sync") < events.index("run")


def test_siglip2_trt_session_does_not_deadlock_when_singleton_uninitialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from takeout_rater.scoring.scorers import siglip2_backbone

    monkeypatch.setattr(siglip2_backbone, "_model", None)
    monkeypatch.setattr(siglip2_backbone, "_preprocess", None)
    monkeypatch.setattr(siglip2_backbone, "_tokenizer", None)
    monkeypatch.setattr(siglip2_backbone, "_device", None)
    monkeypatch.setattr(siglip2_backbone, "_trt_sessions", {})

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda *_a, **_kw: (
            types.SimpleNamespace(eval=lambda: None, half=lambda: None, to=lambda _d: None),
            None,
            object(),
        ),
        get_tokenizer=lambda *_a, **_kw: object(),
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda name: types.SimpleNamespace(type=name),
    )
    monkeypatch.setitem(__import__("sys").modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setattr(trt_utils, "scorer_accelerator", lambda: "tensorrt")

    onnx_dir = tmp_path / "onnxruntime-siglip2"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / siglip2_backbone.SIGLIP2_ONNX_FILENAME).write_bytes(b"fake-onnx")
    monkeypatch.setattr("takeout_rater.config.get_model_cache_dir", lambda _sub: onnx_dir)

    seen_fp16: list[bool | None] = []

    def _fake_create_trt(*_a: Any, **kw: Any) -> tuple[object, list[str]]:
        seen_fp16.append(kw.get("fp16"))
        return (object(), ["TensorrtExecutionProvider"])

    monkeypatch.setattr(trt_utils, "create_trt_session", _fake_create_trt)
    monkeypatch.setattr(trt_utils, "use_fp16", lambda: True)
    monkeypatch.setattr(
        siglip2_backbone,
        "get_siglip2_model",
        lambda: (_ for _ in ()).throw(AssertionError("TRT must not load PyTorch model")),
    )
    res_fp16 = siglip2_backbone.get_siglip2_trt_session(max_batch_size=16)
    assert res_fp16 is not None

    # Toggling FP16 off in Setup must NOT reuse the FP16 session and must fall
    # back to PyTorch (returning None) to avoid TensorRT 10.16's FP32 dynamic-batch
    # cross-sample corruption on self-attention + AttentionPoolLatent graphs.
    monkeypatch.setattr(trt_utils, "use_fp16", lambda: False)
    res_fp32 = siglip2_backbone.get_siglip2_trt_session(max_batch_size=16)
    assert res_fp32 is None
    assert seen_fp16 == [True]
    siglip2_backbone.clear_siglip2_trt_sessions()


def test_siglip2_onnx_wrapper_matches_timm_and_avoids_5d_transpose(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    timm_pool = pytest.importorskip("timm.layers.attention_pool")
    timm_vit = pytest.importorskip("timm.models.vision_transformer")

    from takeout_rater.scoring.scorers import siglip2_backbone

    torch.manual_seed(0)

    class _MiniTrunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = torch.nn.Conv2d(3, 32, kernel_size=4, stride=4)
            self.pos_embed = torch.nn.Parameter(torch.randn(1, 16, 32) * 0.02)
            self.patch_drop = torch.nn.Identity()
            self.norm_pre = torch.nn.Identity()
            self.blocks = torch.nn.ModuleList(
                [timm_vit.Block(dim=32, num_heads=4, mlp_ratio=2.0, qkv_bias=True)]
            )
            self.norm = torch.nn.LayerNorm(32)
            self.attn_pool = timm_pool.AttentionPoolLatent(
                in_features=32, num_heads=4, mlp_ratio=2.0, feat_size=None
            )
            self.fc_norm = torch.nn.Identity()
            self.head = torch.nn.Identity()

        def _pos_embed(self, x: Any) -> Any:
            return x.flatten(2).transpose(1, 2) + self.pos_embed

        def forward(self, x: Any) -> Any:
            x = self._pos_embed(self.patch_embed(x))
            x = self.norm_pre(self.patch_drop(x))
            for blk in self.blocks:
                x = blk(x)
            x = self.attn_pool(self.norm(x))
            return self.head(self.fc_norm(x))

    class _MiniVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = _MiniTrunk()
            self.head = torch.nn.Sequential()

        def forward(self, x: Any) -> Any:
            return self.head(self.trunk(x))

    class _MiniModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _MiniVisual()

        def encode_image(self, x: Any) -> Any:
            return self.visual(x)

    mini = _MiniModel().eval()
    wrapper = siglip2_backbone._build_siglip2_onnx_wrapper(mini).eval()

    x = torch.randn(4, 3, 16, 16)
    with torch.no_grad():
        ref = mini.encode_image(x)
        ref = ref / ref.norm(dim=-1, keepdim=True)
        got = wrapper(x)
    assert torch.allclose(got, ref, atol=1e-5)

    onnx_path = tmp_path / "mini_siglip2.onnx"
    trt_utils.export_onnx_cached(
        wrapper,
        torch.zeros(1, 3, 16, 16),
        onnx_path,
        input_name="image",
        output_name="embedding",
    )
    model_proto = onnx.load(str(onnx_path))
    # Regression guard: no 5D Transpose (e.g. perm=[2,0,3,1,4]) which TensorRT
    # 10.x miscompiles on dynamic batch profiles.
    for node in model_proto.graph.node:
        if node.op_type == "Transpose":
            perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), [])
            assert len(perm) <= 4, f"Unexpected {len(perm)}D Transpose {node.name}: perm={perm}"


@pytest.mark.parametrize("fp16", [True, False])
def test_siglip2_torch_model_honors_requested_precision(
    monkeypatch: pytest.MonkeyPatch, fp16: bool
) -> None:
    torch = pytest.importorskip("torch")
    open_clip = pytest.importorskip("open_clip")

    from takeout_rater.scoring.scorers import siglip2_backbone

    class _FakeModel:
        def __init__(self) -> None:
            self.halved = False

        def eval(self) -> None:
            pass

        def half(self) -> _FakeModel:
            self.halved = True
            return self

        def to(self, _device: Any) -> None:
            pass

    for name in ("_model", "_preprocess", "_tokenizer", "_device"):
        monkeypatch.setattr(siglip2_backbone, name, None)
    monkeypatch.setattr(siglip2_backbone, "_model_fp16", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _create(*_a: Any, **_k: Any) -> tuple[_FakeModel, None, object]:
        # A cached model of the other precision must be released before loading.
        assert siglip2_backbone._model is None
        return _FakeModel(), None, object()

    monkeypatch.setattr(open_clip, "create_model_and_transforms", _create)
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda _name: object())
    monkeypatch.setattr(trt_utils, "use_fp16", lambda: fp16)

    first = siglip2_backbone.get_siglip2_model()[0]
    assert first.halved is fp16
    assert siglip2_backbone.get_siglip2_model()[0] is first

    other = siglip2_backbone.get_siglip2_model(fp16=not fp16)[0]
    assert other is not first
    assert other.halved is not fp16
