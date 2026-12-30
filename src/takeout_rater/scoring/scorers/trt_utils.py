"""Shared ONNX export and TensorRT Execution Provider helpers for scorers and backbones.

Centralises DLL preloading, TensorRT engine/timing cache layout under
``~/.takeout_rater/cache/<subdir>/tensorrt/``, atomic ONNX export, CUDA I/O
binding, and safe fallback when TensorRT is unavailable or disabled.

Set ``TAKEOUT_RATER_SCORER_ACCELERATOR=torch`` (or ``cuda`` / ``cpu``) to
disable TensorRT for scorers/backbones and force the PyTorch/CUDA path.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)
_dlls_preloaded = False


def preload_ort_dlls() -> None:
    """Let ONNX Runtime find CUDA/cuDNN/TensorRT DLLs shipped by GPU packages.

    Call this before creating any GPU session.  It imports torch first, so that
    torch's CUDA and cuDNN DLLs are the ones in the process: ONNX Runtime's
    directory can hold another cuDNN version under the same file names, and
    once that is loaded ``import torch`` fails with ``WinError 127``.
    """
    global _dlls_preloaded  # noqa: PLW0603
    if _dlls_preloaded:
        return
    try:
        import onnxruntime as ort
    except ImportError:
        return
    # Also waits for an import that another thread has started but not finished;
    # ort.preload_dlls() would take that one for done and skip its DLLs.
    from takeout_rater.scoring.scorers.base import ml_import_lock

    with contextlib.suppress(Exception), ml_import_lock():
        import torch  # noqa: F401
    # On Windows, nvinfer_10.dll dynamically loads its builder resource DLLs
    # (e.g. nvinfer_builder_resource_sm75_10.dll) from onnxruntime/capi when
    # building a new engine.  If torch was already imported (e.g. during ONNX
    # export), ort.preload_dlls() skips DLL setup, so register capi explicitly.
    ort_file = getattr(ort, "__file__", None)
    if os.name == "nt" and ort_file:
        capi_dir = Path(ort_file).parent / "capi"
        if capi_dir.is_dir():
            capi_str = str(capi_dir)
            add_dll_dir = getattr(os, "add_dll_directory", None)
            if callable(add_dll_dir):
                with contextlib.suppress(OSError):
                    add_dll_dir(capi_str)
            current_path = os.environ.get("PATH", "")
            if capi_str.lower() not in current_path.lower().split(os.pathsep):
                os.environ["PATH"] = f"{capi_str}{os.pathsep}{current_path}"
    preload_fn = getattr(ort, "preload_dlls", None)
    if preload_fn is not None:
        with contextlib.suppress(Exception):
            preload_fn()
    _dlls_preloaded = True


def _ort_log_severity_from_env() -> int | None:
    """Return ONNX Runtime log severity from ``TAKEOUT_RATER_ORT_VERBOSE``."""
    raw = os.environ.get("TAKEOUT_RATER_ORT_VERBOSE")
    if raw is None:
        return 3  # errors only by default to avoid noisy warning spam
    value = raw.strip().lower()
    if value in {"0", "false", "off", "none", "quiet"}:
        return 3
    if value in {"1", "info"}:
        return 1
    if value in {"2", "warn", "warning"}:
        return 2
    if value in {"3", "error"}:
        return 3
    if value in {"4", "fatal"}:
        return 4
    if value in {"debug", "verbose", "trace"}:
        return 0
    return 3


def is_tensorrt_available() -> bool:
    """Return ``True`` when ONNX Runtime exposes ``TensorrtExecutionProvider``."""
    preload_ort_dlls()
    try:
        import onnxruntime as ort

        return "TensorrtExecutionProvider" in ort.get_available_providers()
    except Exception:  # noqa: BLE001
        return False


def use_fp16() -> bool:
    """Return whether FP16 precision is enabled in the Setup performance settings."""
    try:
        from takeout_rater.config import get_performance_settings

        return bool(get_performance_settings().get("clip_fp16", True))
    except Exception:  # noqa: BLE001
        return True


def scorer_accelerator() -> str:
    """Return the active scorer accelerator: ``"tensorrt"`` or ``"torch"``.

    Resolution order:
    1. ``TAKEOUT_RATER_SCORER_ACCELERATOR`` env var (if set):
       - ``"torch"``, ``"cuda"``, ``"cpu"``, ``"off"``, ``"false"``, ``"0"``:
         disables TensorRT for scorers.
       - ``"auto"`` or ``"tensorrt"``: uses TensorRT when available.
    2. Persisted Setup setting ``performance.accelerator`` (``"tensorrt"`` or
       ``"cuda"``), defaulting to ``"tensorrt"``.
    """
    raw = os.environ.get("TAKEOUT_RATER_SCORER_ACCELERATOR", "").strip().lower()
    if raw:
        if raw in {"torch", "cuda", "cpu", "off", "false", "0"}:
            return "torch"
        return "tensorrt" if is_tensorrt_available() else "torch"

    try:
        from takeout_rater.config import get_performance_settings

        configured = str(get_performance_settings().get("accelerator", "tensorrt")).strip().lower()
        if configured == "cuda":
            return "torch"
    except Exception:  # noqa: BLE001
        pass

    return "tensorrt" if is_tensorrt_available() else "torch"


def build_trt_provider_entry(
    cache_dir: Path,
    *,
    engine_subdir: str | None = None,
    min_shapes: str | None = None,
    opt_shapes: str | None = None,
    max_shapes: str | None = None,
    fp16: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Build a ``("TensorrtExecutionProvider", options)`` entry with disk caches.

    Timing caches are shared at ``cache_dir`` (or ``cache_dir / "tensorrt"``);
    when *engine_subdir* is given, engine files live in ``cache_dir / engine_subdir``
    so per-batch-size profiles never collide while sharing timing measurements.
    """
    options: dict[str, Any] = {
        "device_id": 0,
        "trt_fp16_enable": fp16,
    }
    if min_shapes and opt_shapes and max_shapes:
        options["trt_profile_min_shapes"] = min_shapes
        options["trt_profile_opt_shapes"] = opt_shapes
        options["trt_profile_max_shapes"] = max_shapes

    engine_dir = cache_dir / engine_subdir if engine_subdir else cache_dir
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _log.warning("TensorRT cache disabled; cannot create %s: %s", engine_dir, exc)
    else:
        options.update(
            {
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(engine_dir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache_dir),
            }
        )
    if os.environ.get("TAKEOUT_RATER_TRT_DETAILED_LOGS", "0") != "0":
        options["trt_detailed_build_log"] = True
        options["trt_dump_subgraphs"] = True
    return ("TensorrtExecutionProvider", options)


def export_onnx_cached(
    module: Any,
    dummy_input: Any,
    onnx_path: Path,
    *,
    input_name: str,
    output_name: str,
    opset_version: int = 18,
) -> Path:
    """Export *module* to *onnx_path* once (atomically) with dynamic batch axis 0."""
    if onnx_path.is_file() and onnx_path.stat().st_size > 0:
        return onnx_path

    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = onnx_path.with_suffix(".onnx.tmp")
    export_output = io.StringIO()

    mha_backend = getattr(torch.backends.mha, "set_fastpath_enabled", None)
    mha_get = getattr(torch.backends.mha, "get_fastpath_enabled", None)
    old_mha = mha_get() if callable(mha_get) else None
    try:
        if callable(mha_backend) and old_mha is not None:
            mha_backend(False)
        with (
            torch.inference_mode(),
            warnings.catch_warnings(),
            contextlib.redirect_stdout(export_output),
            contextlib.redirect_stderr(export_output),
        ):
            warnings.simplefilter("ignore")
            torch.onnx.export(
                module,
                (dummy_input,),
                str(tmp_path),
                input_names=[input_name],
                output_names=[output_name],
                dynamic_axes={
                    input_name: {0: "batch"},
                    output_name: {0: "batch"},
                },
                opset_version=opset_version,
                dynamo=False,
            )
    except Exception:
        tmp_path.unlink(missing_ok=True)
        captured = export_output.getvalue().strip()
        if captured:
            _log.debug("Captured ONNX export output before failure:\n%s", captured[-4000:])
        raise
    finally:
        if callable(mha_backend) and old_mha is not None:
            mha_backend(old_mha)

    tmp_path.replace(onnx_path)
    return onnx_path


def create_trt_session(
    onnx_path: Path,
    cache_dir: Path,
    *,
    input_name: str,
    input_shape_chw: tuple[int, int, int],
    max_batch_size: int,
    fp16: bool | None = None,
) -> tuple[Any, list[str]] | None:
    """Create an ONNX Runtime TensorRT session with explicit ``1..max_batch_size`` profile.

    Returns ``(session, active_providers)`` when TensorRT actually activated,
    or ``None`` if TensorRT is unavailable or session creation failed (so the
    caller can fall back to its PyTorch/CUDA path cleanly).
    """
    preload_ort_dlls()
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    available = set(ort.get_available_providers())
    if "TensorrtExecutionProvider" not in available:
        return None

    severity = _ort_log_severity_from_env()
    if severity is not None:
        with contextlib.suppress(Exception):
            ort.set_default_logger_severity(severity)

    c, h, w = input_shape_chw
    max_bs = max(1, int(max_batch_size))
    use_half = use_fp16() if fp16 is None else fp16
    trt_cache_root = cache_dir / "tensorrt"
    trt_entry = build_trt_provider_entry(
        trt_cache_root,
        engine_subdir=f"bs{max_bs}" if use_half else f"bs{max_bs}_fp32",
        min_shapes=f"{input_name}:1x{c}x{h}x{w}",
        opt_shapes=f"{input_name}:{max_bs}x{c}x{h}x{w}",
        max_shapes=f"{input_name}:{max_bs}x{c}x{h}x{w}",
        fp16=use_half,
    )
    providers: list[Any] = [trt_entry]
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")

    session_options = ort.SessionOptions()
    if severity is not None:
        session_options.log_severity_level = severity
        session_options.log_verbosity_level = 0

    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=providers,
        )
    except Exception:  # noqa: BLE001
        _log.warning("TensorRT session creation failed for %s", onnx_path.name, exc_info=True)
        return None

    active = list(session.get_providers())
    if "TensorrtExecutionProvider" not in active:
        _log.warning(
            "TensorRT was not activated for %s (active=%s); falling back",
            onnx_path.name,
            active,
        )
        return None
    _log.info("TensorRT session ready for %s (bs<=%d, active=%s)", onnx_path.name, max_bs, active)
    return session, active


def run_trt_session(
    session: Any,
    input_name: str,
    output_name: str,
    tensor: Any,
) -> Any:
    """Run *session* on a contiguous float32 torch Tensor or numpy array.

    Uses CUDA I/O binding when *tensor* is a CUDA torch Tensor to avoid a
    GPU→CPU→GPU round-trip; falls back to CPU-input ``session.run()`` otherwise.
    Returns the output numpy array on CPU.
    """
    import numpy as np

    is_torch_cuda = hasattr(tensor, "is_cuda") and bool(tensor.is_cuda)
    if is_torch_cuda:
        try:
            import torch

            cuda_t = tensor.contiguous()
            # Synchronize PyTorch's producer stream before handing the raw
            # device pointer to ONNX Runtime's separate compute stream.
            torch.cuda.current_stream(cuda_t.device).synchronize()
            io_binding = session.io_binding()
            io_binding.bind_input(
                name=input_name,
                device_type="cuda",
                device_id=int(cuda_t.device.index or 0),
                element_type=np.float32,
                shape=tuple(cuda_t.shape),
                buffer_ptr=cuda_t.data_ptr(),
            )
            io_binding.bind_output(output_name, "cpu")
            session.run_with_iobinding(io_binding)
            return io_binding.copy_outputs_to_cpu()[0]
        except Exception:  # noqa: BLE001
            _log.debug("TensorRT CUDA I/O binding failed; falling back to CPU input", exc_info=True)

    arr = (
        tensor.detach().cpu().float().numpy()
        if hasattr(tensor, "detach")
        else np.asarray(tensor, dtype=np.float32)
    )
    return session.run(None, {input_name: arr})[0]


@dataclass
class HfClassifierTrt:
    """Cached TensorRT session + preprocessing metadata for a HuggingFace image classifier."""

    session: Any
    input_name: str
    output_name: str
    id2label: dict[int, str]
    width: int
    height: int
    do_center_crop: bool
    rescale_factor: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def _extract_hw(size_obj: Any, default: int = 224) -> tuple[int, int]:
    if isinstance(size_obj, dict):
        if "height" in size_obj and "width" in size_obj:
            return int(size_obj["width"]), int(size_obj["height"])
        if "shortest_edge" in size_obj:
            edge = int(size_obj["shortest_edge"])
            return edge, edge
    if isinstance(size_obj, int):
        return size_obj, size_obj
    return default, default


def load_hf_classifier_trt(
    hf_model_id: str,
    cache_dir: Path,
    *,
    max_batch_size: int = 32,
) -> HfClassifierTrt | None:
    """Load (or export & cache) a HuggingFace image classifier as a TensorRT FP16 session.

    Metadata (``id2label``, resize/crop dimensions, mean/std) is saved alongside
    the ONNX graph in ``meta.json`` so subsequent runs never load the PyTorch
    checkpoint.  Returns ``None`` if TensorRT is unavailable or setup fails.
    """
    if scorer_accelerator() != "tensorrt":
        return None

    onnx_path = cache_dir / "classifier_opset18.onnx"
    meta_path = cache_dir / "meta.json"
    input_name = "pixel_values"
    output_name = "logits"

    if not (onnx_path.is_file() and onnx_path.stat().st_size > 0 and meta_path.is_file()):
        try:
            from takeout_rater.scoring.scorers.base import ml_import_lock

            with ml_import_lock():
                import torch
                from transformers import AutoImageProcessor, AutoModelForImageClassification

            processor = AutoImageProcessor.from_pretrained(hf_model_id)
            model = AutoModelForImageClassification.from_pretrained(hf_model_id)
            model.eval()

            do_crop = bool(getattr(processor, "do_center_crop", False))
            crop_size = getattr(processor, "crop_size", None)
            if do_crop and crop_size:
                w, h = _extract_hw(crop_size)
            else:
                w, h = _extract_hw(getattr(processor, "size", 224))

            mean_raw = getattr(processor, "image_mean", [0.5, 0.5, 0.5])
            std_raw = getattr(processor, "image_std", [0.5, 0.5, 0.5])
            rescale = float(getattr(processor, "rescale_factor", 1.0 / 255.0))
            id2label_raw = getattr(model.config, "id2label", {})
            id2label = {str(int(k)): str(v) for k, v in id2label_raw.items()}

            class _LogitsWrapper(torch.nn.Module):
                def __init__(self, inner: Any) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, pixel_values: Any) -> Any:
                    return self.inner(pixel_values=pixel_values).logits

            dummy = torch.zeros((1, 3, h, w), dtype=torch.float32)
            export_onnx_cached(
                _LogitsWrapper(model),
                dummy,
                onnx_path,
                input_name=input_name,
                output_name=output_name,
            )
            meta = {
                "hf_model_id": hf_model_id,
                "width": w,
                "height": h,
                "do_center_crop": do_crop,
                "rescale_factor": rescale,
                "mean": [float(x) for x in mean_raw[:3]],
                "std": [float(x) for x in std_raw[:3]],
                "id2label": id2label,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del model, processor
        except Exception:  # noqa: BLE001
            _log.warning(
                "Could not export %s to ONNX for TensorRT; falling back to PyTorch",
                hf_model_id,
                exc_info=True,
            )
            return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        w = int(meta["width"])
        h = int(meta["height"])
        mean_list = meta["mean"]
        std_list = meta["std"]
        id2label_int = {int(k): str(v) for k, v in meta["id2label"].items()}
    except Exception:  # noqa: BLE001
        _log.warning("Invalid TensorRT metadata at %s; falling back to PyTorch", meta_path)
        return None

    session_info = create_trt_session(
        onnx_path,
        cache_dir,
        input_name=input_name,
        input_shape_chw=(3, h, w),
        max_batch_size=max_batch_size,
    )
    if session_info is None:
        return None
    session, _active = session_info
    return HfClassifierTrt(
        session=session,
        input_name=input_name,
        output_name=output_name,
        id2label=id2label_int,
        width=w,
        height=h,
        do_center_crop=bool(meta.get("do_center_crop", False)),
        rescale_factor=float(meta.get("rescale_factor", 1.0 / 255.0)),
        mean=(float(mean_list[0]), float(mean_list[1]), float(mean_list[2])),
        std=(float(std_list[0]), float(std_list[1]), float(std_list[2])),
    )


def predict_hf_classifier_trt(
    trt: HfClassifierTrt, images: list[Any]
) -> list[list[dict[str, Any]]]:
    """Run *trt* on a list of RGB PIL Images and return HuggingFace-style prediction lists."""
    import numpy as np
    from PIL import Image, ImageOps

    if not images:
        return []

    size = (trt.width, trt.height)
    arrays: list[Any] = []
    for img in images:
        if trt.do_center_crop:
            resized = ImageOps.fit(img, size, method=Image.Resampling.BILINEAR)
        else:
            resized = img.resize(size, resample=Image.Resampling.BILINEAR)
        arrays.append(np.asarray(resized, dtype=np.float32))

    batch = np.stack(arrays, axis=0) * np.float32(trt.rescale_factor)
    mean = np.asarray(trt.mean, dtype=np.float32)[None, None, None, :]
    std = np.asarray(trt.std, dtype=np.float32)[None, None, None, :]
    batch = (batch - mean) / std
    nchw = np.ascontiguousarray(np.transpose(batch, (0, 3, 1, 2)), dtype=np.float32)

    logits = np.asarray(
        run_trt_session(trt.session, trt.input_name, trt.output_name, nchw),
        dtype=np.float32,
    )
    # Numerically stable softmax along the class axis.
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)

    out: list[list[dict[str, Any]]] = []
    for row in probs:
        preds = [
            {"label": trt.id2label.get(i, str(i)), "score": float(p)}
            for i, p in enumerate(row.tolist())
        ]
        preds.sort(key=lambda d: d["score"], reverse=True)
        out.append(preds)
    return out
