"""Shared CLIP ViT-L/14 backbone singleton.

Both :class:`AestheticScorer` and :class:`CLIPIQAScorer` use the same CLIP
ViT-L/14 backbone (``open_clip`` with ``openai`` weights).  Loading it
costs ~900 MB of RAM and takes a few seconds on CPU.  This module provides
a lazy singleton so the backbone is loaded at most once per process,
regardless of how many consumers need it.

Usage::

    model, preprocess, tokenizer, device = get_clip_model()
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from takeout_rater import gpu_idle

# ---------------------------------------------------------------------------
# Model identifiers — must match the values used by the scorers.
# ---------------------------------------------------------------------------

CLIP_MODEL_NAME = "ViT-L-14"
CLIP_PRETRAINED = "openai"
EMBEDDING_DIM = 768
CLIP_IMAGE_INPUT_NAME = "image"
CLIP_IMAGE_OUTPUT_NAME = "embedding"
CLIP_IMAGE_SIZE = 224
CLIP_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def _ort_log_severity_from_env() -> int | None:
    """Return ONNX Runtime's logger severity from the local debug env var.

    ONNX Runtime uses 0=verbose, 1=info, 2=warning, 3=error, 4=fatal.
    """

    value = os.environ.get("TAKEOUT_RATER_ORT_VERBOSE", "1").strip().lower()
    if value in {"0", "false", "off", "none", "quiet"}:
        return None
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
    return 1


# ---------------------------------------------------------------------------
# Module-level lazy singleton
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_clip_model: Any = None
_preprocess: Any = None
_tokenizer: Any = None
_device: Any = None
_offloaded = False


def get_clip_model() -> tuple[Any, Any, Any, Any]:
    """Return ``(model, preprocess, tokenizer, device)`` for CLIP ViT-L/14.

    The model is loaded lazily on the first call and cached for the lifetime
    of the process.  Subsequent calls return the cached objects immediately,
    after moving the model back to the GPU if it was released while idle.

    Returns:
        A 4-tuple of ``(clip_model, preprocess, tokenizer, device)`` where

        - *clip_model* is the ``open_clip`` model in eval mode,
        - *preprocess* is the image-preprocessing transform,
        - *tokenizer* is the text tokenizer callable, and
        - *device* is the :class:`torch.device` the model lives on.
    """
    global _clip_model, _preprocess, _tokenizer, _device, _offloaded  # noqa: PLW0603

    gpu_idle.mark_used()
    if _clip_model is not None and not _offloaded:
        return _clip_model, _preprocess, _tokenizer, _device

    with _lock:
        # Double-check after acquiring the lock.
        if _clip_model is not None:
            if _offloaded:
                _clip_model.to(_device)
                _offloaded = False
            return _clip_model, _preprocess, _tokenizer, _device

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import open_clip
            import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, force_quick_gelu=True
        )
        model.eval()
        model.to(device)

        tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

        _clip_model = model
        _offloaded = False
        _preprocess = preprocess
        _tokenizer = tokenizer
        _device = device

    return _clip_model, _preprocess, _tokenizer, _device


def release_gpu_memory() -> bool:
    """Move the cached model to system RAM until it is next requested.

    Returns ``False`` without waiting if a model is being loaded.
    """
    global _offloaded  # noqa: PLW0603
    if not _lock.acquire(blocking=False):
        return False
    try:
        if _clip_model is not None and _device.type == "cuda" and not _offloaded:
            _clip_model.cpu()
            _offloaded = True
    finally:
        _lock.release()
    return True


def export_clip_image_onnx(cache_dir: Path) -> Path:
    """Export the shared CLIP image encoder to ONNX and return its path.

    The exported graph accepts a preprocessed image tensor shaped
    ``[batch, 3, 224, 224]`` and returns unnormalised image embeddings.  The
    caller is responsible for L2-normalising embeddings to match the Torch
    indexing path.
    """

    import contextlib
    import io
    import logging
    import warnings

    import torch

    model, _preprocess, _tokenizer, device = get_clip_model()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "clip_vit_l_14_openai_image_encoder_opset18.onnx"
    if path.exists():
        return path
    tmp_path = path.with_suffix(".tmp.onnx")

    class _ImageEncoderWrapper(torch.nn.Module):
        def __init__(self, clip_model: Any) -> None:
            super().__init__()
            self.clip_model = clip_model

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return self.clip_model.encode_image(image)

    wrapper = _ImageEncoderWrapper(model).eval().to(device)
    dummy = torch.zeros(1, 3, 224, 224, device=device)
    export_output = io.StringIO()
    mha_backend = getattr(getattr(torch.backends, "mha", None), "set_fastpath_enabled", None)
    old_mha_fastpath = (
        torch.backends.mha.get_fastpath_enabled() if mha_backend is not None else None
    )
    try:
        if mha_backend is not None:
            mha_backend(False)
        with (
            torch.inference_mode(),
            warnings.catch_warnings(),
            contextlib.redirect_stdout(export_output),
            contextlib.redirect_stderr(export_output),
        ):
            warnings.simplefilter("ignore")
            torch.onnx.export(
                wrapper,
                (dummy,),
                tmp_path,
                input_names=[CLIP_IMAGE_INPUT_NAME],
                output_names=[CLIP_IMAGE_OUTPUT_NAME],
                dynamic_axes={
                    CLIP_IMAGE_INPUT_NAME: {0: "batch"},
                    CLIP_IMAGE_OUTPUT_NAME: {0: "batch"},
                },
                opset_version=18,
                dynamo=False,
            )
    except Exception:
        tmp_path.unlink(missing_ok=True)
        captured = export_output.getvalue().strip()
        if captured:
            logging.getLogger(__name__).debug(
                "Captured ONNX exporter output before failure:\n%s",
                captured[-8000:],
            )
        raise
    finally:
        if mha_backend is not None and old_mha_fastpath is not None:
            mha_backend(old_mha_fastpath)
    tmp_path.replace(path)
    return path


def preprocess_clip_image_fast(image: object) -> Any:
    """Preprocess a PIL image for the hard-coded OpenAI CLIP ViT-L/14 model.

    The indexing pipeline already works with small thumbnail images, so using
    the full OpenCLIP torchvision transform adds avoidable overhead.  This
    helper preserves the same input contract: RGB image, bicubic center crop to
    224 px, convert to CHW float tensor in [0, 1], then apply OpenAI CLIP
    normalization.
    """

    import numpy as np
    import torch
    from PIL import Image, ImageOps

    resampling = Image.Resampling.BICUBIC
    if image.mode != "RGB":  # type: ignore[union-attr]
        image = image.convert("RGB")  # type: ignore[union-attr]
    image = ImageOps.fit(
        image,  # type: ignore[arg-type]
        (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE),
        method=resampling,
        centering=(0.5, 0.5),
    )
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(CLIP_IMAGE_MEAN, dtype=np.float32)) / np.asarray(
        CLIP_IMAGE_STD, dtype=np.float32
    )
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def get_clip_onnx_session(
    cache_dir: Path,
    accelerator: str = "auto",
    max_batch_size: int = 128,
) -> tuple[Any, Any, list[str]] | None:
    """Return ``(session, preprocess, active_providers)`` for ONNX CLIP image inference.

    ``accelerator`` accepts ``"auto"``, ``"tensorrt"``, ``"onnx"``/``"cuda"``,
    or ``"torch"``.  ``"auto"`` uses ONNX Runtime CUDA when available but does
    not try TensorRT, because TensorRT engine builds are hardware/install
    sensitive and can emit noisy provider logs.  ``None`` is returned when ONNX
    Runtime is unavailable or when ``accelerator`` explicitly selects Torch.

    ``max_batch_size`` configures the explicit TensorRT dynamic-shape
    optimization profile (``1..max_batch_size``) so one cached ``.engine`` file
    handles every batch size (partial first batches, full batches, OOM-halved
    batches, and trailing batches) without triggering mid-run rebuilds.
    """

    log = logging.getLogger(__name__)
    if accelerator == "torch":
        return None

    try:
        import onnxruntime as ort
    except ImportError:
        log.info("ONNX Runtime is not installed; using Torch CLIP")
        return None
    preload_dlls = getattr(ort, "preload_dlls", None)
    if preload_dlls is not None:
        try:
            preload_dlls()
        except Exception:  # noqa: BLE001
            log.debug("Could not preload ONNX Runtime CUDA DLLs", exc_info=True)
    ort_log_severity = _ort_log_severity_from_env()
    if ort_log_severity is not None:
        try:
            ort.set_default_logger_severity(ort_log_severity)
        except Exception:  # noqa: BLE001
            log.debug("Could not set ONNX Runtime default logger severity", exc_info=True)

    available = set(ort.get_available_providers())
    log.info("ONNX Runtime providers available for CLIP: %s", ", ".join(sorted(available)))
    if accelerator == "auto" and "CUDAExecutionProvider" not in available:
        log.info("ONNX Runtime CUDA provider is unavailable; using Torch CLIP")
        return None

    _model, preprocess, _tokenizer, _device = get_clip_model()
    onnx_path = export_clip_image_onnx(cache_dir)
    providers: list[Any] = []

    max_batch = max(1, int(max_batch_size))
    trt_timing_cache_dir = cache_dir / "tensorrt"
    trt_engine_cache_dir = trt_timing_cache_dir / f"bs{max_batch}"
    if accelerator == "tensorrt" and "TensorrtExecutionProvider" in available:
        trt_options: dict[str, Any] = {
            "device_id": 0,
            "trt_fp16_enable": True,
            "trt_profile_min_shapes": (
                f"{CLIP_IMAGE_INPUT_NAME}:1x3x{CLIP_IMAGE_SIZE}x{CLIP_IMAGE_SIZE}"
            ),
            "trt_profile_opt_shapes": (
                f"{CLIP_IMAGE_INPUT_NAME}:{max_batch}x3x{CLIP_IMAGE_SIZE}x{CLIP_IMAGE_SIZE}"
            ),
            "trt_profile_max_shapes": (
                f"{CLIP_IMAGE_INPUT_NAME}:{max_batch}x3x{CLIP_IMAGE_SIZE}x{CLIP_IMAGE_SIZE}"
            ),
        }
        try:
            trt_engine_cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning(
                "CLIP TensorRT engine cache disabled; cannot create %s: %s",
                trt_engine_cache_dir,
                exc,
            )
        else:
            trt_options.update(
                {
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(trt_engine_cache_dir),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(trt_timing_cache_dir),
                }
            )
            cached_engines = list(trt_engine_cache_dir.glob("*.engine"))
            if cached_engines:
                log.info(
                    "CLIP TensorRT engine cache found (%d engine file(s)) in %s",
                    len(cached_engines),
                    trt_engine_cache_dir,
                )
            else:
                log.info(
                    "CLIP TensorRT engine cache empty in %s "
                    "(first batch will build and save engine for batch sizes 1..%d)",
                    trt_engine_cache_dir,
                    max_batch,
                )
        if os.environ.get("TAKEOUT_RATER_TRT_DETAILED_LOGS", "0") != "0":
            trt_options["trt_detailed_build_log"] = True
            trt_options["trt_dump_subgraphs"] = True
        providers.append(("TensorrtExecutionProvider", trt_options))
    elif accelerator == "tensorrt":
        log.warning(
            "TensorRT accelerator was requested, but TensorrtExecutionProvider is unavailable; "
            "available providers: %s",
            ", ".join(sorted(available)),
        )
    if accelerator in {"auto", "tensorrt", "onnx", "cuda"} and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    log.info("Creating CLIP ONNX Runtime session with providers: %s", providers)

    session_options = ort.SessionOptions()
    if ort_log_severity is not None:
        session_options.log_severity_level = ort_log_severity
        session_options.log_verbosity_level = 0
        log.info(
            "ONNX Runtime logging for CLIP is enabled at severity %d "
            "(set TAKEOUT_RATER_ORT_VERBOSE=0 to silence ORT logs)",
            ort_log_severity,
        )

    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=providers,
        )
    except Exception:
        log.warning("CLIP ONNX Runtime session creation failed", exc_info=True)
        return None
    log.info("CLIP ONNX Runtime active providers: %s", ", ".join(session.get_providers()))
    return session, preprocess, list(session.get_providers())


def is_available() -> bool:
    """Return ``True`` when required CLIP dependencies are installed."""
    from takeout_rater.scoring.scorers.base import modules_available

    return modules_available("open_clip", "PIL", "torch")
