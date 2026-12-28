"""Shared SigLIP 2 backbone singleton (search only).

SigLIP 2 So400m/16 at 256 px (``open_clip`` with ``webli`` weights) is a much
stronger text-to-image retriever than OpenAI CLIP ViT-L/14 (about 56 vs 37
COCO text→image R@1 in the SigLIP 2 paper) and is multilingual, so queries in
German and other languages work.  It is used only for semantic search: the
LAION, cafe_style, clip_iqa and clip_vocab scorers stay on CLIP L/14 (see
:mod:`takeout_rater.scoring.scorers.clip_backbone`).

Usage::

    model, preprocess, tokenizer, device = get_siglip2_model()
"""

from __future__ import annotations

import functools
import logging
import threading
from typing import Any

SIGLIP2_MODEL_NAME = "ViT-SO400M-16-SigLIP2-256"
SIGLIP2_PRETRAINED = "webli"
SIGLIP2_EMBEDDING_DIM = 1152
SIGLIP2_IMAGE_SIZE = 256
SIGLIP2_IMAGE_INPUT_NAME = "image"
SIGLIP2_IMAGE_OUTPUT_NAME = "embedding"

_log = logging.getLogger(__name__)
_lock = threading.Lock()
_model: Any = None
_preprocess: Any = None
_tokenizer: Any = None
_device: Any = None
_trt_sessions: dict[tuple[int, bool], tuple[Any, Any]] = {}


def get_siglip2_model() -> tuple[Any, Any, Any, Any]:
    """Return ``(model, preprocess, tokenizer, device)`` for SigLIP 2.

    Loaded lazily on first call (weights are downloaded from the Hugging Face
    hub on first use, about 4.5 GB) and cached for the life of the process.
    On CUDA the model runs in float16 to halve memory use.
    """
    global _model, _preprocess, _tokenizer, _device  # noqa: PLW0603

    if _model is not None:
        return _model, _preprocess, _tokenizer, _device

    with _lock:
        if _model is not None:
            return _model, _preprocess, _tokenizer, _device

        import open_clip
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(
            SIGLIP2_MODEL_NAME, pretrained=SIGLIP2_PRETRAINED
        )
        model.eval()
        if device.type == "cuda":
            model = model.half()
        model.to(device)
        tokenizer = open_clip.get_tokenizer(SIGLIP2_MODEL_NAME)

        _model, _preprocess, _tokenizer, _device = model, preprocess, tokenizer, device

    return _model, _preprocess, _tokenizer, _device


def get_siglip2_trt_session(max_batch_size: int = 64) -> tuple[Any, Any] | None:
    """Return ``(ort_session, preprocess)`` for TensorRT FP16 SigLIP 2 image encoding.

    Exports the SigLIP 2 vision tower to ONNX once under
    ``~/.takeout_rater/cache/onnxruntime-siglip2`` and builds/caches a TensorRT
    FP16 engine for batch sizes ``1..max_batch_size``.  Returns ``None`` when
    TensorRT is unavailable or disabled.
    """
    from takeout_rater.config import get_model_cache_dir
    from takeout_rater.scoring.scorers.trt_utils import (
        create_trt_session,
        export_onnx_cached,
        scorer_accelerator,
        use_fp16,
    )

    if scorer_accelerator() != "tensorrt":
        return None

    max_bs = max(1, int(max_batch_size))
    fp16 = use_fp16()
    cache_key = (max_bs, fp16)
    if cache_key in _trt_sessions:
        return _trt_sessions[cache_key]

    # Initialize the shared singleton outside ``_lock`` so we never reacquire
    # the non-reentrant lock inside ``get_siglip2_model()``.
    _model_obj, preprocess, _tokenizer_obj, _device_obj = get_siglip2_model()

    with _lock:
        if cache_key in _trt_sessions:
            return _trt_sessions[cache_key]

        cache_dir = get_model_cache_dir("onnxruntime-siglip2")
        onnx_path = cache_dir / "siglip2_so400m_256_image_encoder_opset18.onnx"

        if not (onnx_path.is_file() and onnx_path.stat().st_size > 0):
            try:
                import open_clip
                import torch

                cpu_model, _, _ = open_clip.create_model_and_transforms(
                    SIGLIP2_MODEL_NAME, pretrained=SIGLIP2_PRETRAINED
                )
                cpu_model.eval()

                class _Siglip2ImageWrapper(torch.nn.Module):
                    def __init__(self, inner: Any) -> None:
                        super().__init__()
                        self.inner = inner

                    def forward(self, image: Any) -> Any:
                        feats = self.inner.encode_image(image)
                        return feats / feats.norm(dim=-1, keepdim=True)

                dummy = torch.zeros(
                    (1, 3, SIGLIP2_IMAGE_SIZE, SIGLIP2_IMAGE_SIZE), dtype=torch.float32
                )
                export_onnx_cached(
                    _Siglip2ImageWrapper(cpu_model),
                    dummy,
                    onnx_path,
                    input_name=SIGLIP2_IMAGE_INPUT_NAME,
                    output_name=SIGLIP2_IMAGE_OUTPUT_NAME,
                )
                del cpu_model
            except Exception:  # noqa: BLE001
                _log.warning(
                    "Could not export SigLIP 2 to ONNX for TensorRT; falling back to PyTorch",
                    exc_info=True,
                )
                return None

        session_info = create_trt_session(
            onnx_path,
            cache_dir,
            input_name=SIGLIP2_IMAGE_INPUT_NAME,
            input_shape_chw=(3, SIGLIP2_IMAGE_SIZE, SIGLIP2_IMAGE_SIZE),
            max_batch_size=max_bs,
            fp16=fp16,
        )
        if session_info is None:
            return None
        session, _active = session_info
        _trt_sessions[cache_key] = (session, preprocess)
        return _trt_sessions[cache_key]


def clear_siglip2_trt_sessions() -> None:
    """Release cached SigLIP 2 TensorRT sessions."""
    with _lock:
        _trt_sessions.clear()


@functools.cache
def is_available() -> bool:
    """Return ``True`` when open_clip is installed and knows the SigLIP 2 model."""
    try:
        import open_clip
        import torch  # noqa: F401
    except ImportError:
        return False
    try:
        return SIGLIP2_MODEL_NAME in open_clip.list_models()
    except Exception:  # noqa: BLE001
        return False
