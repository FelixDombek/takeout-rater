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
import gc
import logging
import threading
from typing import Any

from takeout_rater import gpu_idle

SIGLIP2_MODEL_NAME = "ViT-SO400M-16-SigLIP2-256"
SIGLIP2_PRETRAINED = "webli"
SIGLIP2_EMBEDDING_DIM = 1152
SIGLIP2_IMAGE_SIZE = 256
SIGLIP2_IMAGE_INPUT_NAME = "image"
SIGLIP2_IMAGE_OUTPUT_NAME = "embedding"
SIGLIP2_ONNX_FILENAME = "siglip2_so400m_256_image_encoder_v2_opset18.onnx"

_log = logging.getLogger(__name__)
_lock = threading.Lock()
_model: Any = None
_preprocess: Any = None
_tokenizer: Any = None
_device: Any = None
_model_fp16: bool = False
_offloaded = False
_trt_sessions: dict[tuple[int, bool], tuple[Any, Any]] = {}


def preprocess_siglip2_uint8(img: Any) -> Any:
    """Resize a PIL image to ``(256, 256, 3)`` ``uint8`` matching SigLIP 2's preprocess.

    Matches ``open_clip``'s ``ViT-SO400M-16-SigLIP2-256`` (``webli``) config:
    squash-resize to 256×256 with PIL bicubic resampling (no center-crop).
    Normalisation ``x / 127.5 - 1.0`` (mean=0.5, std=0.5) is applied on the
    target device by :func:`normalize_siglip2_uint8_batch`, keeping host→GPU
    transfers 4× smaller than float32.
    """
    import numpy as np
    from PIL import Image

    rgb = img if getattr(img, "mode", None) == "RGB" else img.convert("RGB")
    resized = rgb.resize(
        (SIGLIP2_IMAGE_SIZE, SIGLIP2_IMAGE_SIZE),
        resample=Image.Resampling.BICUBIC,
    )
    return np.array(resized, dtype=np.uint8)


def preprocess_siglip2_fast(img: Any) -> Any:
    """Preprocess a single PIL image to a ``(3, 256, 256)`` float32 tensor in ``[-1, 1]``."""
    import torch

    arr = preprocess_siglip2_uint8(img)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).float()
    return tensor.div_(127.5).sub_(1.0)


def normalize_siglip2_uint8_batch(batch_uint8: Any, device: Any, dtype: Any) -> Any:
    """Transfer an ``(N, 256, 256, 3)`` ``uint8`` array to *device* and normalise on-device.

    Returns a contiguous ``(N, 3, 256, 256)`` tensor of *dtype* in ``[-1, 1]``.
    """
    import torch

    tensor = batch_uint8 if isinstance(batch_uint8, torch.Tensor) else torch.from_numpy(batch_uint8)
    is_cuda = getattr(device, "type", str(device)) == "cuda"
    if is_cuda and tensor.device.type == "cpu":
        tensor = tensor.pin_memory().to(device, non_blocking=True)
    else:
        tensor = tensor.to(device)
    x = tensor.permute(0, 3, 1, 2).float()
    x.div_(127.5).sub_(1.0)
    if dtype != torch.float32:
        x = x.to(dtype)
    return x.contiguous()


def get_siglip2_model(fp16: bool | None = None) -> tuple[Any, Any, Any, Any]:
    """Return ``(model, preprocess, tokenizer, device)`` for SigLIP 2.

    Loaded lazily on first call (weights are downloaded from the Hugging Face
    hub on first use, about 4.5 GB) and cached.  On CUDA the model runs in
    float16 to halve memory use unless FP16 is disabled: *fp16* overrides the
    Setup setting.  A cached CUDA model of the other precision is reloaded, so
    FP32 really uses the original weights.
    """
    global _model, _preprocess, _tokenizer, _device, _model_fp16, _offloaded  # noqa: PLW0603

    gpu_idle.mark_used()

    from takeout_rater.scoring.scorers.trt_utils import use_fp16

    want_fp16 = use_fp16() if fp16 is None else fp16

    with _lock:
        if _model is not None and (_device.type != "cuda" or _model_fp16 == want_fp16):
            if _offloaded:
                _model.to(_device)
                _offloaded = False
            return _model, _preprocess, _tokenizer, _device

        from takeout_rater.scoring.scorers.base import ml_import_lock, release_cuda_cache

        with ml_import_lock():
            import open_clip
            import torch

        if _model is not None:
            # Free the other precision first: both may not fit on the GPU at once.
            _model = None
            gc.collect()
            release_cuda_cache()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(
            SIGLIP2_MODEL_NAME, pretrained=SIGLIP2_PRETRAINED
        )
        model.eval()
        if device.type == "cuda" and want_fp16:
            model = model.half()
        model.to(device)
        tokenizer = open_clip.get_tokenizer(SIGLIP2_MODEL_NAME)

        _model, _preprocess, _tokenizer, _device = model, preprocess, tokenizer, device
        _model_fp16 = want_fp16
        _offloaded = False

        return _model, _preprocess, _tokenizer, _device


def _build_siglip2_onnx_wrapper(cpu_model: Any) -> Any:
    """Build a TensorRT-safe ONNX export wrapper for SigLIP 2's vision tower.

    ``timm``'s default :class:`Attention` and :class:`AttentionPoolLatent` split
    QKV / KV via 5D ``reshape(B, N, K, H, D).permute(2, 0, 3, 1, 4).unbind(0)``,
    which TensorRT 10.x miscompiles on dynamic-batch profiles (leaking features
    across images in the same batch).  Splitting with 4D ``chunk(K, dim=-1)``
    followed by ``reshape(B, N, H, D).transpose(1, 2)`` is mathematically
    identical and compiles cleanly in TensorRT FP16.  FP32 batches are still
    corrupted, see :func:`get_siglip2_trt_session`.
    """
    import torch

    visual = getattr(cpu_model, "visual", None)
    trunk = getattr(visual, "trunk", None)
    if (
        visual is None
        or trunk is None
        or not hasattr(trunk, "blocks")
        or getattr(trunk, "attn_pool", None) is None
    ):

        class _FallbackSiglip2ImageWrapper(torch.nn.Module):
            def __init__(self, inner: Any) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, image: Any) -> Any:
                feats = self.inner.encode_image(image)
                return feats / feats.norm(dim=-1, keepdim=True)

        return _FallbackSiglip2ImageWrapper(cpu_model)

    class _Siglip2TrtImageWrapper(torch.nn.Module):
        def __init__(self, inner_visual: Any) -> None:
            super().__init__()
            self.trunk = inner_visual.trunk
            self.head = inner_visual.head

        @staticmethod
        def _run_attn(attn_mod: Any, x: Any) -> Any:
            bsz, seq_len, channels = x.shape
            num_heads, head_dim = attn_mod.num_heads, attn_mod.head_dim
            q, k, v = attn_mod.qkv(x).chunk(3, dim=-1)
            q = attn_mod.q_norm(q.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
            k = attn_mod.k_norm(k.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
            v = v.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            attn = ((q * attn_mod.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, channels)
            return attn_mod.proj(out)

        @staticmethod
        def _run_attn_pool(ap: Any, x: Any) -> Any:
            bsz, seq_len, channels = x.shape
            num_heads, head_dim = ap.num_heads, ap.head_dim
            if ap.pos_embed is not None:
                x = x + ap.pos_embed.unsqueeze(0).to(x.dtype)
            q = ap.q(ap.latent).reshape(1, ap.latent_len, num_heads, head_dim).transpose(1, 2)
            k, v = ap.kv(x).chunk(2, dim=-1)
            k = k.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            v = v.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            q, k = ap.q_norm(q), ap.k_norm(k)
            attn = ((q * ap.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(bsz, ap.latent_len, channels)
            out = ap.proj(out)
            out = out + ap.mlp(ap.norm(out))
            if ap.pool == "token":
                out = out[:, 0]
            elif ap.pool == "avg":
                out = out.mean(1)
            return out

        def forward(self, image: Any) -> Any:
            t = self.trunk
            x = t.patch_embed(image)
            x = t._pos_embed(x)
            x = t.patch_drop(x)
            x = t.norm_pre(x)
            for blk in t.blocks:
                x = x + blk.ls1(self._run_attn(blk.attn, blk.norm1(x)))
                x = x + blk.ls2(blk.mlp(blk.norm2(x)))
            x = t.norm(x)
            x = self._run_attn_pool(t.attn_pool, x)
            x = t.fc_norm(x)
            x = t.head(x)
            x = self.head(x)
            return x / x.norm(dim=-1, keepdim=True)

    return _Siglip2TrtImageWrapper(visual)


def get_siglip2_trt_session(
    max_batch_size: int = 64,
    *,
    fp16: bool | None = None,
) -> tuple[Any, Any] | None:
    """Return ``(ort_session, preprocess)`` for TensorRT FP16 SigLIP 2 image encoding.

    Exports the SigLIP 2 vision tower to ONNX once under
    ``~/.takeout_rater/cache/onnxruntime-siglip2`` and builds/caches a TensorRT
    engine for batch sizes ``1..max_batch_size``.  Never loads the 4.5 GB
    PyTorch vision+text checkpoint onto CUDA, keeping VRAM lean.  Returns
    ``None`` when TensorRT is unavailable or disabled, or when FP32 is requested.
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
    use_half = use_fp16() if fp16 is None else fp16
    if not use_half:
        # TensorRT 10.16 silently corrupts dynamic-batch (>1) outputs on
        # self-attention + latent cross-attention graphs in FP32 (even with 4D
        # QKV splitting and opt_level=0).  In FP16, the 4D wrapper fuses onto
        # the clean FP16 MHA path; for explicit FP32, fall back to PyTorch.
        return None
    gpu_idle.mark_used()
    cache_key = (max_bs, use_half)
    if cache_key in _trt_sessions:
        return _trt_sessions[cache_key]

    with _lock:
        if cache_key in _trt_sessions:
            return _trt_sessions[cache_key]

        cache_dir = get_model_cache_dir("onnxruntime-siglip2")
        onnx_path = cache_dir / SIGLIP2_ONNX_FILENAME

        if not (onnx_path.is_file() and onnx_path.stat().st_size > 0):
            try:
                import open_clip
                import torch

                cpu_model, _, _ = open_clip.create_model_and_transforms(
                    SIGLIP2_MODEL_NAME, pretrained=SIGLIP2_PRETRAINED
                )
                cpu_model.eval()

                wrapper = _build_siglip2_onnx_wrapper(cpu_model).eval()
                dummy = torch.zeros(
                    (1, 3, SIGLIP2_IMAGE_SIZE, SIGLIP2_IMAGE_SIZE), dtype=torch.float32
                )
                export_onnx_cached(
                    wrapper,
                    dummy,
                    onnx_path,
                    input_name=SIGLIP2_IMAGE_INPUT_NAME,
                    output_name=SIGLIP2_IMAGE_OUTPUT_NAME,
                )
                del wrapper, cpu_model
                gc.collect()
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
            fp16=use_half,
        )
        if session_info is None:
            return None
        session, _active = session_info
        _trt_sessions[cache_key] = (session, preprocess_siglip2_fast)
        return _trt_sessions[cache_key]


def encode_siglip2_uint8_batch(
    batch_uint8: Any,
    *,
    max_batch_size: int = 64,
    accelerator: str | None = None,
    fp16: bool | None = None,
) -> Any:
    """Encode an ``(N, 256, 256, 3)`` ``uint8`` batch to L2-normalised float32 embeddings.

    Uses the standalone TensorRT engine when enabled (without loading PyTorch
    weights into GPU VRAM), falling back to PyTorch CUDA/CPU with automatic
    sub-batch halving on CUDA OOM.
    """
    import numpy as np
    import torch

    n = len(batch_uint8)
    if n == 0:
        return np.empty((0, SIGLIP2_EMBEDDING_DIM), dtype=np.float32)

    allow_trt = accelerator not in {"torch", "cuda", "cpu"}
    if allow_trt:
        from takeout_rater.scoring.scorers.trt_utils import run_trt_session

        trt_bundle = get_siglip2_trt_session(
            max_batch_size=max(max_batch_size, n),
            fp16=fp16,
        )
        if trt_bundle is not None:
            session, _preprocess = trt_bundle
            target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch_t = normalize_siglip2_uint8_batch(batch_uint8, target_dev, torch.float32)
            out = np.asarray(
                run_trt_session(
                    session, SIGLIP2_IMAGE_INPUT_NAME, SIGLIP2_IMAGE_OUTPUT_NAME, batch_t
                ),
                dtype=np.float32,
            )
            norms = np.linalg.norm(out, axis=-1, keepdims=True)
            return out / np.maximum(norms, 1e-12)

    model, _preprocess, _tokenizer, device = get_siglip2_model(fp16=fp16)
    try:
        dtype = next(model.parameters()).dtype
    except (StopIteration, AttributeError):
        dtype = torch.float32

    def _run_pt(sub: Any) -> Any:
        oom = False
        batch_t: Any = None
        try:
            batch_t = normalize_siglip2_uint8_batch(sub, device, dtype)
            with torch.inference_mode():
                feats = model.encode_image(batch_t).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.cpu().numpy()
        except RuntimeError as exc:
            if len(sub) <= 1 or "out of memory" not in str(exc).lower():
                raise
            oom = True
        finally:
            del batch_t
        if oom:
            # Run outside the except block after dropping batch_t so traceback
            # frames and failed inputs release CUDA allocations before retrying.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(sub) // 2
            return np.concatenate([_run_pt(sub[:mid]), _run_pt(sub[mid:])], axis=0)
        raise AssertionError("unreachable")

    return _run_pt(batch_uint8)


def release_gpu_memory() -> bool:
    """Drop TensorRT sessions and move the cached model to system RAM.

    Returns ``False`` without waiting if a model is being loaded.
    """
    global _offloaded  # noqa: PLW0603
    if not _lock.acquire(blocking=False):
        return False
    try:
        _trt_sessions.clear()
        if _model is not None and _device.type == "cuda" and not _offloaded:
            _model.cpu()
            _offloaded = True
    finally:
        _lock.release()
    return True


def clear_siglip2_trt_sessions() -> None:
    """Release cached SigLIP 2 TensorRT sessions."""
    with _lock:
        _trt_sessions.clear()


@functools.cache
def is_available() -> bool:
    """Return ``True`` when open_clip>=2.31 (SigLIP 2) and torch are installed.

    Avoids importing ``torch`` / ``open_clip`` on cold status checks when
    ``open_clip`` is not already loaded.
    """
    import importlib.metadata
    import re
    import sys

    from takeout_rater.scoring.scorers.base import modules_available

    if not modules_available("open_clip", "torch"):
        return False
    if "open_clip" in sys.modules:
        try:
            import open_clip

            return SIGLIP2_MODEL_NAME in open_clip.list_models()
        except Exception:  # noqa: BLE001
            return False
    try:
        ver_str = importlib.metadata.version("open-clip-torch")
        nums = [int(x) for x in re.findall(r"\d+", ver_str)[:2]]
        if len(nums) >= 2:
            return tuple(nums) >= (2, 31)
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        import open_clip

        return SIGLIP2_MODEL_NAME in open_clip.list_models()
    except Exception:  # noqa: BLE001
        return False
