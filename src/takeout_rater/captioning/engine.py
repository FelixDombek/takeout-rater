"""Florence-2 batched image captioning engine (native Hugging Face Transformers)."""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID: str = "florence-community/Florence-2-base"
DEFAULT_TASK: str = "<CAPTION>"

AVAILABLE_MODELS: dict[str, str] = {
    "florence-community/Florence-2-base": "Florence-2 Base (0.23B, fast · ~1.5 GB VRAM)",
    "florence-community/Florence-2-large": "Florence-2 Large (0.77B, richer · ~3.5 GB VRAM)",
}

AVAILABLE_TASKS: dict[str, str] = {
    "<CAPTION>": "Concise caption (recommended for AI quality scoring)",
    "<DETAILED_CAPTION>": "Detailed caption (richer descriptions for search)",
}

_TASK_MAX_TOKENS: dict[str, int] = {
    "<CAPTION>": 96,
    "<DETAILED_CAPTION>": 256,
}


def florence2_available() -> bool:
    """Return ``True`` when ``torch`` and ``transformers`` with Florence-2 are installed.

    Inspects package specs without importing ``torch`` or ``transformers`` so
    status endpoints return in <1 ms instead of paying a multi-second import.
    """
    if importlib.util.find_spec("torch") is None:
        return False
    tf_spec = importlib.util.find_spec("transformers")
    if tf_spec is None or not tf_spec.submodule_search_locations:
        return False
    return any(
        (Path(loc) / "models" / "florence2").is_dir() for loc in tf_spec.submodule_search_locations
    )


def _torch_has_cuda_build() -> bool:
    """Check ``torch/version.py`` without importing ``torch``."""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return False
    for loc in spec.submodule_search_locations:
        version_py = Path(loc) / "version.py"
        if not version_py.is_file():
            continue
        try:
            tree = ast.parse(version_py.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "cuda" and isinstance(node.value, ast.Constant):
                    return isinstance(node.value.value, str) and bool(node.value.value)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "cuda"
                        and isinstance(node.value, ast.Constant)
                    ):
                        return isinstance(node.value.value, str) and bool(node.value.value)
    return False


def _driver_has_cuda_gpu() -> bool:
    """Lightweight check via ``nvcuda.dll`` / ``libcuda.so.1`` without importing ``torch``."""
    try:
        if sys.platform == "win32":
            win_dll = getattr(ctypes, "WinDLL", None)
            lib = win_dll("nvcuda.dll") if win_dll is not None else ctypes.CDLL("nvcuda.dll")
        elif sys.platform == "darwin":
            return False
        else:
            lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return False
        count = ctypes.c_int(0)
        return lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (AttributeError, OSError):
        return False


def cuda_available() -> bool:
    """Return ``True`` when PyTorch CUDA is available (avoiding cold ``import torch``)."""
    if "torch" in sys.modules:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            return False
    return _torch_has_cuda_build() and _driver_has_cuda_gpu()


def load_image_rgb(path: Path) -> Any | None:
    """Open *path* as an RGB PIL Image, returning ``None`` if unreadable."""
    try:
        from PIL import Image, ImageOps

        from takeout_rater.indexing.thumbnailer import allow_large_local_images

        allow_large_local_images()
        with Image.open(path) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


class CaptionEngine:
    """Batched Florence-2 captioner using native ``Florence2ForConditionalGeneration``."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        task: str = DEFAULT_TASK,
        accelerator: str = "gpu",
        fp16: bool = True,
    ) -> None:
        if model_id not in AVAILABLE_MODELS:
            raise ValueError(f"Unsupported caption model: {model_id!r}")
        if task not in AVAILABLE_TASKS:
            raise ValueError(f"Unsupported caption task: {task!r}")

        from takeout_rater.scoring.scorers.base import ml_import_lock

        with ml_import_lock():
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration

        use_cuda = accelerator == "gpu" and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.active_accelerator = "gpu" if use_cuda else "cpu"
        self.dtype = torch.float16 if (use_cuda and fp16) else torch.float32
        self.model_id = model_id
        self.task = task
        self.max_new_tokens = _TASK_MAX_TOKENS.get(task, 96)

        self.processor: Any = AutoProcessor.from_pretrained(model_id)
        try:
            self.model: Any = Florence2ForConditionalGeneration.from_pretrained(
                model_id,
                dtype=self.dtype,
            )
        except TypeError:
            self.model = Florence2ForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
            )
        self.model.to(self.device)
        self.model.eval()

    def caption_batch(self, images: list[Any]) -> list[str]:
        """Generate clean single-paragraph captions for a batch of PIL images."""
        if not images:
            return []

        import torch

        rgb_images = [img.convert("RGB") for img in images]
        prompts = [self.task] * len(rgb_images)
        inputs = self.processor(text=prompts, images=rgb_images, return_tensors="pt")

        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if getattr(v, "is_floating_point", lambda: False)():
                    moved[k] = v.to(device=self.device, dtype=self.dtype)
                else:
                    moved[k] = v.to(device=self.device)
            else:
                moved[k] = v

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **moved,
                max_new_tokens=self.max_new_tokens,
                num_beams=3,
            )

        decoded: list[str] = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return [" ".join(text.split()).strip() for text in decoded]

    def close(self) -> None:
        """Release model references and free cached CUDA memory."""
        was_cuda = self.active_accelerator == "gpu"
        self.model = None
        self.processor = None
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
