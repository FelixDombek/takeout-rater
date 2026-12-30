"""Dedicated multi-label image tagger using WD-EVA02-Large-Tagger-v3.

Loads ``SmilingWolf/wd-eva02-large-tagger-v3`` via ``timm`` and
``selected_tags.csv`` via ``huggingface_hub``, producing calibrated per-tag
probabilities across ~10,800 general and character concepts.

Supports both:
- **Batch background job** (:func:`run_wd_tagger_job`) storing top predictions
  into ``asset_tags`` (schema v30).
- **On-demand single-photo tagging** (:func:`tag_single_asset`) so switching to
  Tagger mode in Semantics works immediately on any opened photo.
"""

from __future__ import annotations

import csv
import logging
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from takeout_rater import gpu_idle
from takeout_rater.db.queries import (
    bulk_upsert_asset_tags,
    list_assets_for_tagging,
    upsert_asset_tags,
)
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.scoring.scorers.base import ml_import_lock

_log = logging.getLogger(__name__)

WD_TAGGER_MODEL_ID = "SmilingWolf/wd-eva02-large-tagger-v3"
_IMAGE_SIZE = 448
_MIN_STORED_SCORE = 0.15
_MAX_STORED_TAGS = 60

# Emoticons whose underscores should NOT be replaced with spaces
_KAOMOJI: frozenset[str] = frozenset(
    {
        "0_0",
        "(o)_(o)",
        "+_+",
        "+_-",
        "._.",
        "<o>_<o>",
        "<|>_<|>",
        "=_=",
        ">_<",
        "3_3",
        "6_9",
        ">_o",
        "@_@",
        "^_^",
        "o_o",
        "u_u",
        "x_x",
        "|_|",
        "||_||",
    }
)

_MODEL_LOCK = threading.Lock()
_CACHED_BUNDLE: tuple[Any, Any, list[tuple[str, int]]] | None = None
_OFFLOADED = False


def is_available() -> bool:
    """Return True if ``torch``, ``timm``, and ``huggingface_hub`` are installed."""
    import importlib.util

    return all(
        importlib.util.find_spec(pkg) is not None for pkg in ("torch", "timm", "huggingface_hub")
    )


def _format_tag_name(raw: str) -> str:
    if raw in _KAOMOJI:
        return raw
    return raw.replace("_", " ")


def _load_tag_table(csv_path: Path) -> list[tuple[str, int]]:
    """Return ``[(display_name, category_int), ...]`` aligned with model output logits."""
    rows: list[tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = _format_tag_name((row.get("name") or "").strip())
            try:
                cat = int(row.get("category", "0"))
            except ValueError:
                cat = 0
            rows.append((name, cat))
    return rows


def release_gpu_memory() -> bool:
    """Move the cached model to system RAM until it is next requested.

    Returns ``False`` without waiting if a model is being loaded.
    """
    global _OFFLOADED  # noqa: PLW0603
    if not _MODEL_LOCK.acquire(blocking=False):
        return False
    try:
        if _CACHED_BUNDLE is not None and _CACHED_BUNDLE[1].type == "cuda" and not _OFFLOADED:
            _CACHED_BUNDLE[0].cpu()
            _OFFLOADED = True
    finally:
        _MODEL_LOCK.release()
    return True


def _get_wd_model() -> tuple[Any, Any, list[tuple[str, int]]]:
    """Lazily load and cache ``(model, device, tag_table)``."""
    global _CACHED_BUNDLE, _OFFLOADED  # noqa: PLW0603
    gpu_idle.mark_used()
    if _CACHED_BUNDLE is not None and not _OFFLOADED:
        return _CACHED_BUNDLE

    with _MODEL_LOCK:
        if _CACHED_BUNDLE is not None:
            if _OFFLOADED:
                _CACHED_BUNDLE[0].to(_CACHED_BUNDLE[1])
                _OFFLOADED = False
            return _CACHED_BUNDLE

        with ml_import_lock():
            import timm
            import torch
            from huggingface_hub import hf_hub_download

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info("Loading WD tagger %s on %s ...", WD_TAGGER_MODEL_ID, device)
        csv_file = Path(hf_hub_download(repo_id=WD_TAGGER_MODEL_ID, filename="selected_tags.csv"))
        tag_table = _load_tag_table(csv_file)

        model = timm.create_model(f"hf-hub:{WD_TAGGER_MODEL_ID}", pretrained=True)
        model.eval()
        model.to(device)
        if device.type == "cuda":
            model.half()

        _CACHED_BUNDLE = (model, device, tag_table)
        _OFFLOADED = False
        _log.info("Loaded WD tagger (%d tags) on %s.", len(tag_table), device)
        return _CACHED_BUNDLE


def _preprocess_pil(img: Image.Image) -> Any:
    """Convert a PIL image into a ``(3, 448, 448)`` float32 BGR tensor in ``[-1, 1]``."""
    import numpy as np
    import torch

    # Composite transparency over white background (matching WDv3 training)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        rgb = canvas.convert("RGB")
    else:
        rgb = img.convert("RGB")

    # Pad to square with white borders, then bicubic resize to 448×448
    w, h = rgb.size
    side = max(w, h)
    if w != h:
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(rgb, ((side - w) // 2, (side - h) // 2))
    else:
        square = rgb
    if square.size != (_IMAGE_SIZE, _IMAGE_SIZE):
        square = square.resize((_IMAGE_SIZE, _IMAGE_SIZE), Image.Resampling.BICUBIC)

    # Convert to [-1, 1] CHW and flip RGB → BGR (SmilingWolf WDv3 convention)
    arr = np.asarray(square, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = arr[:, :, ::-1].copy()  # RGB → BGR
    return torch.from_numpy(arr).permute(2, 0, 1)


def tag_pil_images(
    images: list[Image.Image],
    *,
    min_score: float = _MIN_STORED_SCORE,
    max_tags: int = _MAX_STORED_TAGS,
) -> list[list[dict[str, Any]]]:
    """Run WD-EVA02-Large-Tagger-v3 on *images* and return predicted tags per image."""
    if not images:
        return []

    model, device, tag_table = _get_wd_model()
    import torch

    tensors = [_preprocess_pil(im) for im in images]
    batch = torch.stack(tensors, dim=0).to(device)
    if device.type == "cuda":
        batch = batch.half()

    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits.float()).cpu().numpy()

    results: list[list[dict[str, Any]]] = []
    n_labels = min(probs.shape[1], len(tag_table))
    for row in probs:
        tags: list[dict[str, Any]] = []
        for idx in range(n_labels):
            p = float(row[idx])
            if p < min_score:
                continue
            name, cat = tag_table[idx]
            # Exclude rating tags (category 9: general/sensitive/questionable/explicit)
            if cat == 9 or not name:
                continue
            cat_label = "character" if cat == 4 else "general"
            tags.append({"word": name, "score": round(p, 4), "category": cat_label})
        tags.sort(key=lambda t: -t["score"])
        results.append(tags[:max_tags])
    return results


def _open_asset_image(
    asset_id: int,
    relpath: str,
    photos_root: Path | None,
    thumbs_dir: Path | None,
) -> Image.Image | None:
    """Prefer thumbnail (fast, ~512px) and fall back to original file."""
    candidates: list[Path] = []
    if thumbs_dir is not None:
        candidates.append(thumb_path_for_id(thumbs_dir, asset_id))
    if photos_root is not None and relpath:
        candidates.append(photos_root / relpath)
    for path in candidates:
        if path.is_file():
            try:
                with Image.open(path) as im:
                    im.load()
                    return im.copy()
            except Exception:  # noqa: BLE001
                continue
    return None


def tag_single_asset(
    conn: sqlite3.Connection,
    asset_id: int,
    relpath: str,
    photos_root: Path | None,
    thumbs_dir: Path | None,
) -> list[dict[str, Any]] | None:
    """Tag a single asset on demand and persist predictions into ``asset_tags``."""
    img = _open_asset_image(asset_id, relpath, photos_root, thumbs_dir)
    if img is None:
        return None
    preds = tag_pil_images([img])[0]
    upsert_asset_tags(conn, asset_id, WD_TAGGER_MODEL_ID, preds)
    return preds


def run_wd_tagger_job(
    conn: sqlite3.Connection,
    photos_root: Path | None,
    thumbs_dir: Path | None,
    *,
    rescore: bool = False,
    batch_size: int = 32,
    on_progress: Callable[[int, int, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> dict[str, int]:
    """Batch-tag all (or untagged) library assets with WD-EVA02-Large-Tagger-v3."""
    targets = list_assets_for_tagging(conn, WD_TAGGER_MODEL_ID, rescore=rescore)
    total = len(targets)
    if total == 0:
        if on_progress:
            on_progress(0, 0, "All photos are already tagged.")
        return {"processed": 0, "total": 0, "errors": 0}

    if on_progress:
        on_progress(0, total, f"Loading {WD_TAGGER_MODEL_ID}…")
    _get_wd_model()

    processed = 0
    errors = 0
    for start in range(0, total, batch_size):
        if is_cancelled and is_cancelled():
            break
        chunk = targets[start : start + batch_size]
        imgs: list[Image.Image] = []
        ids: list[int] = []
        for aid, rel in chunk:
            im = _open_asset_image(aid, rel, photos_root, thumbs_dir)
            if im is None:
                errors += 1
                continue
            imgs.append(im)
            ids.append(aid)

        if imgs:
            preds = tag_pil_images(imgs)
            bulk_upsert_asset_tags(
                conn,
                WD_TAGGER_MODEL_ID,
                list(zip(ids, preds, strict=True)),
            )
            processed += len(ids)

        if on_progress:
            on_progress(
                min(total, start + len(chunk)),
                total,
                f"Tagged {processed:,} / {total:,} photos…",
            )

    return {"processed": processed, "total": total, "errors": errors}
