"""User-local configuration for takeout-rater.

The web launcher stores its active library and known library list under a
stable user-local directory so the same databases are found regardless of the
current working directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

_APP_DIR = Path.home() / ".takeout_rater"
_CONFIG_FILE = _APP_DIR / "config.json"
_PERFORMANCE_DEFAULTS: dict[str, object] = {
    "accelerator": "tensorrt",
    "clip_accelerator": "tensorrt",
    "clip_batch_size": 128,
    "score_batch_size": 128,
    "clip_fp16": True,
}
_ACCELERATORS = {"tensorrt", "cuda"}
_CLIP_ACCELERATORS = {"auto", "onnx", "torch", "tensorrt"}
_CLIP_BATCH_SIZES = {64, 96, 128, 160}
_SCORE_BATCH_SIZES = {64, 128, 256}

TAG_CLOUD_MODES = ("vocab", "harvested", "tagger", "caption")
TAG_CLOUD_VOCABS = ("small", "ram", "openimages")
_TAG_CLOUD_DEFAULTS: dict[str, object] = {
    "mode": "vocab",
    "vocab": "small",
    "tagger_threshold": 0.35,
}


def get_app_dir() -> Path:
    """Return the user-local app directory used for web UI state."""
    return _CONFIG_FILE.parent


def get_model_cache_dir(subdir: str) -> Path:
    """Return a shared user-local cache directory for compiled/exported models.

    Engine caches (e.g. TensorRT ``.engine`` files and exported ONNX graphs)
    depend on the model and local hardware rather than a specific photo
    library, so storing them under ``<app_dir>/cache/<subdir>`` lets all
    libraries reuse them and preserves them across database resets.
    """
    return get_app_dir() / "cache" / subdir


def _library_id_for_photos_root(photos_root: Path) -> str:
    """Return a stable, filesystem-safe ID for a photos root path."""
    raw = str(photos_root.expanduser().resolve())
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", photos_root.name.strip()).strip(".-_")
    if not slug:
        slug = "library"
    return f"{slug[:48]}-{digest}"


def default_db_root_for_photos_root(photos_root: Path) -> Path:
    """Return the user-local DB root for *photos_root*.

    The library database itself lives below this directory as
    ``takeout-rater/library.sqlite`` via :mod:`takeout_rater.db.connection`.
    """
    return get_app_dir() / _library_id_for_photos_root(photos_root)


def _load() -> dict:
    """Load the config file, returning an empty dict if absent or unreadable."""
    try:
        return json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save(data: dict) -> None:
    """Persist *data* to the config file."""
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _normalize_performance_settings(raw: object) -> dict[str, object]:
    settings = dict(_PERFORMANCE_DEFAULTS)
    if not isinstance(raw, dict):
        return settings

    raw_accel = raw.get("accelerator")
    raw_clip_accel = raw.get("clip_accelerator")
    if isinstance(raw_accel, str) and raw_accel in _ACCELERATORS:
        settings["accelerator"] = raw_accel
        settings["clip_accelerator"] = "tensorrt" if raw_accel == "tensorrt" else "torch"
    elif isinstance(raw_clip_accel, str) and raw_clip_accel in _CLIP_ACCELERATORS:
        # Migrate legacy config files that only stored ``clip_accelerator``.
        settings["clip_accelerator"] = raw_clip_accel
        settings["accelerator"] = "tensorrt" if raw_clip_accel == "tensorrt" else "cuda"

    batch_size = raw.get("clip_batch_size")
    if isinstance(batch_size, int) and batch_size in _CLIP_BATCH_SIZES:
        settings["clip_batch_size"] = batch_size

    score_batch_size = raw.get("score_batch_size")
    if isinstance(score_batch_size, int) and score_batch_size in _SCORE_BATCH_SIZES:
        settings["score_batch_size"] = score_batch_size

    fp16 = raw.get("clip_fp16")
    if isinstance(fp16, bool):
        settings["clip_fp16"] = fp16

    return settings


def get_performance_settings() -> dict[str, object]:
    """Return persisted performance settings with defaults filled in."""
    return _normalize_performance_settings(_load().get("performance"))


def set_performance_settings(
    *,
    accelerator: str | None = None,
    clip_accelerator: str | None = None,
    clip_batch_size: int = 128,
    score_batch_size: int | None = None,
    clip_fp16: bool = True,
) -> dict[str, object]:
    """Persist performance settings and return the normalised values."""
    if accelerator is not None and accelerator not in _ACCELERATORS:
        raise ValueError(f"Unsupported accelerator: {accelerator}")
    if clip_accelerator is not None and clip_accelerator not in _CLIP_ACCELERATORS:
        raise ValueError(f"Unsupported CLIP accelerator: {clip_accelerator}")
    if clip_batch_size not in _CLIP_BATCH_SIZES:
        raise ValueError(f"Unsupported CLIP batch size: {clip_batch_size}")
    if score_batch_size is not None and score_batch_size not in _SCORE_BATCH_SIZES:
        raise ValueError(f"Unsupported scorer batch size: {score_batch_size}")

    data = _load()
    existing = _normalize_performance_settings(data.get("performance"))
    payload: dict[str, object] = {
        "clip_batch_size": clip_batch_size,
        "score_batch_size": (
            score_batch_size if score_batch_size is not None else existing["score_batch_size"]
        ),
        "clip_fp16": clip_fp16,
    }
    if accelerator is not None:
        payload["accelerator"] = accelerator
    elif clip_accelerator is not None:
        payload["clip_accelerator"] = clip_accelerator
    else:
        payload["accelerator"] = existing["accelerator"]

    data["performance"] = _normalize_performance_settings(payload)
    _save(data)
    return dict(data["performance"])


def _normalize_tag_cloud_settings(raw: object) -> dict[str, object]:
    settings = dict(_TAG_CLOUD_DEFAULTS)
    if not isinstance(raw, dict):
        return settings
    mode = raw.get("mode")
    if isinstance(mode, str) and mode in TAG_CLOUD_MODES:
        settings["mode"] = mode
    vocab = raw.get("vocab")
    if isinstance(vocab, str) and vocab in TAG_CLOUD_VOCABS:
        settings["vocab"] = vocab
    thr = raw.get("tagger_threshold")
    if isinstance(thr, (int, float)) and not isinstance(thr, bool):
        settings["tagger_threshold"] = round(max(0.05, min(0.95, float(thr))), 2)
    return settings


def get_tag_cloud_settings() -> dict[str, object]:
    """Return persisted tag-cloud settings with defaults filled in."""
    return _normalize_tag_cloud_settings(_load().get("tag_cloud"))


def set_tag_cloud_settings(
    *,
    mode: str | None = None,
    vocab: str | None = None,
    tagger_threshold: float | None = None,
) -> dict[str, object]:
    """Persist tag-cloud settings and return the normalised values."""
    if mode is not None and mode not in TAG_CLOUD_MODES:
        raise ValueError(f"Unsupported tag cloud mode: {mode}")
    if vocab is not None and vocab not in TAG_CLOUD_VOCABS:
        raise ValueError(f"Unsupported vocabulary: {vocab}")
    if tagger_threshold is not None and not (0.05 <= float(tagger_threshold) <= 0.95):
        raise ValueError("tagger_threshold must be between 0.05 and 0.95")

    data = _load()
    existing = _normalize_tag_cloud_settings(data.get("tag_cloud"))
    payload = {
        "mode": mode if mode is not None else existing["mode"],
        "vocab": vocab if vocab is not None else existing["vocab"],
        "tagger_threshold": (
            round(float(tagger_threshold), 2)
            if tagger_threshold is not None
            else existing["tagger_threshold"]
        ),
    }
    data["tag_cloud"] = _normalize_tag_cloud_settings(payload)
    _save(data)
    return dict(data["tag_cloud"])


def _library_record(photos_root: Path, db_root: Path) -> dict[str, str]:
    library_id = _library_id_for_photos_root(photos_root)
    now = datetime.now(UTC).isoformat()
    return {
        "id": library_id,
        "name": photos_root.name or str(photos_root),
        "photos_root": str(photos_root),
        "db_root": str(db_root),
        "last_opened_at": now,
    }


def _upsert_library(data: dict, photos_root: Path, db_root: Path) -> dict[str, str]:
    record = _library_record(photos_root, db_root)
    libraries = data.setdefault("libraries", [])
    kept = [item for item in libraries if item.get("id") != record["id"]]
    kept.append(record)
    data["libraries"] = kept
    return record


def set_current_library(photos_root: Path, db_root: Path | None = None) -> Path:
    """Persist *photos_root* as the current library and return its DB root."""
    photos_root = photos_root.expanduser().resolve()
    db_root = (db_root or default_db_root_for_photos_root(photos_root)).expanduser().resolve()
    db_root.mkdir(parents=True, exist_ok=True)

    data = _load()
    record = _upsert_library(data, photos_root, db_root)
    data["photos_root"] = record["photos_root"]
    data["db_root"] = record["db_root"]
    data["current_library_id"] = record["id"]
    _save(data)
    return db_root


def list_libraries() -> list[dict[str, str]]:
    """Return known libraries, newest first."""
    libraries = _load().get("libraries", [])
    if not isinstance(libraries, list):
        return []
    records = [item for item in libraries if isinstance(item, dict)]
    return sorted(records, key=lambda item: item.get("last_opened_at", ""), reverse=True)


def get_library(library_id: str) -> dict[str, str] | None:
    """Return a known library record by ID."""
    for record in list_libraries():
        if record.get("id") == library_id:
            return record
    return None


def get_photos_root() -> Path | None:
    """Return the configured photos root directory, or *None* if not set."""
    data = _load()
    raw = data.get("photos_root")
    return Path(raw) if raw else None


def set_photos_root(path: Path) -> None:
    """Persist *path* as the photos root directory."""
    set_current_library(path)


def get_db_root() -> Path | None:
    """Return the directory where the ``takeout-rater/`` state dir lives."""
    data = _load()
    raw = data.get("db_root")
    if raw:
        return Path(raw)
    photos_root = get_photos_root()
    if photos_root is None:
        return None
    return default_db_root_for_photos_root(photos_root)


def set_db_root(path: Path | None) -> None:
    """Persist *path* as the DB root directory (``None`` clears the setting)."""
    data = _load()
    if path is None:
        data.pop("db_root", None)
    else:
        db_root = path.expanduser().resolve()
        db_root.mkdir(parents=True, exist_ok=True)
        data["db_root"] = str(db_root)
        raw_photos_root = data.get("photos_root")
        if raw_photos_root:
            record = _upsert_library(data, Path(raw_photos_root).expanduser().resolve(), db_root)
            data["current_library_id"] = record["id"]
    _save(data)
