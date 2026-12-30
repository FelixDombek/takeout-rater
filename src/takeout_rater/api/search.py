"""FastAPI router for search backbone discovery, index caching, and status endpoints.

Unified search itself runs through ``GET /assets`` (in :mod:`takeout_rater.api.assets`),
reusing the cached numpy embedding matrices and model resolution helpers here.

Endpoints
---------
GET /api/search/backbones  – available backbones and how many images each has embedded
GET /api/ocr/status        – OCR coverage counts and engine availability
GET /api/captions/status   – auto-captioning coverage, models, and availability
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from takeout_rater.db.queries import (
    CLIP_L14_MODEL_KEY,
    count_image_embeddings,
    get_caption_stats,
    get_ocr_stats,
    load_embedding_matrix,
)
from takeout_rater.embeddings import search_backbones

router = APIRouter()

_index_lock = threading.Lock()  # guards app.state.search_indexes creation and _model_locks
_model_locks: dict[str, threading.Lock] = {}


@dataclass
class _SearchIndex:
    """In-memory search index for one backbone."""

    model_key: str
    asset_ids: np.ndarray  # shape (N,), int64
    embeddings: np.ndarray  # shape (N, dim), float32, L2-normalised rows


def _get_conn(request: Request) -> Generator[sqlite3.Connection, None, None]:
    """Dependency: open a per-request DB connection and close it when done."""
    db_path = request.app.state.db_path
    if db_path is not None:
        from takeout_rater.db.connection import open_db

        conn = open_db(db_path)
        try:
            yield conn
        finally:
            conn.close()
        return

    conn = request.app.state.db_conn
    if conn is None:
        raise HTTPException(status_code=503, detail="Library not configured — visit /setup")
    yield conn


def _index_lock_for(model_key: str) -> threading.Lock:
    with _index_lock:
        lock = _model_locks.get(model_key)
        if lock is None:
            lock = _model_locks[model_key] = threading.Lock()
        return lock


def _indexes(app_state: object) -> dict[str, _SearchIndex]:
    """Return ``app_state.search_indexes``, creating it once under the lock."""
    indexes: dict[str, _SearchIndex] | None = getattr(app_state, "search_indexes", None)
    if indexes is None:
        with _index_lock:
            indexes = getattr(app_state, "search_indexes", None)
            if indexes is None:
                indexes = {}
                app_state.search_indexes = indexes  # type: ignore[attr-defined]
    return indexes


def invalidate_search_indexes(app_state: object, model_key: str | None = None) -> None:
    """Drop cached search matrices (all of them, or only *model_key*'s)."""
    indexes = _indexes(app_state)
    keys = list(indexes) if model_key is None else [model_key]
    for key in keys:
        with _index_lock_for(key):
            indexes.pop(key, None)


def _build_search_index(conn: sqlite3.Connection, model_key: str) -> _SearchIndex | None:
    """Load all embeddings for *model_key*; ``None`` if none are stored."""
    asset_ids, matrix = load_embedding_matrix(conn, model_key)
    if len(asset_ids) == 0:
        return None
    return _SearchIndex(model_key=model_key, asset_ids=asset_ids, embeddings=matrix)


def _get_search_index(
    request: Request, conn: sqlite3.Connection, model_key: str
) -> _SearchIndex | None:
    """Return the cached index for *model_key*, building it if necessary."""
    indexes = _indexes(request.app.state)
    expected = None
    if model_key != CLIP_L14_MODEL_KEY:
        expected = count_image_embeddings(conn, model_key)
    index = indexes.get(model_key)
    if index is not None and (expected is None or len(index.asset_ids) == expected):
        return index
    with _index_lock_for(model_key):
        index = indexes.get(model_key)
        if index is None or (expected is not None and len(index.asset_ids) != expected):
            index = _build_search_index(conn, model_key)
            if index is not None:
                indexes[model_key] = index
            else:
                indexes.pop(model_key, None)
    return index


def _availability() -> dict[str, bool]:
    return {key: b.available() for key, b in search_backbones.BACKBONES.items()}


def _resolve_model(request: Request, conn: sqlite3.Connection, model: str) -> str:
    """Resolve the ``model`` query parameter to a concrete backbone key."""
    if model in search_backbones.BACKBONES:
        return model
    counts: dict[str, int] = {}
    available: dict[str, bool] = {CLIP_L14_MODEL_KEY: True}
    for key in search_backbones.AUTO_ORDER:
        if key == CLIP_L14_MODEL_KEY:
            continue
        counts[key] = count_image_embeddings(conn, key)
        available[key] = counts[key] > 0 and search_backbones.get_backbone(key).available()
    if any(n > 0 and available[k] for k, n in counts.items()):
        cached = _indexes(request.app.state).get(CLIP_L14_MODEL_KEY)
        counts[CLIP_L14_MODEL_KEY] = (
            len(cached.asset_ids)
            if cached is not None
            else count_image_embeddings(conn, CLIP_L14_MODEL_KEY)
        )
    return search_backbones.resolve_backbone_key("auto", counts, available)


@router.get("/api/search/backbones")
def list_search_backbones(
    request: Request,  # noqa: ARG001
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """List search backbones with how many images each has embedded."""
    total_assets = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
    entries = []
    counts: dict[str, int] = {}
    available = _availability()
    for key in search_backbones.AUTO_ORDER:
        b = search_backbones.get_backbone(key)
        counts[key] = count_image_embeddings(conn, key)
        entries.append(
            {
                "key": b.key,
                "label": b.label,
                "description": b.description,
                "dim": b.dim,
                "count": counts[key],
                "available": available[key],
            }
        )
    return JSONResponse(
        {
            "backbones": entries,
            "total_assets": total_assets,
            "auto": search_backbones.resolve_backbone_key("auto", counts, available),
            "auto_min_coverage": search_backbones.AUTO_MIN_COVERAGE,
        }
    )


@router.get("/api/ocr/status")
def ocr_status(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return OCR coverage and RapidOCR/CUDA availability."""
    from takeout_rater.ocr.engine import cuda_available, rapidocr_available

    stats = get_ocr_stats(conn)
    stats_out: dict[str, object] = dict(stats)
    stats_out["rapidocr_installed"] = rapidocr_available()
    stats_out["cuda_available"] = cuda_available()
    return JSONResponse(stats_out)


@router.get("/api/captions/status")
def captions_status(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return auto-captioning coverage, model list, and Florence-2 availability."""
    from takeout_rater.captioning.engine import (
        AVAILABLE_MODELS,
        AVAILABLE_TASKS,
        cuda_available,
        florence2_available,
    )

    stats = get_caption_stats(conn)
    stats_out: dict[str, object] = dict(stats)
    stats_out["florence2_installed"] = florence2_available()
    stats_out["cuda_available"] = cuda_available()
    stats_out["models"] = [{"id": k, "label": v} for k, v in AVAILABLE_MODELS.items()]
    stats_out["tasks"] = [{"id": k, "label": v} for k, v in AVAILABLE_TASKS.items()]
    return JSONResponse(stats_out)
