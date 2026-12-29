"""FastAPI router for the CLIP feature page.

Provides API endpoints for managing user-defined CLIP vocabulary tags and
for generating the 3-D embedding map used by the interactive visualization.

User tags are stored in the ``clip_user_tags`` table and are included
alongside the predefined vocabulary when computing CLIP word matches in
the asset detail view.

Endpoints
---------
GET  /api/clip/tags              – list all user-defined tags
POST /api/clip/tags              – add a new user-defined tag
DELETE /api/clip/tags/{term}     – remove a user-defined tag
POST /api/clip/embedding-map/build    – start building the 3-D map in the background
POST /api/clip/embedding-map/cancel   – cancel the running build
GET  /api/clip/embedding-map/progress – step, fraction and remaining time of the build
GET  /api/clip/embedding-map          – the most recently built map
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Generator
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from takeout_rater.api.jobs import (
    JobProgress,
    _configured_thumbs_dir,
    _get_jobs,
    _open_worker_conn,
    _require_db,
)
from takeout_rater.clustering.embedding_map import build_embedding_map, recluster_embedding_map
from takeout_rater.clustering.embedding_map_progress import (
    CLUSTER_ONLY,
    FULL_BUILD,
    STAGE_LOAD,
    BuildCancelled,
    BuildProgress,
    load_timings,
    save_timings,
)
from takeout_rater.config import get_tag_cloud_settings, set_tag_cloud_settings
from takeout_rater.db.queries import (
    CLIP_L14_MODEL_KEY,
    delete_clip_user_tag,
    get_asset_tagger_stats,
    get_caption_stats,
    insert_clip_user_tag,
    list_clip_user_tags,
    list_image_embedding_asset_ids,
    load_image_embeddings_with_relpaths,
)
from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

router = APIRouter()
_log = logging.getLogger(__name__)

_JOB_TYPE = "embedding_map"
_TAGGER_JOB_TYPE = "wd_tagger"
_TIMINGS_FILENAME = "embedding-map-timings.json"
_build_lock = threading.Lock()
_tagger_lock = threading.Lock()


def _get_conn(request: Request) -> Generator[sqlite3.Connection, None, None]:
    db_path = request.app.state.db_path
    if db_path is None:
        raise HTTPException(status_code=503, detail="Library not configured.")
    from takeout_rater.db.connection import open_db

    conn = open_db(db_path)
    try:
        yield conn
    finally:
        conn.close()


class _AddTagRequest(BaseModel):
    term: str


@router.get("/api/clip/tags")
def list_tags(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return all user-defined CLIP tagging terms.

    Returns JSON ``{"tags": ["term1", "term2", ...]}`` in creation order.
    """
    tags = list_clip_user_tags(conn)
    return JSONResponse({"tags": tags})


@router.post("/api/clip/tags", status_code=201)
def add_tag(
    body: _AddTagRequest,
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Add a new user-defined CLIP tagging term.

    Request body: ``{"term": "my custom tag"}``

    Returns ``409`` if the term already exists, ``400`` if the term is empty.
    The user-tag embedding cache is invalidated so the new term is picked up
    on the next ``/api/assets/{id}/clip-words`` call.
    """
    term = body.term.strip()
    if not term:
        raise HTTPException(status_code=400, detail="Tag term must not be empty.")

    inserted = insert_clip_user_tag(conn, term)
    if not inserted:
        raise HTTPException(status_code=409, detail=f"Tag '{term}' already exists.")

    # Invalidate the in-memory user-tag embedding caches
    request.app.state.clip_user_tags_matrix = None
    request.app.state.siglip2_user_tags_matrix = None

    tags = list_clip_user_tags(conn)
    return JSONResponse({"tags": tags}, status_code=201)


@router.delete("/api/clip/tags/{term}")
def remove_tag(
    term: str,
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Remove a user-defined CLIP tagging term.

    Returns ``404`` if the term does not exist.
    The user-tag embedding cache is invalidated.
    """
    deleted = delete_clip_user_tag(conn, term)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Tag '{term}' not found.")

    # Invalidate the in-memory user-tag embedding caches
    request.app.state.clip_user_tags_matrix = None
    request.app.state.siglip2_user_tags_matrix = None

    tags = list_clip_user_tags(conn)
    return JSONResponse({"tags": tags})


class _BuildMapRequest(BaseModel):
    clustering_method: Literal["kmeans", "hdbscan"] = "kmeans"
    max_clusters: int = Field(default=24, ge=1, le=200)
    embedding_model: Literal["clip", "siglip2"] = "clip"


@router.post("/api/clip/embedding-map/build", status_code=202)
def start_embedding_map_build(
    request: Request, body: _BuildMapRequest | None = None
) -> JSONResponse:
    """Start building the 3-D embedding map in the background.

    The build belongs to the server, not to the page that asked for it: any
    page can follow it with ``GET /api/clip/embedding-map/progress`` and fetch
    the result from ``GET /api/clip/embedding-map`` when it is done.

    When the photos are the same as in the current map, only the clustering is
    redone.  The current map stays available until the new one is ready, also
    when the build fails or is cancelled.

    Returns ``409`` if a build is already running.
    """
    _require_db(request)
    app = request.app
    body = body or _BuildMapRequest()
    with _build_lock:
        jobs = _get_jobs(app)
        existing = jobs.get(_JOB_TYPE)
        if existing is not None and existing.running:
            raise HTTPException(status_code=409, detail="The map is already being built.")
        job = JobProgress(job_type=_JOB_TYPE, running=True, message="Starting…")
        app.state.clip_map_progress = None
        jobs[_JOB_TYPE] = job

    timings_path = _configured_thumbs_dir(app).parent / _TIMINGS_FILENAME
    previous = getattr(app.state, "clip_embedding_map", None)

    def _is_current() -> bool:
        # False once another library was loaded, which replaces the job table.
        return _get_jobs(app).get(_JOB_TYPE) is job

    def _worker() -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = _open_worker_conn(app)
            model_key = (
                SIGLIP2_MODEL_KEY if body.embedding_model == "siglip2" else CLIP_L14_MODEL_KEY
            )
            asset_ids = list_image_embedding_asset_ids(conn, model_key)
            same_model = (
                previous is not None
                and previous.get("embedding_model", "clip") == body.embedding_model
            )
            same_photos = (
                same_model
                and previous is not None
                and asset_ids == [p["asset_id"] for p in previous["points"]]
            )
            progress = BuildProgress(
                CLUSTER_ONLY if same_photos else FULL_BUILD,
                n=len(asset_ids),
                clustering_method=body.clustering_method,
                timings=load_timings(timings_path),
                should_cancel=job.cancel_event.is_set,
            )
            if _is_current():
                app.state.clip_map_progress = progress

            if same_photos and previous is not None:
                result = recluster_embedding_map(
                    previous, progress, body.clustering_method, body.max_clusters
                )
            else:
                progress.begin(STAGE_LOAD)
                rows = load_image_embeddings_with_relpaths(conn, model_key)
                result = build_embedding_map(
                    rows, progress, body.clustering_method, body.max_clusters
                )
            result = {**result, "embedding_model": body.embedding_model}
            if job.cancel_event.is_set():
                raise BuildCancelled
            timings = progress.finish()
            if asset_ids:
                save_timings(timings_path, timings)
            if _is_current():
                app.state.clip_embedding_map = result
            job.processed = job.total = result["total"]
            job.message = f"Mapped {result['total']:,} photos."
        except BuildCancelled:
            job.message = "Cancelled."
        except Exception as exc:  # noqa: BLE001
            _log.exception("Embedding map build failed")
            job.error = str(exc) or type(exc).__name__
            job.message = f"Error: {job.error}"
        finally:
            if conn is not None:
                conn.close()
            job.done = True
            job.running = False

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-embedding-map").start()
    return JSONResponse({"status": "started"}, status_code=202)


@router.post("/api/clip/embedding-map/cancel")
def cancel_embedding_map_build(request: Request) -> JSONResponse:
    """Request cancellation of the running build.

    Takes effect at the next step or UMAP epoch.  Returns ``404`` when no
    build is running.
    """
    job = _get_jobs(request.app).get(_JOB_TYPE)
    if job is None or not job.running:
        raise HTTPException(status_code=404, detail="The map is not being built.")
    job.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


@router.get("/api/clip/embedding-map/progress")
def get_embedding_map_progress(request: Request) -> JSONResponse:
    """Return the state of the current or most recent map build.

    Safe to call at any time.  Returns JSON::

        {"active": true, "cancelled": false, "error": null,
         "message": "...", "fraction": 0.0..1.0,
         "elapsed_seconds": 12.3, "eta_seconds": 45.6 or null,
         "has_result": false}

    ``has_result`` tells whether ``GET /api/clip/embedding-map`` has a map to
    return, which can be the one from an earlier build.
    """
    job = _get_jobs(request.app).get(_JOB_TYPE)
    state: dict[str, object] = {
        "active": False,
        "cancelled": False,
        "error": None,
        "message": "",
        "fraction": 0.0,
        "elapsed_seconds": 0.0,
        "eta_seconds": None,
    }
    if job is not None:
        state |= {
            "active": job.running,
            "cancelled": job.cancel_event.is_set(),
            "error": job.error,
            "message": job.message,
        }
        progress: BuildProgress | None = getattr(request.app.state, "clip_map_progress", None)
        if job.running and progress is not None:
            state |= progress.snapshot()
    state["has_result"] = getattr(request.app.state, "clip_embedding_map", None) is not None
    return JSONResponse(state)


@router.get("/api/clip/embedding-map")
def get_embedding_map(request: Request) -> JSONResponse:
    """Return the most recently built 3-D map of all stored CLIP embeddings.

    The map is kept in memory until the library or its embeddings change.
    Returns ``404`` when none has been built yet; start one with
    ``POST /api/clip/embedding-map/build``.

    Returns
    -------
    JSON:

    .. code-block:: json

        {
            "points": [
                {"asset_id": 1, "x": 0.1, "y": -0.2, "z": 0.5,
                 "cluster_id": 0, "relpath": "Photos/img.jpg"}
            ],
            "clusters": [
                {"cluster_id": 0, "representative_asset_id": 1, "size": 42}
            ],
            "total": 500,
            "params": {
                "clustering_method": "kmeans",
                "max_clusters": 25
            }
        }
    """
    _require_db(request)
    result = getattr(request.app.state, "clip_embedding_map", None)
    if result is None:
        raise HTTPException(status_code=404, detail="The map has not been built yet.")
    return JSONResponse(result)


# ---------------------------------------------------------------------------
# Tag Cloud Settings & Multi-Label Tagger Job
# ---------------------------------------------------------------------------


class _TagCloudSettingsRequest(BaseModel):
    mode: Literal["vocab", "harvested", "tagger", "caption"] | None = None
    vocab: Literal["small", "ram", "openimages"] | None = None
    tagger_threshold: float | None = Field(default=None, ge=0.05, le=0.95)


class _StartTaggerRequest(BaseModel):
    rescore: bool = False


def _tagger_job_snapshot(request: Request) -> dict[str, object]:
    jobs = _get_jobs(request)
    job = jobs.get(_TAGGER_JOB_TYPE)
    if job is None:
        return {
            "running": False,
            "done": False,
            "cancelled": False,
            "processed": 0,
            "total": 0,
            "message": "",
            "error": None,
        }
    return {
        "running": job.running,
        "done": job.done,
        "cancelled": job.cancel_event.is_set(),
        "processed": job.processed,
        "total": job.total,
        "message": job.message,
        "error": job.error,
    }


def _tag_settings_payload(request: Request, conn: sqlite3.Connection) -> dict[str, object]:
    from takeout_rater.tagging.harvest import harvest_library_terms
    from takeout_rater.tagging.vocabularies import get_vocab_status
    from takeout_rater.tagging.wd_tagger import WD_TAGGER_MODEL_ID
    from takeout_rater.tagging.wd_tagger import is_available as wd_available

    settings = get_tag_cloud_settings()
    vocabs = get_vocab_status()
    cap_stats = get_caption_stats(conn)
    tagger_stats = get_asset_tagger_stats(conn, WD_TAGGER_MODEL_ID)

    # Lightweight cached count of harvested terms scoped per active library
    lib_key = str(getattr(request.app.state, "db_path", "") or "")
    counts_map = getattr(request.app.state, "harvested_term_counts", None)
    if not isinstance(counts_map, dict):
        counts_map = {}
        request.app.state.harvested_term_counts = counts_map
    cached_harv_count = counts_map.get(lib_key)
    if cached_harv_count is None:
        _, cached_harv_count = harvest_library_terms(conn)
        counts_map[lib_key] = cached_harv_count

    return {
        "settings": settings,
        "vocabs": vocabs,
        "harvest": {
            "harvested_count": cached_harv_count,
        },
        "tagger": {
            "available": wd_available(),
            "model_id": WD_TAGGER_MODEL_ID,
            **tagger_stats,
            "job": _tagger_job_snapshot(request),
        },
        "captions": cap_stats,
    }


@router.get("/api/clip/tag-settings")
def get_tag_settings(
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return active tag-cloud settings and status for all 4 tag-cloud modes."""
    return JSONResponse(_tag_settings_payload(request, conn))


@router.post("/api/clip/tag-settings")
def update_tag_settings(
    body: _TagCloudSettingsRequest,
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Persist tag-cloud mode, vocabulary tier, and/or tagger threshold."""
    try:
        set_tag_cloud_settings(
            mode=body.mode,
            vocab=body.vocab,
            tagger_threshold=body.tagger_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(_tag_settings_payload(request, conn))


@router.post("/api/clip/tag-settings/refresh-harvest")
def refresh_harvested_vocab(
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Re-harvest terms from library captions & prompts and invalidate cached embeddings."""
    from takeout_rater.tagging.harvest import harvest_library_terms

    lib_key = str(getattr(request.app.state, "db_path", "") or "")
    request.app.state.harvested_vocab_matrices = {}
    _, count = harvest_library_terms(conn)
    request.app.state.harvested_term_counts = {lib_key: count}
    return JSONResponse(_tag_settings_payload(request, conn))


@router.post("/api/tags/start", status_code=202)
def start_wd_tagger(
    request: Request,
    body: _StartTaggerRequest | None = None,
) -> JSONResponse:
    """Start batch WD-EVA02-Large-Tagger-v3 inference in the background."""
    from takeout_rater.tagging.wd_tagger import is_available as wd_available
    from takeout_rater.tagging.wd_tagger import run_wd_tagger_job

    db_path = _require_db(request)
    if not wd_available():
        raise HTTPException(
            status_code=503,
            detail="WD-EVA02 tagger requires torch, timm, and huggingface_hub.",
        )

    rescore = bool(body.rescore) if body is not None else False
    jobs = _get_jobs(request)
    with _tagger_lock:
        existing = jobs.get(_TAGGER_JOB_TYPE)
        if existing is not None and existing.running:
            raise HTTPException(status_code=409, detail="Tagger job is already running.")

        job = JobProgress(_TAGGER_JOB_TYPE)
        job.running = True
        job.message = "Starting WD-EVA02 tagger…"
        jobs[_TAGGER_JOB_TYPE] = job

    photos_root = getattr(request.app.state, "photos_root", None)
    thumbs_dir = _configured_thumbs_dir(request)

    def _worker() -> None:
        conn = _open_worker_conn(db_path)
        try:

            def _on_progress(processed: int, total: int, msg: str) -> None:
                job.processed = processed
                job.total = total
                job.message = msg

            summary = run_wd_tagger_job(
                conn,
                photos_root,
                thumbs_dir,
                rescore=rescore,
                on_progress=_on_progress,
                is_cancelled=job.cancel_event.is_set,
            )
            if job.cancel_event.is_set():
                job.message = f"Cancelled after tagging {summary['processed']:,} photo(s)."
            else:
                job.message = (
                    f"Tagged {summary['processed']:,} photo(s)"
                    + (f" ({summary['errors']} skipped)" if summary["errors"] else "")
                    + "."
                )
            job.done = True
        except Exception as exc:  # noqa: BLE001
            _log.exception("WD tagger job failed")
            job.error = str(exc)
            job.message = f"Failed: {exc}"
        finally:
            job.running = False
            conn.close()

    threading.Thread(target=_worker, daemon=True, name="wd-tagger").start()
    return JSONResponse(
        {"status": "started", "job": _tagger_job_snapshot(request)}, status_code=202
    )


@router.get("/api/tags/status")
def wd_tagger_status(
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return WD-EVA02 tagger coverage and background job progress."""
    from takeout_rater.tagging.wd_tagger import WD_TAGGER_MODEL_ID
    from takeout_rater.tagging.wd_tagger import is_available as wd_available

    stats = get_asset_tagger_stats(conn, WD_TAGGER_MODEL_ID)
    return JSONResponse(
        {
            "available": wd_available(),
            "model_id": WD_TAGGER_MODEL_ID,
            **stats,
            "job": _tagger_job_snapshot(request),
        }
    )


@router.post("/api/tags/cancel")
def cancel_wd_tagger(request: Request) -> JSONResponse:
    """Request cancellation of a running WD-EVA02 tagging job."""
    jobs = _get_jobs(request)
    job = jobs.get(_TAGGER_JOB_TYPE)
    if job is not None and job.running:
        job.cancel_event.set()
        job.message = "Cancelling…"
    return JSONResponse({"job": _tagger_job_snapshot(request)})
