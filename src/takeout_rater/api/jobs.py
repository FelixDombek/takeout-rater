"""FastAPI router for background job management.

Exposes endpoints to trigger and monitor long-running operations:
- Index (initial scan or re-index of the Takeout folder)
- Scoring (run available scorers over indexed assets)
- Clustering (group near-duplicates by pHash)
- Export (copy best-of-cluster assets to the export folder)
- Rescan (re-process assets through the indexing pipeline, updating indexer_version)

Each operation runs in a background thread.  Progress is stored in
``app.state.jobs`` (a dict keyed by job type string) and can be polled via
``GET /api/jobs/status``.

Endpoints
---------
GET  /api/jobs/status            – status of all (or a specific) background job
GET  /api/jobs/scorers           – list available scorers
POST /api/jobs/index/start       – start initial indexing (or re-index)
POST /api/jobs/score/start       – start scoring (optional scorer_id body field)
POST /api/jobs/cluster/start     – start clustering
POST /api/jobs/export/start      – start best-of-cluster export
POST /api/jobs/rescan/start      – start library rescan (update indexer_version)
POST /api/jobs/rescan/cancel     – cancel the running library rescan
POST /api/jobs/trips/start       – (re-)detect trips and events
POST /api/jobs/smart_albums/start – (re-)suggest smart albums from CLIP clusters
POST /api/jobs/send_immich_scores/start  – send scores to Immich
POST /api/jobs/send_immich_scores/cancel – cancel the running send
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from takeout_rater.api.smart_albums import SmartAlbumsBody
from takeout_rater.api.trips import TripDetectBody

router = APIRouter()
_log = logging.getLogger(__name__)
_REAL_THREAD = threading.Thread

# ---------------------------------------------------------------------------
# Job progress dataclass
# ---------------------------------------------------------------------------

_JOB_TYPES = (
    "index",
    "score",
    "cluster",
    "export",
    "rescan",
    "embed",
    "detect_faces",
    "cluster_faces",
    "import_immich_faces",
    "send_immich_scores",
    "geocode",
    "ocr",
    "caption",
    "trips",
    "smart_albums",
    "embedding_map",
    "delete",
)


@dataclass
class JobProgress:
    """State for a single background job.

    Attributes:
        running: ``True`` while the job thread is active.
        done: ``True`` once the job has finished (success or error).
        error: Human-readable error message, or ``None`` on success.
        message: Short human-readable status line (updated during the run).
        processed: General-purpose "items processed so far" counter.  For
            ``"index"`` this is the number of folders scanned during scan phase,
            then resets to asset count during processing phase; for ``"score"``
            it is the number of assets scored; for ``"rescan"`` it is assets
            rescanned.
        total: Total items to process (0 until the count is known).
        current_item: Current item being processed (e.g., directory path for
            ``"index"`` / ``"rescan"``).  Empty string if unavailable.
        current_scorer_id: For the ``"score"`` job, the scorer currently being
            run.  Empty string when no specific scorer is active.
        current_variant_id: For the ``"score"`` job, the variant of the scorer
            currently being run.  Empty string when no variant is active or the
            scorer does not use variants.
        current_scorer_ids: For the ``"score"`` job, every scorer in the
            current shared-decode pass (several variants run together).
        job_type: One of ``"index"``, ``"score"``, ``"cluster"``,
            ``"export"``, ``"rescan"``.
        cancel_event: Set this event to request cancellation of the running
            job.  The worker checks it between batches and exits early.
        diagnostics: Optional job-specific counters and timing information.
            For indexing this contains stage-level timing and throughput
            counters surfaced in the Jobs UI.
    """

    job_type: str = ""
    running: bool = False
    done: bool = False
    error: str | None = None
    message: str = ""
    processed: int = 0
    total: int = 0
    current_item: str = ""
    current_scorer_id: str = ""
    current_variant_id: str = ""
    current_scorer_ids: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.time)
    phase_started_at: float = field(default_factory=time.time)


def _get_jobs(app: object) -> dict[str, JobProgress]:
    """Return (and lazily initialise) ``app.state.jobs``."""
    jobs: dict[str, JobProgress] | None = getattr(app.state, "jobs", None)  # type: ignore[union-attr]
    if jobs is None:
        jobs = {}
        app.state.jobs = jobs  # type: ignore[union-attr]
    return jobs


def cancel_all_jobs(app: object, wait_seconds: float = 5.0) -> list[str]:
    """Cancel every running background job and give the app a fresh job table.

    Called whenever a library is loaded (a new one via setup, or a known one
    via switch-library).  Jobs belong to the library they were started on: each
    worker holds its own connection to that library's DB, so letting them run
    on would keep writing to the old library and block new jobs of the same
    type (``409``) on the new one.

    Sets every running job's cancel event, then waits up to *wait_seconds* for
    the workers to reach a checkpoint and stop.  Afterwards ``app.state.jobs``
    is replaced by an empty dict, so the new library starts with a clean job
    list even if a worker is still winding down.  Such a worker only updates
    its own (now detached) :class:`JobProgress` and its own DB connection.

    Args:
        app: The FastAPI application instance.
        wait_seconds: How long to wait for cancelled workers to stop.

    Returns:
        The job types that were running when this was called.
    """
    jobs = _get_jobs(app)
    running = [p for p in jobs.values() if p.running]
    for p in running:
        p.cancel_event.set()
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while any(p.running for p in running) and time.monotonic() < deadline:
        time.sleep(0.05)
    still_running = [p.job_type for p in running if p.running]
    if still_running:
        _log.warning(
            "Library changed; job(s) still stopping in the background: %s",
            ", ".join(still_running),
        )
    # Remember workers that are still winding down: they hold a connection to
    # the library they started on, so ``reset-library`` must keep refusing
    # while any of them runs (see :func:`running_job_types`).
    detached: list[JobProgress] = getattr(app.state, "detached_jobs", None) or []  # type: ignore[union-attr]
    detached = [p for p in detached if p.running]
    detached.extend(p for p in running if p.running)
    app.state.detached_jobs = detached  # type: ignore[union-attr]
    app.state.jobs = {}  # type: ignore[union-attr]
    # Drop any queued deletion batches belonging to the previous library.
    app_state = getattr(app, "state", None)
    del_lock = getattr(app_state, "delete_runner_lock", None)
    if del_lock is not None:
        with del_lock:
            pending = getattr(app_state, "delete_pending_batches", None)
            if pending is not None:
                pending.clear()
            inflight = getattr(app_state, "delete_inflight_ids", None)
            if inflight is not None:
                inflight.clear()
    # The CLIP page shows the last map on load; it must not be the old library's.
    app.state.clip_embedding_map = None  # type: ignore[union-attr]
    return [p.job_type for p in running]


def running_job_types(app: object) -> list[str]:
    """Return the types of all running jobs, including detached ones.

    Detached jobs are workers that :func:`cancel_all_jobs` asked to stop on a
    library change but that had not stopped yet; they no longer appear in
    ``app.state.jobs`` yet may still hold a DB connection.
    """
    jobs = getattr(app.state, "jobs", None) or {}  # type: ignore[union-attr]
    detached = getattr(app.state, "detached_jobs", None) or []  # type: ignore[union-attr]
    types = [jt for jt, p in jobs.items() if getattr(p, "running", False)]
    types += [f"{p.job_type} (stopping)" for p in detached if p.running]
    return types


def _job_status_dict(p: JobProgress) -> dict:
    elapsed = round(max(0.0, time.time() - p.phase_started_at), 3) if p.running else 0.0
    return {
        "job_type": p.job_type,
        "running": p.running,
        "done": p.done,
        "error": p.error,
        "message": p.message,
        "processed": p.processed,
        "total": p.total,
        "current_item": p.current_item,
        "current_scorer_id": p.current_scorer_id,
        "current_variant_id": p.current_variant_id,
        "current_scorer_ids": p.current_scorer_ids,
        "diagnostics": p.diagnostics,
        "cancelled": p.cancel_event.is_set(),
        "started_at": p.started_at,
        "phase_started_at": p.phase_started_at,
        "elapsed_seconds": elapsed,
    }


def _invalidate_clip_caches(app_state: object) -> None:
    """Drop the cached CLIP L/14 search matrix and 3-D embedding map."""
    from takeout_rater.api.search import invalidate_search_indexes
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

    invalidate_search_indexes(app_state, CLIP_L14_MODEL_KEY)
    if hasattr(app_state, "clip_embedding_map"):
        app_state.clip_embedding_map = None  # type: ignore[attr-defined]


def _require_db(request: Request) -> None:
    if request.app.state.db_conn is None:
        raise HTTPException(status_code=503, detail="Library not configured.")


def _require_photos_root(request: Request) -> Path:
    _require_db(request)
    photos_root: Path | None = request.app.state.photos_root
    if photos_root is None:
        raise HTTPException(status_code=503, detail="Library not configured.")
    return photos_root


def _open_worker_conn(app: object) -> sqlite3.Connection:
    """Open the exact configured library DB for a background worker.

    Prefer ``app.state.db_path`` because it is the canonical DB selected by
    setup/switch-library.  If only ``db_root`` is present, derive the configured
    DB from that state root.
    """
    db_path: Path | None = getattr(app.state, "db_path", None)  # type: ignore[union-attr]
    if db_path is not None:
        from takeout_rater.db.connection import open_db

        return open_db(db_path)

    db_root: Path | None = getattr(app.state, "db_root", None)  # type: ignore[union-attr]
    if db_root is None:
        raise RuntimeError("Library DB root is not configured.")
    from takeout_rater.db.connection import open_library_db

    return open_library_db(db_root)


def _configured_thumbs_dir(app: object) -> Path:
    thumbs_dir: Path | None = getattr(app.state, "thumbs_dir", None)  # type: ignore[union-attr]
    if thumbs_dir is not None:
        return thumbs_dir

    db_root: Path | None = getattr(app.state, "db_root", None)  # type: ignore[union-attr]
    if db_root is None:
        raise RuntimeError("Library DB root is not configured.")
    from takeout_rater.db.connection import library_state_dir

    return library_state_dir(db_root) / "thumbs"


def _configured_photos_root(app: object) -> Path | None:
    """Return the root that asset relpaths are relative to, when accessible."""
    return getattr(app.state, "photos_root", None)  # type: ignore[no-any-return,union-attr]


# ---------------------------------------------------------------------------
# GET /api/jobs/status
# ---------------------------------------------------------------------------


def _status_with_extras(request: Request, p: JobProgress) -> dict[str, object]:
    """Return ``_job_status_dict(p)`` enriched with live map-build progress."""
    d = _job_status_dict(p)
    if p.job_type == "embedding_map" and p.running and p.total == 0:
        map_prog = getattr(request.app.state, "clip_map_progress", None)
        if map_prog is not None:
            snap = map_prog.snapshot()
            frac = float(snap.get("fraction", 0.0) or 0.0)
            d["processed"] = max(0, min(1000, round(frac * 1000)))
            d["total"] = 1000
            if snap.get("message"):
                d["message"] = str(snap["message"])
    return d


@router.get("/api/jobs/status")
def jobs_status(request: Request, job_type: str | None = None) -> JSONResponse:
    """Return current status for all jobs (or a specific job).

    Query params
    ------------
    job_type : str, optional
        Specific job type (e.g. ``score``, ``cluster``, ``export``, ``rescan``).
        When omitted all job statuses are returned as a list.
    """
    jobs = _get_jobs(request.app)
    if job_type is not None:
        if job_type not in _JOB_TYPES:
            raise HTTPException(status_code=400, detail=f"Unknown job_type: {job_type!r}")
        p = jobs.get(job_type)
        if p is None:
            return JSONResponse(
                {
                    "job_type": job_type,
                    "running": False,
                    "done": False,
                    "error": None,
                    "message": "",
                    "processed": 0,
                    "total": 0,
                    "current_item": "",
                    "current_scorer_id": "",
                    "current_variant_id": "",
                    "diagnostics": {},
                    "cancelled": False,
                    "started_at": None,
                    "phase_started_at": None,
                    "elapsed_seconds": 0.0,
                }
            )
        return JSONResponse(_status_with_extras(request, p))

    # Return all
    statuses = []
    for jt in _JOB_TYPES:
        p = jobs.get(jt)
        if p is None:
            statuses.append(
                {
                    "job_type": jt,
                    "running": False,
                    "done": False,
                    "error": None,
                    "message": "",
                    "processed": 0,
                    "total": 0,
                    "current_item": "",
                    "current_scorer_id": "",
                    "current_variant_id": "",
                    "diagnostics": {},
                    "cancelled": False,
                    "started_at": None,
                    "phase_started_at": None,
                    "elapsed_seconds": 0.0,
                }
            )
        else:
            statuses.append(_status_with_extras(request, p))
    return JSONResponse(statuses)


# ---------------------------------------------------------------------------
# Index job helper (used by both POST /api/jobs/index/start and by config_routes)
# ---------------------------------------------------------------------------


def _start_index_job(app: Any, photos_root: Path, db_root: Path) -> None:
    """Launch a background thread that indexes *photos_root*.

    Progress is stored in ``app.state.jobs["index"]`` as a :class:`JobProgress`
    entry so that it is visible in the unified job queue.  The ``message``
    field surfaces directory-level progress (phase, dirs_scanned, current_dir).

    Args:
        app: The FastAPI application instance.
        photos_root: The directory that directly contains the album sub-folders.
        db_root: Directory for the ``takeout-rater/`` state (DB, thumbnails).

    If an indexing run is already active, this call is a no-op.
    """
    jobs = _get_jobs(app)
    existing = jobs.get("index")
    if existing is not None and existing.running:
        return

    progress = JobProgress(job_type="index", running=True, message="Starting\u2026")
    jobs["index"] = progress

    _db_root = db_root  # capture for closure

    def _worker() -> None:
        from takeout_rater.config import get_performance_settings
        from takeout_rater.db.connection import (
            open_library_db as _open,
        )
        from takeout_rater.indexing.run import IndexProgress, run_index

        last_phase = ""

        def _cb(p: IndexProgress) -> None:
            nonlocal last_phase
            if p.phase != last_phase:
                last_phase = p.phase
                progress.phase_started_at = time.time()
            # Scan phase: count folders
            # Processing phase: count assets (reset at transition)
            if p.phase == "scanning":
                progress.total = p.total_dirs
                progress.processed = p.dirs_scanned
            else:
                progress.total = p.found
                progress.processed = p.indexed

            progress.diagnostics = dict(p.diagnostics)
            progress.current_item = p.current_dir
            if p.phase == "scanning" and p.total_dirs > 0:
                msg = (
                    f"Scanning folders ({p.dirs_scanned}\u202f/\u202f{p.total_dirs})"
                    + (f"\u2002\u2013\u2002{p.current_dir}" if p.current_dir else "")
                    + "\u2026"
                )
            elif p.phase == "loading_models":
                msg = "Loading embedding models\u2026"
            elif p.phase == "pruning":
                msg = "Removing photos that are no longer on disk\u2026"
            elif p.phase == "processing":
                if p.found > 0:
                    msg = f"Processing\u2026 {p.indexed}\u202f/\u202f{p.found}"
                else:
                    msg = "Processing\u2026"
            else:
                msg = "Scanning for photos\u2026"
            progress.message = msg

        worker_conn = _open(_db_root)
        try:
            perf: dict[str, Any] = get_performance_settings()
            clip_accel = "tensorrt" if perf["accelerator"] == "tensorrt" else "torch"
            result = run_index(
                photos_root,
                worker_conn,
                db_root=_db_root,
                on_progress=_cb,
                cancel_check=progress.cancel_event.is_set,
                clip_batch_size=int(perf["clip_batch_size"]),
                clip_accelerator=clip_accel,
                clip_fp16=bool(perf["clip_fp16"]),
            )
            progress.diagnostics = dict(result.diagnostics)
            progress.total = result.found
            progress.processed = result.indexed
            progress.current_item = ""
            if result.error:
                progress.error = result.error
                progress.message = f"Error: {result.error}"
            elif result.cancelled:
                progress.message = f"Indexing cancelled — {result.indexed} photo(s) processed."
            else:
                progress.message = f"Indexed {result.indexed} photo(s)."
                if result.pruned:
                    progress.message += (
                        f" Removed {result.pruned} photo(s) that are no longer on disk."
                    )
                elif result.prune_skipped_reason:
                    progress.message += (
                        f" Skipped removing missing photos: {result.prune_skipped_reason}."
                    )
                named = _geocode_after_index(worker_conn, progress, jobs)
                if named:
                    progress.message += f" Added place names for {named} photo(s)."
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()
            # CLIP and SigLIP 2 embeddings may have been written (even on error
            # or cancel); drop cached search matrices so the next search reloads.
            _invalidate_clip_caches(app.state)
            from takeout_rater.api.search import invalidate_search_indexes

            invalidate_search_indexes(app.state)

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-indexer")
    thread.start()


def _geocode_after_index(
    conn: sqlite3.Connection, progress: JobProgress, jobs: dict[str, JobProgress]
) -> int:
    """Look up place names for new or moved photos after an index or rescan run.

    Returns the number of photos that got a place name.  Skipped when a manual
    place-name job is already running; honours the calling job's cancel
    button; never fails the calling job.  The caller's ``message`` is restored
    afterwards so its final status line is kept.
    """
    manual = jobs.get("geocode")
    if manual is not None and manual.running:
        return 0
    saved_message = progress.message
    geo_start = time.perf_counter()
    try:
        from takeout_rater.geo.library import geocode_library

        progress.message = "Looking up place names\u2026"
        res = geocode_library(conn, missing_only=True, cancel_check=progress.cancel_event.is_set)
        geo_seconds = time.perf_counter() - geo_start
        if progress.job_type == "index":
            progress.diagnostics = {
                **progress.diagnostics,
                "places_processed": res.processed,
                "places_named": res.named,
                "places_removed": res.removed,
                "geocode_seconds": geo_seconds,
            }
        return res.named
    except Exception:  # noqa: BLE001
        _log.exception("Place-name lookup after indexing failed")
        if progress.job_type == "index":
            progress.diagnostics = {
                **progress.diagnostics,
                "geocode_seconds": time.perf_counter() - geo_start,
            }
        return 0
    finally:
        progress.message = saved_message


# ---------------------------------------------------------------------------
# POST /api/jobs/index/start
# ---------------------------------------------------------------------------


@router.post("/api/jobs/index/start")
def start_index_job(request: Request) -> JSONResponse:
    """Start a background index run (or re-index).

    Scans the Takeout folder and upserts newly discovered assets into the
    library.  Useful after adding new Takeout archives or if the initial
    setup index was interrupted.

    Returns ``409`` if an index job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("index")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="An index job is already running.")

    _start_index_job(
        request.app,
        request.app.state.photos_root,
        db_root=request.app.state.db_root,
    )
    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/index/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/index/cancel")
def cancel_index_job(request: Request) -> JSONResponse:
    """Request cancellation of the currently running index job.

    Sets the cancel event on the running job so workers skip remaining
    assets.  Returns ``404`` if no index job is running.
    """
    jobs = _get_jobs(request.app)
    p = jobs.get("index")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No index job is currently running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/embed/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/embed/cancel")
def cancel_embed_job(request: Request) -> JSONResponse:
    """Request cancellation of the running embed job (``404`` if none is running).

    Embeddings already written are kept; restarting the job resumes from there.
    """
    jobs = _get_jobs(request.app)
    p = jobs.get("embed")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No embed job is currently running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# GET /api/jobs/scorers
# ---------------------------------------------------------------------------


_SCORER_SPEC_CACHE: dict[type[object], dict[str, object]] = {}


def _serialize_scorer_static(cls: type[Any]) -> dict[str, object]:
    """Serialize static metadata for *cls* once (cached for fast ``/api/jobs/scorers``)."""
    cached = _SCORER_SPEC_CACHE.get(cls)
    if cached is not None:
        return cached
    spec = cls.spec()
    entry: dict[str, object] = {
        "id": spec.scorer_id,
        "name": spec.display_name,
        "description": spec.description,
        "technical_description": spec.technical_description,
        "version": spec.version,
        "requires_extras": list(spec.requires_extras),
        "variants": [
            {
                "id": v.variant_id,
                "name": v.display_name,
                "description": v.description,
                "metrics": [
                    {
                        "key": m.key,
                        "name": m.display_name,
                        "description": m.description,
                        "min_value": m.min_value,
                        "max_value": m.max_value,
                        "higher_is_better": m.higher_is_better,
                    }
                    for m in spec.metrics_for_variant(v.variant_id)
                ],
            }
            for v in spec.variants
        ],
    }
    _SCORER_SPEC_CACHE[cls] = entry
    return entry


@router.get("/api/jobs/scorers")
def list_available_scorers() -> JSONResponse:
    """Return a list of scorers with metadata for the Scoring page.

    Each item has ``id``, ``name``, ``description``, ``technical_description``,
    ``version``, ``available``, and ``variants`` (incl. ``metrics``) fields.
    """
    from takeout_rater.scoring.scorers.registry import list_scorers

    result = []
    for cls in list_scorers():
        item = dict(_serialize_scorer_static(cls))
        item["available"] = cls.is_available()
        result.append(item)
    return JSONResponse(result)


# ---------------------------------------------------------------------------
# POST /api/jobs/score/start
# ---------------------------------------------------------------------------


class _ScoreStartBody(BaseModel):
    scorer_id: str | None = None
    variant_id: str | None = None
    rerun: bool = False


def _close_scorers(scorers: list[object]) -> None:
    """Close and drop every scorer so its models are freed before the next pass.

    Runs in its own frame so no loop variable or bound ``close`` method keeps
    the last scorer (and its GPU weights) alive while the next pass loads.
    """
    for scorer in scorers:
        close = getattr(scorer, "close", None)
        if callable(close):
            close()
    scorers.clear()
    torch_mod = sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda_mod is not None and cuda_mod.is_available():
        import gc

        gc.collect()
        cuda_mod.empty_cache()


@router.post("/api/jobs/score/start")
def start_score_job(body: _ScoreStartBody, request: Request) -> JSONResponse:
    """Start a background scoring run.

    Triggers scoring for all available scorers (or a specific one when
    ``scorer_id`` is supplied).  Returns ``409`` if a score job is already
    running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("score")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A score job is already running.")

    progress = JobProgress(job_type="score", running=True, message="Starting…")
    jobs["score"] = progress

    scorer_id = body.scorer_id
    variant_id = body.variant_id
    rerun = body.rerun

    def _worker() -> None:
        import os
        import time

        from takeout_rater.db.connection import enable_bulk_writes
        from takeout_rater.scoring.pipeline import (
            DEFAULT_SCORE_BATCH_SIZE,
            default_group_budget_mb,
            plan_scorer_groups,
            run_scorer_group,
        )
        from takeout_rater.scoring.scorers.base import LibraryScorer, ScorerNotApplicableError
        from takeout_rater.scoring.scorers.registry import list_scorers

        worker_conn = _open_worker_conn(request.app)
        # Score rows are re-creatable, so skip the per-commit fsync.
        enable_bulk_writes(worker_conn)
        thumbs_dir = _configured_thumbs_dir(request.app)
        from takeout_rater.config import get_performance_settings

        configured_score_bs = int(
            get_performance_settings().get("score_batch_size", DEFAULT_SCORE_BATCH_SIZE)  # type: ignore[arg-type]
        )
        env_score_bs = os.environ.get("TAKEOUT_RATER_SCORE_BATCH_SIZE", "").strip()
        if env_score_bs:
            try:
                score_batch_size = max(1, int(env_score_bs))
            except ValueError:
                score_batch_size = configured_score_bs
        else:
            score_batch_size = configured_score_bs
        score_job_started = time.perf_counter()
        progress.diagnostics = {
            "score_variants_total": 0,
            "score_variants_completed": 0,
            "score_job_seconds": 0.0,
            "score_batch_size": score_batch_size,
        }
        state_lock = threading.Lock()
        scorer_statuses: dict[str, dict[str, str]] = {}

        def _set_scorer_status_locked(sid: str, text: str, kind: str = "ok") -> None:
            scorer_statuses[sid] = {"text": text, "kind": kind}
            progress.diagnostics["scorer_statuses"] = dict(scorer_statuses)

        try:
            asset_count_row = worker_conn.execute("SELECT COUNT(*) FROM assets").fetchone()
            asset_count = (
                int(asset_count_row[0])
                if asset_count_row is not None and asset_count_row[0] is not None
                else 0
            )
            progress.diagnostics["score_assets_total"] = asset_count
            if asset_count == 0:
                progress.message = "Scoring complete."
                progress.running = False
                progress.done = True
                progress.diagnostics["score_job_seconds"] = time.perf_counter() - score_job_started
                return

            # ── Run scorers ──────────────────────────────────────────────────
            # Build the list of (scorer_id, variant_id, display_name) tuples to run.
            # When no specific scorer is requested every available scorer is
            # run for all of its variants.
            if scorer_id:
                target_cls = next(
                    (cls for cls in list_scorers() if cls.spec().scorer_id == scorer_id), None
                )
                if target_cls is None:
                    raise RuntimeError(f"Unknown scorer: {scorer_id}")
                spec = target_cls.spec()
                target_vars = (
                    [v for v in spec.variants if v.variant_id == variant_id]
                    if variant_id
                    else spec.variants
                )
                scorer_variants = [
                    (scorer_id, v.variant_id, f"{spec.display_name} {v.display_name}")
                    for v in target_vars
                ]
            else:
                scorer_variants = [
                    (spec.scorer_id, v.variant_id, f"{spec.display_name} {v.display_name}")
                    for cls in list_scorers(available_only=True)
                    for spec in [cls.spec()]
                    for v in spec.variants
                ]

            total_pairs = len(scorer_variants)
            cls_by_id = {cls.spec().scorer_id: cls for cls in list_scorers()}
            for sid, _vid, _name in scorer_variants:
                if not cls_by_id[sid].is_available():
                    raise RuntimeError(
                        f"Scorer {sid!r} is not available. Install the required "
                        f"extras: {cls_by_id[sid].spec().requires_extras}"
                    )

            from takeout_rater.db.queries import (
                count_unscored_assets,
                list_asset_ids_without_score,
            )

            # Count how many requested variants belong to each scorer so we know
            # when a multi-variant scorer has finished all of its variants.
            variants_per_scorer: dict[str, int] = {}
            ordered_sids: list[str] = []
            variants_by_sid: dict[str, list[tuple[str, str, str]]] = {}
            for item in scorer_variants:
                sid = item[0]
                if sid not in variants_by_sid:
                    ordered_sids.append(sid)
                    variants_by_sid[sid] = []
                variants_by_sid[sid].append(item)
                variants_per_scorer[sid] = variants_per_scorer.get(sid, 0) + 1

            completed_variants = 0
            completed_passes = 0
            already_complete_variants = 0
            total_scored_all = 0
            variants_done_by_scorer: dict[str, int] = {}
            scored_by_scorer: dict[str, int] = {}
            skipped_by_scorer: dict[str, str] = {}
            progress.diagnostics["scorer_statuses"] = scorer_statuses
            progress.diagnostics["score_variants_total"] = total_pairs
            active_main_sids: list[str] = []
            active_cpu_sids: list[str] = []
            active_cpu_label = ""
            cpu_errors: list[BaseException] = []
            promptable_cache: dict[str, set[int]] = {}

            def _get_promptable_ids(conn: sqlite3.Connection) -> set[int]:
                cached = promptable_cache.get("ids")
                if cached is not None:
                    return cached
                from takeout_rater.captioning.prompts import list_promptable_asset_ids

                ids = list_promptable_asset_ids(conn)
                promptable_cache["ids"] = ids
                return ids

            def _sync_active_scorers() -> None:
                progress.current_scorer_ids = list(
                    dict.fromkeys([*active_main_sids, *active_cpu_sids])
                )

            def _format_queued_status(total_requested: int, pending_counts: list[int]) -> str:
                n_pending_vars = len(pending_counts)
                if n_pending_vars == 1:
                    n = pending_counts[0]
                    noun = "asset" if n == 1 else "assets"
                    if total_requested > 1:
                        return f"Queued — {n:,} {noun} to score (1 of {total_requested} variants)"
                    return f"Queued — {n:,} {noun} to score"
                if len(set(pending_counts)) == 1:
                    n = pending_counts[0]
                    noun = "asset" if n == 1 else "assets"
                    return f"Queued — {n_pending_vars} variants ({n:,} {noun} each)"
                return f"Queued — {n_pending_vars} variants (up to {max(pending_counts):,} assets)"

            def _record_variant_outcome(
                sid: str,
                *,
                scored_count: int = 0,
                skipped_reason: str | None = None,
                cancelled_run: bool = False,
            ) -> None:
                nonlocal total_scored_all
                with state_lock:
                    total_scored_all += scored_count
                    scored_by_scorer[sid] = scored_by_scorer.get(sid, 0) + scored_count
                    variants_done_by_scorer[sid] = variants_done_by_scorer.get(sid, 0) + 1
                    if skipped_reason:
                        skipped_by_scorer[sid] = skipped_reason
                    total_for_sid = variants_per_scorer.get(sid, 1)
                    if variants_done_by_scorer[sid] < total_for_sid:
                        if cancelled_run:
                            _set_scorer_status_locked(sid, "Cancelled.", "warn")
                        else:
                            remaining = total_for_sid - variants_done_by_scorer[sid]
                            done_n = scored_by_scorer[sid]
                            v_word = "variant" if remaining == 1 else "variants"
                            _set_scorer_status_locked(
                                sid,
                                f"Scored {done_n:,} asset{'s' if done_n != 1 else ''} so far "
                                f"({remaining} {v_word} remaining)\u2026",
                                "info",
                            )
                        return
                    if cancelled_run:
                        _set_scorer_status_locked(sid, "Cancelled.", "warn")
                    elif sid in skipped_by_scorer and scored_by_scorer[sid] == 0:
                        _set_scorer_status_locked(
                            sid, f"Skipped — {skipped_by_scorer[sid]}", "warn"
                        )
                    elif scored_by_scorer[sid] > 0:
                        n = scored_by_scorer[sid]
                        _set_scorer_status_locked(
                            sid, f"\u2713 Scored {n:,} asset{'s' if n != 1 else ''}.", "ok"
                        )
                    else:
                        _set_scorer_status_locked(
                            sid, "\u2713 All assets are already scored.", "ok"
                        )

            def _pending_count_for_variant(
                conn: sqlite3.Connection, sid: str, vid: str
            ) -> tuple[int, str | None]:
                """Return ``(pending_assets, not_applicable_reason)`` without loading models."""
                cls = cls_by_id[sid]
                spec = cls.spec()
                if issubclass(cls, LibraryScorer):
                    inst = cls.create(variant_id=vid)
                    assert isinstance(inst, LibraryScorer)
                    na_reason = inst.check_applicable(conn)
                    if na_reason is not None:
                        return 0, na_reason
                    if rerun:
                        return asset_count, None
                    try:
                        return inst.pending_count(conn, scorer_version=spec.version), None
                    except ScorerNotApplicableError as exc:
                        return 0, str(exc)

                variant_metrics = spec.metrics_for_variant(vid)
                variant_spec = next((v for v in spec.variants if v.variant_id == vid), None)
                first_metric = (
                    variant_spec.primary_metric_key
                    if variant_spec is not None and variant_spec.primary_metric_key is not None
                    else (variant_metrics[0].key if variant_metrics else None)
                )
                if getattr(cls, "requires_prompt", False):
                    promptable = _get_promptable_ids(conn)
                    if not promptable:
                        return (
                            0,
                            f"{spec.display_name} needs an embedded generation prompt or an "
                            "auto-generated caption. Run Auto-Captioning (Florence-2) on the "
                            "Jobs or Search page first.",
                        )
                    if rerun or first_metric is None:
                        return len(promptable), None
                    unscored = list_asset_ids_without_score(
                        conn, sid, vid, first_metric, scorer_version=spec.version
                    )
                    return sum(1 for aid in unscored if aid in promptable), None

                if rerun or first_metric is None:
                    return asset_count, None
                return (
                    count_unscored_assets(
                        conn,
                        sid,
                        vid,
                        first_metric,
                        scorer_version=spec.version,
                        total_assets=asset_count,
                    ),
                    None,
                )

            # ── Upfront status scan (before loading any model) ───────────────
            # Populate every included scorer's status line in display order right
            # away ("✓ All assets are already scored.", "Skipped — …", or
            # "Queued — N assets to score") and filter out already-complete /
            # not-applicable variants so their models are never instantiated.
            progress.message = "Checking unscored assets\u2026"
            pending_variants: list[tuple[str, str, str]] = []
            pending_by_variant: dict[tuple[str, str], int] = {}
            for sid in ordered_sids:
                if progress.cancel_event.is_set():
                    break
                sid_vars = variants_by_sid[sid]
                runnable_for_sid: list[tuple[tuple[str, str, str], int]] = []
                sid_na_reasons: list[str] = []
                for item in sid_vars:
                    _s, vid, name = item
                    pending, na_reason = _pending_count_for_variant(worker_conn, sid, vid)
                    if na_reason is not None:
                        if scorer_id:
                            with state_lock:
                                _set_scorer_status_locked(sid, f"\u2717 {na_reason}", "error")
                            raise ScorerNotApplicableError(na_reason)
                        _log.info("Skipping %s: %s", name, na_reason)
                        with state_lock:
                            skipped = str(progress.diagnostics.get("score_skipped", ""))
                            progress.diagnostics["score_skipped"] = (
                                f"{skipped}, {name}" if skipped else name
                            )
                            completed_variants += 1
                            variants_done_by_scorer[sid] = variants_done_by_scorer.get(sid, 0) + 1
                            skipped_by_scorer[sid] = na_reason
                        sid_na_reasons.append(na_reason)
                        continue
                    if not rerun and pending == 0:
                        with state_lock:
                            already_complete_variants += 1
                            completed_variants += 1
                            variants_done_by_scorer[sid] = variants_done_by_scorer.get(sid, 0) + 1
                            progress.diagnostics["score_already_complete"] = (
                                already_complete_variants
                            )
                        continue
                    runnable_for_sid.append((item, pending))

                with state_lock:
                    progress.diagnostics["score_variants_completed"] = completed_variants
                    if runnable_for_sid:
                        for item, pending in runnable_for_sid:
                            pending_variants.append(item)
                            pending_by_variant[(item[0], item[1])] = pending
                        _set_scorer_status_locked(
                            sid,
                            _format_queued_status(len(sid_vars), [p for _, p in runnable_for_sid]),
                            "info",
                        )
                    elif sid_na_reasons:
                        _set_scorer_status_locked(sid, f"Skipped — {sid_na_reasons[-1]}", "warn")
                    else:
                        _set_scorer_status_locked(
                            sid, "\u2713 All assets are already scored.", "ok"
                        )

            # Plan passes only for variants that actually have work to do,
            # keeping display order.
            def _cost(item: tuple[str, str, str]) -> tuple[int, str | None]:
                cls = cls_by_id[item[0]]
                return cls.gpu_memory_estimate_mb(item[1]), cls.gpu_memory_share_key(item[1])

            library_items = [
                item for item in pending_variants if issubclass(cls_by_id[item[0]], LibraryScorer)
            ]
            image_items = [item for item in pending_variants if item not in library_items]
            planned_image_groups = plan_scorer_groups(image_items, _cost, default_group_budget_mb())
            cpu_groups = [g for g in planned_image_groups if all(_cost(item)[0] == 0 for item in g)]
            gpu_groups = [g for g in planned_image_groups if any(_cost(item)[0] > 0 for item in g)]
            library_groups = [[item] for item in library_items]
            total_passes = len(cpu_groups) + len(gpu_groups) + len(library_groups)
            main_passes_total = (
                len(gpu_groups) + len(library_groups)
                if (cpu_groups and gpu_groups)
                else total_passes
            )
            cpu_passes_total = len(cpu_groups)
            progress.diagnostics["score_passes_total"] = total_passes
            progress.diagnostics["score_passes_completed"] = 0

            def _run_group(
                conn: sqlite3.Connection,
                group: list[tuple[str, str, str]],
                *,
                is_bg_cpu: bool,
                pass_index: int,
            ) -> None:
                nonlocal completed_variants, completed_passes
                nonlocal active_main_sids, active_cpu_sids, active_cpu_label

                active_items = list(group)
                if not active_items or progress.cancel_event.is_set():
                    return
                pending_counts = [
                    pending_by_variant.get((sid, vid), 0) for sid, vid, _name in active_items
                ]

                names = ", ".join(name for _sid, _vid, name in active_items)
                group_sids = list(dict.fromkeys(sid for sid, _v, _n in active_items))
                initial_total = max(pending_counts) if pending_counts else 0
                if is_bg_cpu:
                    _cpu_lbl = (
                        f"CPU Scoring pass {pass_index}/{cpu_passes_total}: {names}"
                        if cpu_passes_total > 1
                        else f"CPU Scoring pass {pass_index}: {names}"
                    )
                    with state_lock:
                        active_cpu_sids = group_sids
                        active_cpu_label = _cpu_lbl
                        progress.diagnostics["cpu_pass_scorer_ids"] = list(group_sids)
                        progress.diagnostics["cpu_pass_label"] = _cpu_lbl
                        progress.diagnostics["cpu_pass_processed"] = 0
                        progress.diagnostics["cpu_pass_total"] = initial_total
                        _sync_active_scorers()
                else:
                    _pass_label = (
                        f"pass {pass_index}/{main_passes_total}: {names}"
                        if main_passes_total > 1
                        else names
                    )
                    with state_lock:
                        active_main_sids = group_sids
                        progress.current_scorer_id = active_items[0][0]
                        progress.current_variant_id = active_items[0][1] or ""
                        _sync_active_scorers()
                        progress.processed = 0
                        progress.total = initial_total
                        progress.message = (
                            f"Loading {_pass_label}\u2026 0\u202f/\u202f{initial_total:,}"
                            if initial_total > 0
                            else f"Scoring {_pass_label}\u2026"
                        )
                        progress.phase_started_at = time.time()
                        progress.diagnostics.update(
                            {
                                "score_variants_completed": completed_variants,
                                "score_passes_completed": completed_passes,
                                "score_job_seconds": time.perf_counter() - score_job_started,
                            }
                        )

                def _cb(scored: int, total: int) -> None:
                    if is_bg_cpu:
                        with state_lock:
                            progress.diagnostics["cpu_pass_processed"] = scored
                            progress.diagnostics["cpu_pass_total"] = total
                        return
                    with state_lock:
                        progress.processed = scored
                        progress.total = total
                        if not progress.cancel_event.is_set():
                            _lbl = (
                                f"pass {pass_index}/{main_passes_total}: {names}"
                                if main_passes_total > 1
                                else names
                            )
                            progress.message = (
                                f"Scoring {_lbl}\u2026 {scored:,}\u202f/\u202f{total:,}"
                            )

                def _diag_cb(diagnostics: dict[str, object]) -> None:
                    with state_lock:
                        if not is_bg_cpu:
                            progress.diagnostics.update(diagnostics)
                        progress.diagnostics["scorer_statuses"] = dict(scorer_statuses)
                        progress.diagnostics["score_variants_total"] = total_pairs
                        progress.diagnostics["score_variants_completed"] = completed_variants
                        progress.diagnostics["score_passes_completed"] = completed_passes
                        progress.diagnostics["score_job_seconds"] = (
                            time.perf_counter() - score_job_started
                        )

                scorers = []
                group_counts: dict[tuple[str, str], int] = {}
                try:
                    for sid, vid, _name in active_items:
                        if progress.cancel_event.is_set():
                            break
                        scorers.append(cls_by_id[sid].create(variant_id=vid))
                    if progress.cancel_event.is_set():
                        for sid, _vid, _name in active_items:
                            _record_variant_outcome(sid, cancelled_run=True)
                        return
                    group_counts = run_scorer_group(
                        conn,
                        scorers,
                        thumbs_dir,
                        batch_size=score_batch_size,
                        skip_existing=not rerun,
                        on_progress=_cb,
                        on_diagnostics=_diag_cb,
                        cancel_check=progress.cancel_event.is_set,
                    )
                    for sid, vid, _name in active_items:
                        _record_variant_outcome(
                            sid,
                            scored_count=group_counts.get((sid, vid), 0),
                            cancelled_run=progress.cancel_event.is_set(),
                        )
                except ScorerNotApplicableError as exc:
                    if scorer_id:
                        with state_lock:
                            for sid, _vid, _name in active_items:
                                _set_scorer_status_locked(sid, f"\u2717 {exc}", "error")
                        raise
                    _log.info("Skipping %s: %s", names, exc)
                    with state_lock:
                        skipped = str(progress.diagnostics.get("score_skipped", ""))
                        progress.diagnostics["score_skipped"] = (
                            f"{skipped}, {names}" if skipped else names
                        )
                    for sid, _vid, _name in active_items:
                        _record_variant_outcome(sid, skipped_reason=str(exc))
                finally:
                    # Release models (VRAM, thread pools) before the next pass.
                    _close_scorers(scorers)
                    with state_lock:
                        if is_bg_cpu:
                            active_cpu_sids = []
                            active_cpu_label = ""
                            progress.diagnostics["cpu_pass_scorer_ids"] = []
                            progress.diagnostics["cpu_pass_label"] = ""
                        else:
                            active_main_sids = []
                        _sync_active_scorers()

                with state_lock:
                    completed_variants += len(group)
                    completed_passes += 1
                    progress.diagnostics["score_variants_completed"] = completed_variants
                    progress.diagnostics["score_passes_completed"] = completed_passes
                    progress.diagnostics["score_job_seconds"] = (
                        time.perf_counter() - score_job_started
                    )

            overlap_cpu_and_gpu = bool(cpu_groups and gpu_groups)
            cpu_thread: threading.Thread | None = None
            if overlap_cpu_and_gpu:

                def _cpu_worker() -> None:
                    cpu_conn = _open_worker_conn(request.app)
                    enable_bulk_writes(cpu_conn)
                    try:
                        for c_idx, group in enumerate(cpu_groups, start=1):
                            if progress.cancel_event.is_set():
                                break
                            _run_group(cpu_conn, group, is_bg_cpu=True, pass_index=c_idx)
                    except BaseException as exc:  # noqa: BLE001
                        cpu_errors.append(exc)
                    finally:
                        cpu_conn.close()

                cpu_thread = threading.Thread(
                    target=_cpu_worker, daemon=True, name="takeout-rater-scorer-cpu"
                )
                cpu_thread.start()
                main_groups = gpu_groups
            else:
                main_groups = [*cpu_groups, *gpu_groups]

            try:
                for p_idx, group in enumerate(main_groups, start=1):
                    if progress.cancel_event.is_set():
                        break
                    _run_group(worker_conn, group, is_bg_cpu=False, pass_index=p_idx)
            finally:
                if cpu_thread is not None:
                    if cpu_thread.is_alive() and not progress.cancel_event.is_set():
                        with state_lock:
                            if active_cpu_label:
                                progress.message = f"{active_cpu_label}…"
                    cpu_thread.join()

            if cpu_errors:
                raise cpu_errors[0]

            lib_start_idx = len(main_groups)
            for l_idx, group in enumerate(library_groups, start=1):
                if progress.cancel_event.is_set():
                    break
                _run_group(
                    worker_conn,
                    group,
                    is_bg_cpu=False,
                    pass_index=lib_start_idx + l_idx,
                )

            progress.current_scorer_ids = []
            progress.current_scorer_id = ""
            progress.current_variant_id = ""
            if progress.cancel_event.is_set():
                with state_lock:
                    for sid in ordered_sids:
                        st = scorer_statuses.get(sid)
                        if st is None or st.get("kind") == "info":
                            _set_scorer_status_locked(sid, "Cancelled.", "warn")
                progress.message = "Scoring cancelled."
            elif total_scored_all == 0 and not rerun:
                done_msg = "All assets are already scored."
                if progress.diagnostics.get("score_skipped"):
                    done_msg += f" (skipped: {progress.diagnostics['score_skipped']})"
                progress.message = done_msg
            else:
                progress.message = "Scoring complete."
            progress.current_item = ""
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            with state_lock:
                failing_sids = list(progress.current_scorer_ids)
                for sid in failing_sids:
                    _set_scorer_status_locked(sid, f"\u2717 {exc}", "error")
                for sid, st in list(scorer_statuses.items()):
                    if st.get("kind") == "info":
                        _set_scorer_status_locked(
                            sid, "Not run (stopped on earlier error).", "warn"
                        )
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.current_scorer_id = ""
            progress.current_variant_id = ""
            progress.current_scorer_ids = []
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-scorer")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/score/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/score/cancel")
def cancel_score_job(request: Request) -> JSONResponse:
    """Request cancellation of the currently running score job.

    Sets the cancel event on the running job so the worker exits promptly
    between chunks/images instead of waiting for the full batch.  Returns
    ``404`` if no score job is running.
    """
    jobs = _get_jobs(request.app)
    p = jobs.get("score")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No score job is currently running.")
    p.cancel_event.set()
    p.message = "Cancelling…"
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/cluster/start
# ---------------------------------------------------------------------------


class _ClusterStartBody(BaseModel):
    method: str = "phash"  # "phash" | "clip" | "siglip2"
    # pHash-specific params
    threshold: int = 10
    window: int = 200
    min_size: int = 2
    max_size: int | None = None
    single_linkage: bool = False
    # Semantic embedding params (shared by CLIP and SigLIP 2)
    clip_metric: str = "cosine"  # "cosine" | "euclidean" | "combined"
    clip_threshold: float = 0.90  # depends on clip_metric


@router.post("/api/jobs/cluster/start")
def start_cluster_job(body: _ClusterStartBody, request: Request) -> JSONResponse:
    """Start a background clustering run.

    Supports three methods selected via the ``method`` field:

    * ``"phash"`` (default) — perceptual-hash Hamming-distance clustering.
      Uses ``threshold``, ``window``, ``min_size``, and ``single_linkage``.
    * ``"clip"`` — CLIP-embedding cosine/euclidean/angular clustering.
      Requires pre-computed CLIP embeddings (computed during indexing).
      Uses ``clip_metric``, ``clip_threshold``, ``min_size``, and
      ``single_linkage``.
    * ``"siglip2"`` — SigLIP 2 embedding cosine/euclidean/angular clustering.
      Requires pre-computed SigLIP 2 embeddings (computed from the Search page).
      Uses ``clip_metric``, ``clip_threshold``, ``min_size``, and
      ``single_linkage``.

    Returns ``409`` if a cluster job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    if body.method not in ("phash", "clip", "siglip2"):
        raise HTTPException(status_code=400, detail="method must be 'phash', 'clip', or 'siglip2'.")
    if body.method in ("clip", "siglip2") and body.clip_metric not in (
        "cosine",
        "euclidean",
        "combined",
    ):
        raise HTTPException(
            status_code=400,
            detail="clip_metric must be 'cosine', 'euclidean', or 'combined'.",
        )

    existing = jobs.get("cluster")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A cluster job is already running.")

    progress = JobProgress(job_type="cluster", running=True, message="Starting…")
    jobs["cluster"] = progress

    method = body.method
    threshold = body.threshold
    window = body.window
    min_size = body.min_size
    max_size = body.max_size
    single_linkage = body.single_linkage
    clip_metric = body.clip_metric
    clip_threshold = body.clip_threshold

    def _worker() -> None:
        worker_conn = _open_worker_conn(request.app)
        try:
            if method in ("clip", "siglip2"):
                # ── Semantic embedding clustering (CLIP or SigLIP 2) ─────────
                from takeout_rater.clustering.clip_builder import (
                    build_clip_clusters,
                    build_siglip2_clusters,
                )

                is_siglip2 = method == "siglip2"
                label = "SigLIP 2" if is_siglip2 else "CLIP"
                if is_siglip2:
                    from takeout_rater.db.queries import count_image_embeddings
                    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

                    n_emb = count_image_embeddings(worker_conn, SIGLIP2_MODEL_KEY)
                    if n_emb == 0:
                        progress.message = (
                            "No SigLIP 2 embeddings found. Compute SigLIP 2 embeddings "
                            "on the Search page first."
                        )
                        progress.running = False
                        progress.done = True
                        return
                else:
                    from takeout_rater.db.queries import count_clip_embeddings

                    n_emb = count_clip_embeddings(worker_conn)
                    if n_emb == 0:
                        progress.message = "No CLIP embeddings found. Run indexing or rescan first."
                        progress.running = False
                        progress.done = True
                        return

                progress.message = f"Building {label} clusters from {n_emb} embedding(s)…"
                progress.total = n_emb

                def _emb_cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = (
                            f"{label} clustering… {processed}\u202f/\u202f{total} embeddings"
                        )

                def _emb_post_cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = (
                            f"Post-processing components… {processed}\u202f/\u202f{total}"
                        )

                def _emb_save_cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = f"Saving clusters… {processed}\u202f/\u202f{total}"

                builder_fn = build_siglip2_clusters if is_siglip2 else build_clip_clusters
                n_clusters, n_skipped = builder_fn(
                    worker_conn,
                    metric=clip_metric,
                    threshold=clip_threshold,
                    min_cluster_size=min_size,
                    max_cluster_size=max_size,
                    single_linkage=single_linkage,
                    on_progress=_emb_cb,
                    on_post_progress=_emb_post_cb,
                    on_save_progress=_emb_save_cb,
                )
                skipped_part = f"\u202f\u2014\u202f{n_skipped} skipped" if n_skipped else ""
                progress.message = (
                    f"{label} clustering complete — {n_clusters} cluster(s) found{skipped_part}."
                )
                progress.running = False
                progress.done = True

            else:
                # ── pHash clustering ─────────────────────────────────────────
                from takeout_rater.clustering.builder import (
                    build_clusters,
                )

                # Build clusters (phash is computed during indexing now)
                progress.message = "Building clusters…"

                def _cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = f"Clustering… {processed}/{total} hashes"

                def _post_cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = (
                            f"Post-processing components… {processed}\u202f/\u202f{total}"
                        )

                def _save_cb(processed: int, total: int) -> None:
                    progress.processed = processed
                    progress.total = total
                    if total > 0:
                        progress.message = f"Saving clusters… {processed}\u202f/\u202f{total}"

                n_clusters, n_skipped = build_clusters(
                    worker_conn,
                    threshold=threshold,
                    window=window,
                    min_cluster_size=min_size,
                    max_cluster_size=max_size,
                    single_linkage=single_linkage,
                    on_progress=_cb,
                    on_post_progress=_post_cb,
                    on_save_progress=_save_cb,
                )
                skipped_part = f"\u202f\u2014\u202f{n_skipped} skipped" if n_skipped else ""
                progress.message = (
                    f"Clustering complete — {n_clusters} cluster(s) found{skipped_part}."
                )
                progress.running = False
                progress.done = True

        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-cluster")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/export/start
# ---------------------------------------------------------------------------


class _ExportStartBody(BaseModel):
    scorer_id: str | None = None
    metric_key: str | None = None
    #: ``flat`` | ``category`` (zero-shot CLIP / SigLIP 2) | ``trip`` | ``place``
    folder_mode: str = "flat"
    #: Custom category list for ``category`` mode (see ``parse_categories``).
    categories: str | None = None
    min_confidence: float | None = None
    #: Embedding backbone for ``category`` mode: ``auto`` | ``siglip2`` | ``clip``.
    category_backbone: str = "auto"


@router.get("/api/export/categories")
def get_export_categories() -> JSONResponse:
    """Default zero-shot category list for the "Sort into folders by category" export."""
    from takeout_rater.export.folders import (
        DEFAULT_CATEGORIES,
        DEFAULT_MIN_CONFIDENCE,
        format_categories,
    )

    return JSONResponse(
        {
            "categories": format_categories(DEFAULT_CATEGORIES),
            "min_confidence": DEFAULT_MIN_CONFIDENCE,
        }
    )


@router.post("/api/jobs/export/start")
def start_export_job(body: _ExportStartBody, request: Request) -> JSONResponse:
    """Start a background export run.

    Copies the best representative from each cluster to the exports folder,
    optionally sorted into sub-folders by CLIP category, trip or place.
    Returns ``409`` if an export job is already running.
    """
    from takeout_rater.export.folders import (
        DEFAULT_MIN_CONFIDENCE,
        FOLDER_MODES,
        parse_categories,
    )

    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("export")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="An export job is already running.")

    scorer_id = body.scorer_id
    metric_key = body.metric_key

    if scorer_id and not metric_key:
        raise HTTPException(
            status_code=400,
            detail="metric_key is required when scorer_id is specified.",
        )
    folder_mode = body.folder_mode
    if folder_mode not in FOLDER_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"folder_mode must be one of {', '.join(FOLDER_MODES)}.",
        )
    categories = None
    if folder_mode == "category" and body.categories and body.categories.strip():
        try:
            categories = parse_categories(body.categories)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Categories: {exc}") from exc
    min_confidence = DEFAULT_MIN_CONFIDENCE if body.min_confidence is None else body.min_confidence
    if not 0.0 <= min_confidence <= 1.0:
        raise HTTPException(status_code=400, detail="min_confidence must be between 0 and 1.")
    category_backbone = body.category_backbone
    if category_backbone not in ("auto", "clip", "siglip2"):
        raise HTTPException(
            status_code=400,
            detail="category_backbone must be one of auto, clip, siglip2.",
        )

    progress = JobProgress(job_type="export", running=True, message="Starting…")
    jobs["export"] = progress

    def _worker() -> None:
        from takeout_rater.db.connection import library_state_dir
        from takeout_rater.db.queries import count_clusters
        from takeout_rater.export.run import export_picks, select_best_assets

        worker_conn = _open_worker_conn(request.app)
        try:
            if count_clusters(worker_conn) == 0:
                progress.message = "No clusters found. Run 'Cluster' first."
                progress.running = False
                progress.done = True
                return

            photos_root = _configured_photos_root(request.app)
            if photos_root is None:
                progress.message = "Original photos folder is not available."
                progress.running = False
                progress.done = True
                return
            db_root: Path | None = getattr(request.app.state, "db_root", None)
            if db_root is None:
                progress.message = "Library DB root is not configured."
                progress.running = False
                progress.done = True
                return
            export_dir = library_state_dir(db_root) / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)

            progress.total = count_clusters(worker_conn)
            progress.message = "Picking the best photo of each cluster…"

            def _on_cluster(n: int) -> None:
                progress.processed = n

            picks = select_best_assets(worker_conn, scorer_id, metric_key, on_cluster=_on_cluster)

            if folder_mode == "category":
                bb_label = (
                    "SigLIP 2"
                    if category_backbone == "siglip2"
                    else ("CLIP" if category_backbone == "clip" else "SigLIP 2 / CLIP")
                )
                progress.message = f"Sorting photos into categories with {bb_label}…"
            elif folder_mode != "flat":
                progress.message = f"Sorting photos into folders by {folder_mode}…"
            progress.total = len(picks)
            progress.processed = 0

            def _on_copied(n: int, folder: str) -> None:
                progress.processed = n
                progress.current_item = folder
                progress.message = f"Exported {n} file(s)…"

            result = export_picks(
                worker_conn,
                picks,
                photos_root,
                export_dir,
                folder_mode=folder_mode,
                categories=categories,
                min_confidence=min_confidence,
                category_backbone=category_backbone,
                on_copied=_on_copied,
            )

            message = f"Export complete — {result.copied} file(s) copied to {export_dir}"
            if folder_mode != "flat":
                message += f" in {len(result.folders)} folder(s)"
            if result.skipped:
                message += f" ({result.skipped} skipped)"
            if result.removed:
                message += f"; replaced {result.removed} file(s) from the previous export"
            progress.message = message
            progress.current_item = ""
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-export")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/rescan/start
# ---------------------------------------------------------------------------


class _RescanStartBody(BaseModel):
    mode: str = "missing_only"  # "missing_only" | "full"


@router.post("/api/jobs/rescan/start")
def start_rescan_job(body: _RescanStartBody, request: Request) -> JSONResponse:
    """Start a background library rescan.

    First removes assets whose files are gone from disk (see
    :mod:`takeout_rater.indexing.prune`).  Then re-processes existing assets
    through the indexing pipeline: re-parses sidecar metadata, regenerates
    missing or stale thumbnails, and stamps
    ``indexer_version = CURRENT_INDEXER_VERSION`` on each asset.

    Body fields
    -----------
    mode : str
        ``"missing_only"`` (default) processes only assets whose
        ``indexer_version`` is ``NULL`` or less than
        ``CURRENT_INDEXER_VERSION``.  ``"full"`` processes all assets and
        unconditionally regenerates all thumbnails.

    Returns ``409`` if a rescan job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("rescan")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A rescan job is already running.")

    if body.mode not in ("missing_only", "full"):
        raise HTTPException(status_code=400, detail="mode must be 'missing_only' or 'full'.")

    mode = body.mode
    progress = JobProgress(job_type="rescan", running=True, message="Starting…")
    jobs["rescan"] = progress

    def _worker() -> None:
        from takeout_rater.config import get_performance_settings
        from takeout_rater.db.connection import enable_bulk_writes
        from takeout_rater.db.queries import (
            CURRENT_INDEXER_VERSION,
            bulk_upsert_image_embeddings,
            list_asset_ids_needing_rescan,
        )
        from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

        worker_conn = _open_worker_conn(request.app)
        enable_bulk_writes(worker_conn)
        try:
            # Use the same relpath root as browsing/indexing. Continue even if
            # original files are not accessible; metadata-only rescan still
            # updates DB rows and album links.
            photos_root = _configured_photos_root(request.app)

            thumbs_dir = _configured_thumbs_dir(request.app)
            thumbs_dir.mkdir(parents=True, exist_ok=True)

            # Remove photos whose files are gone before deciding what to
            # rescan, so missing files aren't processed (and silently skipped).
            pruned = None
            if photos_root is not None and not progress.cancel_event.is_set():
                from takeout_rater.indexing.prune import (
                    list_library_relpaths,
                    prune_missing_assets,
                )

                progress.message = "Checking for photos that are no longer on disk\u2026"
                pruned = prune_missing_assets(
                    worker_conn,
                    photos_root,
                    thumbs_dir,
                    list_library_relpaths(photos_root),
                    cancel_check=progress.cancel_event.is_set,
                )

            rows = list_asset_ids_needing_rescan(worker_conn, full=(mode == "full"))
            total = len(rows)
            progress.total = total
            progress.message = f"Rescanning {total} asset(s)…"

            processed = 0
            skipped = 0
            thumbs_ok = 0
            thumbs_skip = 0
            phash_ok = 0
            clip_ok = 0
            siglip2_ok = 0

            from takeout_rater.indexing.scanner import find_sidecar
            from takeout_rater.indexing.thumbnailer import (
                thumb_path_for_id,
            )

            # Pre-fetch the set of asset IDs that already have a phash/CLIP/SigLIP 2
            # so the per-asset check is a cheap in-memory set lookup instead of a DB
            # round-trip.  In full mode all assets are recomputed, so the sets are
            # intentionally empty.
            if mode == "full":
                _assets_with_phash: set[int] = set()
                _assets_with_clip: set[int] = set()
                _assets_with_siglip2: set[int] = set()
                _assets_with_metadata: set[int] = set()
            else:
                _assets_with_phash = {
                    r[0] for r in worker_conn.execute("SELECT asset_id FROM phash").fetchall()
                }
                _assets_with_clip = {
                    r[0]
                    for r in worker_conn.execute("SELECT asset_id FROM clip_embeddings").fetchall()
                }
                _assets_with_siglip2 = {
                    r[0]
                    for r in worker_conn.execute(
                        "SELECT asset_id FROM image_embeddings WHERE model_key = ?",
                        (SIGLIP2_MODEL_KEY,),
                    ).fetchall()
                }
                _assets_with_metadata = {
                    r[0]
                    for r in worker_conn.execute("SELECT asset_id FROM asset_metadata").fetchall()
                }

            _perf = get_performance_settings()
            _rescan_accel = "tensorrt" if _perf["accelerator"] == "tensorrt" else "torch"
            _rescan_fp16 = bool(_perf["clip_fp16"])
            _clip_bundle = None
            _siglip2_available: bool | None = None
            _siglip2_pending_ids: list[int] = []
            _siglip2_pending_u8: list[Any] = []
            _SIGLIP2_BATCH_SIZE = 64

            def _mark_siglip2_retry_needed(ids: list[int]) -> None:
                if not ids:
                    return
                placeholders = ",".join("?" * len(ids))
                worker_conn.execute(
                    "UPDATE assets SET indexer_version = ?"
                    f" WHERE id IN ({placeholders}) AND indexer_version = ?",
                    [CURRENT_INDEXER_VERSION - 1, *ids, CURRENT_INDEXER_VERSION],
                )

            def _flush_siglip2() -> None:
                nonlocal siglip2_ok
                if not _siglip2_pending_ids:
                    return
                batch_ids = list(_siglip2_pending_ids)
                try:
                    import numpy as np

                    from takeout_rater.scoring.scorers.siglip2_backbone import (
                        encode_siglip2_uint8_batch,
                    )

                    batch_u8 = np.stack(_siglip2_pending_u8, axis=0)
                    embs = encode_siglip2_uint8_batch(
                        batch_u8,
                        max_batch_size=_SIGLIP2_BATCH_SIZE,
                        accelerator=_rescan_accel,
                        fp16=_rescan_fp16,
                    )
                    db_rows = [
                        (aid, embs[j].astype("<f4").tobytes()) for j, aid in enumerate(batch_ids)
                    ]
                    bulk_upsert_image_embeddings(worker_conn, SIGLIP2_MODEL_KEY, db_rows)
                    siglip2_ok += len(db_rows)
                except ImportError:
                    _mark_siglip2_retry_needed(batch_ids)
                except Exception:  # noqa: BLE001
                    _log.warning("SigLIP 2 batch embedding failed during rescan", exc_info=True)
                    _mark_siglip2_retry_needed(batch_ids)
                finally:
                    _siglip2_pending_ids.clear()
                    _siglip2_pending_u8.clear()

            for asset_id, _relpath, sidecar_relpath in rows:
                if progress.cancel_event.is_set():
                    break
                progress.current_item = sidecar_relpath or _relpath
                updates: dict = {}

                # Look again for a sidecar that an earlier version didn't find.
                if photos_root is not None and not sidecar_relpath:
                    found = find_sidecar(photos_root / _relpath)
                    if found is not None:
                        sidecar_relpath = str(found.relative_to(photos_root))
                        updates["sidecar_relpath"] = sidecar_relpath

                # Re-parse sidecar when the library files are accessible.
                sidecar_raw_json: str | None = None
                if photos_root is not None and sidecar_relpath:
                    sidecar_path = photos_root / sidecar_relpath
                    if sidecar_path.exists():
                        from takeout_rater.indexing.metadata import read_sidecar_json_text

                        sidecar_raw_json = read_sidecar_json_text(sidecar_path)
                        try:
                            from takeout_rater.indexing.sidecar import (
                                parse_sidecar,
                            )

                            sidecar = parse_sidecar(sidecar_path)
                            updates.update(
                                {
                                    "title": sidecar.title,
                                    "description": sidecar.description,
                                    "google_photos_url": sidecar.google_photos_url,
                                    "taken_at": sidecar.taken_at,
                                    "created_at_sidecar": sidecar.created_at_sidecar,
                                    "image_views": sidecar.image_views,
                                    "geo_lat": sidecar.geo_lat,
                                    "geo_lon": sidecar.geo_lon,
                                    "geo_alt": sidecar.geo_alt,
                                    "geo_exif_lat": sidecar.geo_exif_lat,
                                    "geo_exif_lon": sidecar.geo_exif_lon,
                                    "geo_exif_alt": sidecar.geo_exif_alt,
                                    "favorited": (
                                        None
                                        if sidecar.favorited is None
                                        else int(sidecar.favorited)
                                    ),
                                    "archived": (
                                        None if sidecar.archived is None else int(sidecar.archived)
                                    ),
                                    "trashed": (
                                        None if sidecar.trashed is None else int(sidecar.trashed)
                                    ),
                                    "origin_type": sidecar.origin_type,
                                    "origin_device_type": sidecar.origin_device_type,
                                    "origin_device_folder": sidecar.origin_device_folder,
                                    "app_source_package": sidecar.app_source_package,
                                }
                            )
                        except (ValueError, OSError):
                            skipped += 1

                # Always stamp the indexer version.
                updates["indexer_version"] = CURRENT_INDEXER_VERSION

                # Guard: only allow known asset columns to avoid accidental
                # or future-introduced SQL injection through dict key names.
                _ALLOWED_ASSET_COLS = frozenset(
                    {
                        "title",
                        "description",
                        "google_photos_url",
                        "taken_at",
                        "created_at_sidecar",
                        "image_views",
                        "geo_lat",
                        "geo_lon",
                        "geo_alt",
                        "geo_exif_lat",
                        "geo_exif_lon",
                        "geo_exif_alt",
                        "favorited",
                        "archived",
                        "trashed",
                        "origin_type",
                        "origin_device_type",
                        "origin_device_folder",
                        "app_source_package",
                        "sidecar_relpath",
                        "indexer_version",
                    }
                )
                safe_updates = {k: v for k, v in updates.items() if k in _ALLOWED_ASSET_COLS}

                set_clause = ", ".join(
                    (
                        "favorited = COALESCE("
                        "(SELECT favorited FROM asset_favorite_overrides"
                        " WHERE asset_id = assets.id), ?)"
                    )
                    if k == "favorited"
                    else f"{k} = ?"
                    for k in safe_updates
                )
                worker_conn.execute(
                    f"UPDATE assets SET {set_clause} WHERE id = ?",  # noqa: S608
                    [*safe_updates.values(), asset_id],
                )

                # Link the asset to every album it belongs to, mirroring the
                # indexing pipeline.  An asset may appear in multiple album
                # directories (e.g. "Photos from 2023" and "Summer Vacation");
                # in that case the canonical path is in assets.relpath and each
                # additional location is stored as an alias in asset_paths.
                # Both must be examined so every album link is created.
                from takeout_rater.db.queries import (
                    link_asset_to_album,
                    upsert_album,
                )

                all_relpaths = [_relpath]
                alias_rows = worker_conn.execute(
                    "SELECT relpath FROM asset_paths WHERE asset_id = ?", (asset_id,)
                ).fetchall()
                all_relpaths.extend(row[0] for row in alias_rows)

                for rp in all_relpaths:
                    parts = Path(rp).parts
                    if len(parts) > 1:
                        album_name = parts[0]
                        album_id = upsert_album(worker_conn, album_name, album_name)
                        link_asset_to_album(worker_conn, album_id, asset_id)

                # Regenerate thumbnail when the original file is accessible.
                # missing_only: generate only if the thumb file is absent.
                # full: always regenerate (fixes stale/corrupt thumbnails).
                thumb = thumb_path_for_id(thumbs_dir, asset_id)
                if photos_root is not None:
                    from takeout_rater.indexing.thumbnailer import (
                        generate_thumbnail,
                    )

                    image_path = photos_root / _relpath
                    if image_path.exists() and (mode == "full" or not thumb.exists()):
                        try:
                            generate_thumbnail(image_path, thumb)
                            thumbs_ok += 1
                        except Exception as exc:  # noqa: BLE001
                            _log.warning(
                                "Skipping thumbnail regeneration for %s: %s",
                                _relpath,
                                exc,
                            )
                            thumbs_skip += 1
                    else:
                        thumbs_skip += 1

                    # Store raw sidecar JSON, EXIF, and PNGInfo in asset_metadata (+ FTS5).
                    if asset_id not in _assets_with_metadata:
                        from takeout_rater.db.queries import upsert_asset_metadata
                        from takeout_rater.indexing.metadata import (
                            build_metadata_search_text,
                            read_image_metadata_from_path,
                            serialize_pnginfo,
                        )

                        exif_json, pnginfo_entries = read_image_metadata_from_path(image_path)
                        upsert_asset_metadata(
                            worker_conn,
                            asset_id,
                            sidecar_json=sidecar_raw_json,
                            exif_json=exif_json,
                            pnginfo_json=serialize_pnginfo(pnginfo_entries),
                            search_text=build_metadata_search_text(
                                sidecar_raw_json, exif_json, pnginfo_entries
                            ),
                            commit=False,
                        )

                # Compute phash for assets missing a stored perceptual hash, or
                # always in full mode.  Mirrors the indexing pipeline and
                # corrects assets whose phash was never saved due to an aborted
                # indexing run.
                if thumb.exists():
                    needs_phash = asset_id not in _assets_with_phash
                    if needs_phash:
                        try:
                            import io

                            from PIL import Image

                            from takeout_rater.clustering.phash import (
                                DHASH_ALGO,
                                compute_dhash_from_image,
                            )
                            from takeout_rater.db.queries import (
                                upsert_phash,
                            )

                            thumb_img = Image.open(io.BytesIO(thumb.read_bytes()))
                            dhash_hex = compute_dhash_from_image(thumb_img)
                            upsert_phash(worker_conn, asset_id, dhash_hex, DHASH_ALGO)
                            phash_ok += 1
                        except (ImportError, OSError):
                            pass
                        except Exception:  # noqa: BLE001
                            pass

                    needs_clip = asset_id not in _assets_with_clip
                    if needs_clip:
                        try:
                            import io
                            import struct

                            import torch
                            from PIL import Image

                            from takeout_rater.scoring.scorers.clip_backbone import (
                                get_clip_model,
                                preprocess_clip_image_fast,
                            )

                            if _clip_bundle is None:
                                _clip_bundle = get_clip_model()
                            model, _preprocess, _tokenizer, device = _clip_bundle
                            thumb_img = Image.open(io.BytesIO(thumb.read_bytes())).convert("RGB")
                            # Same preprocessing as the indexer, so the LAION and
                            # CLIP-IQA scorers can reuse this row.
                            img_tensor = (
                                preprocess_clip_image_fast(thumb_img).unsqueeze(0).to(device)
                            )
                            with torch.no_grad():
                                embedding = model.encode_image(img_tensor)
                                embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                                embedding = embedding.cpu().float().numpy()[0]
                            blob = struct.pack(f"{embedding.shape[0]}f", *embedding)
                            worker_conn.execute(
                                "INSERT OR REPLACE INTO clip_embeddings"
                                " (asset_id, embedding, computed_at) VALUES (?, ?, ?)",
                                (asset_id, blob, int(time.time())),
                            )
                            clip_ok += 1
                        except ImportError:
                            pass
                        except Exception:  # noqa: BLE001
                            pass

                    needs_siglip2 = asset_id not in _assets_with_siglip2
                    if needs_siglip2:
                        if _siglip2_available is None:
                            try:
                                from takeout_rater.scoring.scorers.siglip2_backbone import (
                                    is_available as _s2_is_avail,
                                )

                                _siglip2_available = _s2_is_avail()
                            except ImportError:
                                _siglip2_available = False
                        if _siglip2_available:
                            try:
                                import io

                                from PIL import Image

                                from takeout_rater.scoring.scorers.siglip2_backbone import (
                                    preprocess_siglip2_uint8,
                                )

                                s2_img = Image.open(io.BytesIO(thumb.read_bytes())).convert("RGB")
                                _siglip2_pending_ids.append(asset_id)
                                _siglip2_pending_u8.append(preprocess_siglip2_uint8(s2_img))
                                if len(_siglip2_pending_ids) >= _SIGLIP2_BATCH_SIZE:
                                    _flush_siglip2()
                            except (ImportError, OSError):
                                pass
                            except Exception:  # noqa: BLE001
                                pass

                processed += 1
                progress.processed = processed
                progress.message = f"Rescanning {processed}\u202f/\u202f{total}\u2026"
                if processed % 100 == 0:
                    worker_conn.commit()

            if progress.cancel_event.is_set():
                _mark_siglip2_retry_needed(list(_siglip2_pending_ids))
                _siglip2_pending_ids.clear()
                _siglip2_pending_u8.clear()
            else:
                _flush_siglip2()
            worker_conn.commit()
            progress.processed = processed
            progress.current_item = ""
            extras: list[str] = []
            if pruned is not None and pruned.assets_removed:
                extras.append(f"{pruned.assets_removed} missing photo(s) removed")
            elif (
                pruned is not None
                and pruned.skipped_reason
                and pruned.skipped_reason != "cancelled"
            ):
                extras.append(f"missing photos not removed: {pruned.skipped_reason}")
            if skipped:
                extras.append(f"{skipped} sidecar error(s)")
            if thumbs_ok:
                extras.append(f"{thumbs_ok} thumbnail(s) regenerated")
            if phash_ok:
                extras.append(f"{phash_ok} pHash(es) computed")
            if clip_ok:
                extras.append(f"{clip_ok} CLIP embedding(s) computed")
            if siglip2_ok:
                extras.append(f"{siglip2_ok} SigLIP 2 embedding(s) computed")
            if not progress.cancel_event.is_set():
                # Rescan re-reads sidecars, so coordinates may have changed.
                named = _geocode_after_index(worker_conn, progress, jobs)
                if named:
                    extras.append(f"{named} place name(s) updated")
            if progress.cancel_event.is_set():
                headline = f"Rescan cancelled — {processed}\u202f/\u202f{total} asset(s) processed."
            else:
                headline = f"Rescan complete — {processed} asset(s) processed."
            progress.message = headline + (f" ({', '.join(extras)})" if extras else "")
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()
            # CLIP and SigLIP 2 embeddings may have been written (even on error
            # or cancel); drop cached search matrices so the next search reloads.
            _invalidate_clip_caches(request.app.state)
            from takeout_rater.api.search import invalidate_search_indexes

            invalidate_search_indexes(request.app.state)

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-rescan")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/rescan/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/rescan/cancel")
def cancel_rescan_job(request: Request) -> JSONResponse:
    """Request cancellation of the running rescan (``404`` if none is running).

    The worker stops before the next asset.  Assets already rescanned keep
    their updates (each is complete on its own), so a later ``missing_only``
    rescan resumes where this one stopped.
    """
    p = _get_jobs(request.app).get("rescan")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No rescan job is running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/embed/start
# ---------------------------------------------------------------------------


class _EmbedStartBody(BaseModel):
    model: str = "clip-vit-l-14"  # a key from takeout_rater.embeddings.search_backbones


@router.post("/api/jobs/embed/start")
def start_embed_job(request: Request, body: _EmbedStartBody | None = None) -> JSONResponse:
    """Start a background image-embedding job for one search backbone.

    Computes embeddings from thumbnails for every asset that has none stored
    for ``body.model``.  The default, ``clip-vit-l-14``, fills
    ``clip_embeddings`` (normally done during indexing); other backbones such
    as ``siglip2-so400m-16-256`` fill the model-keyed ``image_embeddings``
    table used by semantic search.

    Returns ``400`` for an unknown model and ``409`` if an embed job is
    already running.
    """
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY
    from takeout_rater.embeddings import search_backbones

    model_key = body.model if body is not None else CLIP_L14_MODEL_KEY
    if model_key not in search_backbones.BACKBONES:
        raise HTTPException(status_code=400, detail=f"Unknown embedding model: {model_key}")

    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("embed")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="An embed job is already running.")

    backbone = search_backbones.get_backbone(model_key)
    progress = JobProgress(job_type="embed", running=True, message="Starting…")
    progress.diagnostics = {"model": model_key}
    jobs["embed"] = progress

    def _worker() -> None:
        import os
        from concurrent.futures import Future, ThreadPoolExecutor

        from PIL import Image

        from takeout_rater.api.search import invalidate_search_indexes
        from takeout_rater.db.connection import enable_bulk_writes
        from takeout_rater.db.queries import (
            bulk_upsert_clip_embeddings,
            bulk_upsert_image_embeddings,
            list_asset_ids_without_image_embedding,
        )
        from takeout_rater.indexing.thumbnailer import (
            thumb_path_for_id,
        )

        worker_conn = _open_worker_conn(request.app)
        enable_bulk_writes(worker_conn)
        thumbs_dir = _configured_thumbs_dir(request.app)
        is_siglip2 = model_key == search_backbones.SIGLIP2_MODEL_KEY
        batch_size = 64
        try:
            asset_ids = list_asset_ids_without_image_embedding(worker_conn, model_key)
            total = len(asset_ids)
            progress.total = total
            if total == 0:
                progress.message = f"All assets already have {backbone.label} embeddings."
                progress.running = False
                progress.done = True
                return
            progress.message = f"Loading {backbone.label}…"
            # Use image-only warmup when available (e.g. standalone TensorRT
            # engine for SigLIP 2) so we never load a huge PyTorch vision+text
            # checkpoint into GPU VRAM alongside TensorRT.
            warmup = backbone.image_loader or backbone.loader
            warmup()
            progress.phase_started_at = time.time()
            progress.message = f"Computing {backbone.label} embeddings for {total} asset(s)…"

            preprocess_u8 = None
            if is_siglip2:
                from takeout_rater.scoring.scorers.siglip2_backbone import (
                    preprocess_siglip2_uint8,
                )

                preprocess_u8 = preprocess_siglip2_uint8

            def _load_one(aid: int) -> tuple[int, Any] | None:
                if progress.cancel_event.is_set():
                    return None
                thumb = thumb_path_for_id(thumbs_dir, aid)
                if not thumb.exists():
                    return None
                try:
                    with Image.open(thumb) as img:
                        rgb = img.convert("RGB")
                        item: Any = preprocess_u8(rgb) if preprocess_u8 is not None else rgb
                    return aid, item
                except (OSError, ValueError):
                    return None

            batches = [
                asset_ids[start : start + batch_size] for start in range(0, total, batch_size)
            ]
            embedded = 0

            def _commit_batch(ids_in_batch: list[int], images: list[Any], raw_count: int) -> None:
                nonlocal embedded
                if images:
                    embeddings = search_backbones.encode_images(model_key, images)
                    db_rows = [
                        (aid, embeddings[j].astype("<f4").tobytes())
                        for j, aid in enumerate(ids_in_batch)
                    ]
                    if model_key == CLIP_L14_MODEL_KEY:
                        bulk_upsert_clip_embeddings(worker_conn, db_rows)
                    else:
                        bulk_upsert_image_embeddings(worker_conn, model_key, db_rows)
                embedded += raw_count
                progress.processed = embedded
                progress.message = f"Computing embeddings… {embedded}\u202f/\u202f{total}"

            use_threads = total > 4 and threading.Thread.__module__ == "threading"
            if not use_threads:
                for b_ids in batches:
                    if progress.cancel_event.is_set():
                        break
                    ids_in_batch: list[int] = []
                    images: list[Any] = []
                    for aid in b_ids:
                        entry = _load_one(aid)
                        if entry is not None:
                            ids_in_batch.append(entry[0])
                            images.append(entry[1])
                    if progress.cancel_event.is_set():
                        break
                    _commit_batch(ids_in_batch, images, len(b_ids))
            else:
                decode_workers = max(1, min(8, (os.cpu_count() or 2) - 1))
                with (
                    ThreadPoolExecutor(
                        max_workers=decode_workers, thread_name_prefix="embed-decode"
                    ) as decode_pool,
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="embed-prefetch") as pref,
                ):

                    def _prepare_batch(
                        b_ids: list[int],
                    ) -> tuple[list[int], list[Any], int]:
                        loaded = list(decode_pool.map(_load_one, b_ids))
                        ids_out: list[int] = []
                        items_out: list[Any] = []
                        for entry in loaded:
                            if entry is not None:
                                ids_out.append(entry[0])
                                items_out.append(entry[1])
                        return ids_out, items_out, len(b_ids)

                    next_fut: Future[tuple[list[int], list[Any], int]] | None = (
                        pref.submit(_prepare_batch, batches[0]) if batches else None
                    )
                    for b_idx in range(len(batches)):
                        if progress.cancel_event.is_set():
                            break
                        assert next_fut is not None
                        ids_in_batch, images, raw_count = next_fut.result()
                        if b_idx + 1 < len(batches) and not progress.cancel_event.is_set():
                            next_fut = pref.submit(_prepare_batch, batches[b_idx + 1])
                        else:
                            next_fut = None

                        if progress.cancel_event.is_set():
                            break
                        _commit_batch(ids_in_batch, images, raw_count)

            progress.current_item = ""
            if progress.cancel_event.is_set():
                progress.message = "Embedding cancelled."
            else:
                progress.message = f"Embedding complete — {embedded} asset(s) processed."
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()
            # Drop cached matrices even after an error or cancel: some rows were written.
            if model_key == CLIP_L14_MODEL_KEY:
                _invalidate_clip_caches(request.app.state)
            else:
                invalidate_search_indexes(request.app.state, model_key)

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-embed")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/detect_faces/start
# ---------------------------------------------------------------------------


class _DetectFacesStartBody(BaseModel):
    model_pack: str = "buffalo_l"  # "buffalo_l" | "buffalo_sc"
    det_thresh: float = 0.5
    accelerator: str | None = None  # "gpu" | "tensorrt" | None (uses Setup setting)


@router.post("/api/jobs/detect_faces/start")
def start_detect_faces_job(body: _DetectFacesStartBody, request: Request) -> JSONResponse:
    """Start a background face detection job.

    Uses InsightFace to detect faces and compute 512-d ArcFace identity
    embeddings for every asset in the library.  Results are stored in the
    ``face_embeddings`` table.

    Body fields
    -----------
    model_pack : str
        InsightFace model pack.  ``"buffalo_l"`` (default, best accuracy,
        ~350 MB download) or ``"buffalo_sc"`` (smaller, faster).
    det_thresh : float
        Minimum detection confidence.  Default ``0.5``.
    accelerator : str | None
        Optional ONNX Runtime GPU backend override (``"gpu"`` or
        ``"tensorrt"``).  When omitted, uses the central ``performance.accelerator``
        setting from the Setup page.

    Returns ``409`` if a detect_faces job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    if body.model_pack not in ("buffalo_l", "buffalo_sc"):
        raise HTTPException(
            status_code=400, detail="model_pack must be 'buffalo_l' or 'buffalo_sc'."
        )
    if body.accelerator is not None and body.accelerator not in ("gpu", "tensorrt"):
        raise HTTPException(status_code=400, detail="accelerator must be 'gpu' or 'tensorrt'.")

    existing = jobs.get("detect_faces")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A face detection job is already running.")
    importing = jobs.get("import_immich_faces")
    if importing is not None and importing.running:
        raise HTTPException(status_code=409, detail="An Immich import is running.")

    model_pack = body.model_pack
    det_thresh = body.det_thresh
    if body.accelerator is not None:
        accelerator = body.accelerator
    else:
        from takeout_rater.config import get_performance_settings

        perf_accel = str(get_performance_settings().get("accelerator", "tensorrt"))
        accelerator = "tensorrt" if perf_accel == "tensorrt" else "gpu"
    progress = JobProgress(job_type="detect_faces", running=True, message="Starting…")
    jobs["detect_faces"] = progress

    def _worker() -> None:
        import json as _json
        import struct
        from collections import deque
        from concurrent.futures import Future, ThreadPoolExecutor

        from takeout_rater.db.queries import (
            bulk_insert_face_embeddings,
            clear_face_detection_data,
            finish_face_detection_run,
            insert_face_detection_run,
            list_asset_ids_without_face_detection,
        )
        from takeout_rater.faces.detector import (
            EMBEDDING_DIM,
            FaceDetector,
        )
        from takeout_rater.indexing.thumbnailer import (
            thumb_path_for_id,
        )

        worker_conn = _open_worker_conn(request.app)
        thumbs_dir = _configured_thumbs_dir(request.app)
        db_batch_size = 32
        prefetch_workers = 4
        prefetch_window = 64
        try:
            asset_ids = [
                row[0]
                for row in worker_conn.execute("SELECT id FROM assets ORDER BY id").fetchall()
            ]
            total = len(asset_ids)
            progress.total = total
            if total == 0:
                progress.message = "All assets already have face detections."
                progress.running = False
                progress.done = True
                worker_conn.close()
                return

            probe_thumb = next(
                (
                    thumb_path_for_id(thumbs_dir, aid)
                    for aid in asset_ids
                    if thumb_path_for_id(thumbs_dir, aid).exists()
                ),
                None,
            )

            from takeout_rater.config import get_model_cache_dir

            trt_cache_dir = get_model_cache_dir("onnxruntime-trt")
            detector = FaceDetector(
                model_pack=model_pack,
                det_thresh=det_thresh,
                accelerator=accelerator,
                trt_cache_dir=trt_cache_dir,
            )
            active_accelerator = accelerator
            if accelerator == "tensorrt":
                progress.message = "Starting TensorRT engine and building optimized engines…"
                try:
                    active_providers = detector.verify_tensorrt(probe_thumb)
                    _log.info(
                        "TensorRT face detector verified: model_pack=%s det_thresh=%.3f "
                        "cache_dir=%s probe_thumb=%s active_providers=%s",
                        model_pack,
                        det_thresh,
                        trt_cache_dir,
                        probe_thumb,
                        active_providers,
                    )
                except Exception as exc:  # noqa: BLE001
                    try:
                        import onnxruntime as _ort

                        ort_available_providers = _ort.get_available_providers()
                    except Exception as ort_exc:  # noqa: BLE001
                        ort_available_providers = [f"<unavailable: {ort_exc}>"]
                    _log.exception(
                        "TensorRT face detector startup failed; falling back to CUDA for "
                        "the full face-detection run. model_pack=%s det_thresh=%.3f "
                        "cache_dir=%s probe_thumb=%s requested_providers=%s "
                        "onnxruntime_available_providers=%s failure=%r",
                        model_pack,
                        det_thresh,
                        trt_cache_dir,
                        probe_thumb,
                        detector._providers(),  # noqa: SLF001
                        ort_available_providers,
                        exc,
                    )
                    active_accelerator = "gpu"
                    progress.message = "TensorRT unavailable; switching face detection to CUDA…"
                    detector = FaceDetector(
                        model_pack=model_pack,
                        det_thresh=det_thresh,
                        accelerator=active_accelerator,
                    )
            else:
                progress.message = f"Loading InsightFace ({model_pack}, CUDA)…"

            clear_face_detection_data(worker_conn)

            params = {
                "model_pack": model_pack,
                "det_thresh": det_thresh,
                "accelerator": active_accelerator,
            }
            if active_accelerator != accelerator:
                params["requested_accelerator"] = accelerator
            params_json = _json.dumps(params, separators=(",", ":"), sort_keys=True)
            run_id = insert_face_detection_run(worker_conn, model_pack, params_json)

            asset_ids = list_asset_ids_without_face_detection(worker_conn, run_id=run_id)
            total = len(asset_ids)
            progress.total = total
            progress.phase_started_at = time.time()

            processed = 0
            total_faces = 0
            backend_suffix = " on CUDA" if active_accelerator == "gpu" else ""
            db_rows: list[tuple[int, int, int, float, float, float, float, float, bytes]] = []

            def _load_thumb(aid: int) -> tuple[int, Path, object | None]:
                thumb = thumb_path_for_id(thumbs_dir, aid)
                if not thumb.exists():
                    return aid, thumb, None
                try:
                    import cv2

                    img_array = cv2.imread(str(thumb))
                except ImportError:
                    return aid, thumb, None
                except Exception:  # noqa: BLE001
                    _log.warning("Could not read thumbnail %s", thumb, exc_info=True)
                    return aid, thumb, None
                return aid, thumb, img_array

            def _detect_loaded_faces(aid: int, thumb: Path, img_array: object | None) -> None:
                nonlocal total_faces
                if img_array is None and (
                    hasattr(detector, "detect_batched") or hasattr(detector, "detect_from_array")
                ):
                    return

                progress.current_item = str(thumb.name)
                try:
                    if img_array is not None and hasattr(detector, "detect_from_array"):
                        faces = detector.detect_from_array(img_array)
                    elif img_array is not None and hasattr(detector, "detect_batched"):
                        faces = detector.detect_batched(img_array)
                    else:
                        faces = detector.detect(thumb)
                except Exception:  # noqa: BLE001
                    _log.warning("Face detection failed for thumbnail %s", thumb, exc_info=True)
                    return

                for face in faces:
                    blob = struct.pack(f"{EMBEDDING_DIM}f", *face.embedding)
                    db_rows.append(
                        (
                            aid,
                            run_id,
                            face.face_index,
                            face.bbox[0],
                            face.bbox[1],
                            face.bbox[2],
                            face.bbox[3],
                            face.det_score,
                            blob,
                        )
                    )
                    total_faces += 1

            def _handle_loaded_result(aid: int, thumb: Path, img_array: object | None) -> None:
                nonlocal processed
                _detect_loaded_faces(aid, thumb, img_array)
                processed += 1

                if db_rows and (processed % db_batch_size == 0):
                    bulk_insert_face_embeddings(worker_conn, db_rows)
                    db_rows.clear()

                progress.processed = processed
                progress.message = (
                    f"Detecting faces{backend_suffix}… {processed}\u202f/\u202f{total}"
                    f" ({total_faces} face(s) found)"
                )

            asset_iter = iter(asset_ids)
            pending: deque[Future[tuple[int, Path, object | None]]] = deque()

            def _fill_prefetch(executor: ThreadPoolExecutor) -> None:
                while len(pending) < prefetch_window and not progress.cancel_event.is_set():
                    try:
                        aid = next(asset_iter)
                    except StopIteration:
                        break
                    pending.append(executor.submit(_load_thumb, aid))

            if threading.Thread is not _REAL_THREAD:
                for aid in asset_ids:
                    if progress.cancel_event.is_set():
                        break
                    _handle_loaded_result(*_load_thumb(aid))
            else:
                with ThreadPoolExecutor(max_workers=prefetch_workers) as executor:
                    _fill_prefetch(executor)
                    while pending and not progress.cancel_event.is_set():
                        future = pending.popleft()
                        try:
                            aid, thumb, img_array = future.result()
                        except Exception:  # noqa: BLE001
                            _log.warning("Thumbnail prefetch failed", exc_info=True)
                            _fill_prefetch(executor)
                            continue

                        _fill_prefetch(executor)
                        _handle_loaded_result(aid, thumb, img_array)

                    for future in pending:
                        future.cancel()

            if db_rows:
                bulk_insert_face_embeddings(worker_conn, db_rows)

            finish_face_detection_run(worker_conn, run_id)
            progress.current_item = ""
            if progress.cancel_event.is_set():
                progress.message = f"Face detection cancelled — {total_faces} face(s) found."
            else:
                progress.message = (
                    f"Face detection complete — {processed} asset(s) processed,"
                    f" {total_faces} face(s) found."
                )
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-detect-faces")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/cluster_faces/start
# ---------------------------------------------------------------------------


class _ClusterFacesStartBody(BaseModel):
    method: str = "hdbscan"  # "hdbscan" | "dbscan"
    eps: float = 0.5
    min_samples: int = 2
    min_cluster_size: int = 2
    detection_run_id: int | None = None


@router.post("/api/jobs/cluster_faces/start")
def start_cluster_faces_job(body: _ClusterFacesStartBody, request: Request) -> JSONResponse:
    """Start a background face clustering job.

    Clusters face embeddings into person groups using DBSCAN with cosine
    distance.  Requires at least one completed face detection run.

    Body fields
    -----------
    method : str
        Clustering algorithm. ``"hdbscan"`` (default) handles variable-density
        person groups; ``"dbscan"`` uses a fixed cosine-distance radius.
    eps : float
        DBSCAN neighbourhood radius (cosine distance).  Default ``0.5``.
        Used only when ``method`` is ``"dbscan"``.
    min_samples : int
        Minimum samples parameter. Default ``2``.
    min_cluster_size : int
        Minimum faces per HDBSCAN cluster. Default ``2``.
    detection_run_id : int, optional
        Restrict to faces from a specific detection run.

    Returns ``409`` if a cluster_faces job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    existing = jobs.get("cluster_faces")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A face clustering job is already running.")
    importing = jobs.get("import_immich_faces")
    if importing is not None and importing.running:
        raise HTTPException(status_code=409, detail="An Immich import is running.")

    if body.method not in ("hdbscan", "dbscan"):
        raise HTTPException(status_code=400, detail="method must be 'hdbscan' or 'dbscan'.")

    method = body.method
    eps = body.eps
    min_samples = body.min_samples
    min_cluster_size = body.min_cluster_size
    detection_run_id = body.detection_run_id
    progress = JobProgress(job_type="cluster_faces", running=True, message="Starting…")
    jobs["cluster_faces"] = progress

    def _worker() -> None:
        from takeout_rater.db.queries import count_face_embeddings, get_latest_face_detection_run_id
        from takeout_rater.faces.clustering import cluster_faces

        worker_conn = _open_worker_conn(request.app)
        try:
            effective_detection_run_id = detection_run_id
            if effective_detection_run_id is None:
                effective_detection_run_id = get_latest_face_detection_run_id(worker_conn)

            n_emb = count_face_embeddings(worker_conn, run_id=effective_detection_run_id)
            if n_emb == 0:
                progress.message = "No face embeddings found. Run the Face Detection job first."
                progress.running = False
                progress.done = True
                return

            progress.message = f"Clustering {n_emb} face embedding(s)…"
            progress.total = n_emb

            def _cb(processed: int, total: int) -> None:
                progress.processed = processed
                progress.total = total

            n_clusters = cluster_faces(
                worker_conn,
                detection_run_id=effective_detection_run_id,
                method=method,
                eps=eps,
                min_samples=min_samples,
                min_cluster_size=min_cluster_size,
                on_progress=_cb,
            )
            progress.message = f"Face clustering complete — {n_clusters} person group(s) found."
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-cluster-faces")
    thread.start()

    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/import_immich_faces/start
# ---------------------------------------------------------------------------


@router.post("/api/jobs/import_immich_faces/start")
def start_import_immich_faces_job(request: Request, file: UploadFile) -> JSONResponse:
    """Start a background import of faces and named people from Immich.

    ``file`` is the CSV (optionally gzipped) written by the export command on
    the Faces page; see :mod:`takeout_rater.faces.immich`.  A new import
    replaces the earlier one.

    Returns ``409`` if an import, detection or clustering of faces is running.
    """
    import shutil
    import tempfile

    photos_root = _require_photos_root(request)
    jobs = _get_jobs(request.app)
    for job_type in ("import_immich_faces", "detect_faces", "cluster_faces"):
        existing = jobs.get(job_type)
        if existing is not None and existing.running:
            raise HTTPException(status_code=409, detail="Another face job is already running.")

    progress = JobProgress(
        job_type="import_immich_faces", running=True, message="Reading the export file…"
    )
    jobs["import_immich_faces"] = progress

    # The upload is closed when the request ends, so the worker needs a copy.
    tmp_dir = Path(tempfile.mkdtemp(prefix="takeout-rater-immich-"))
    export_path = tmp_dir / "export"
    try:
        with export_path.open("wb") as out:
            shutil.copyfileobj(file.file, out, 1024 * 1024)
    except OSError as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        progress.running = False
        progress.done = True
        progress.error = f"Could not save the uploaded file: {exc}"
        raise HTTPException(status_code=500, detail=progress.error) from exc
    source_name = file.filename or "upload"

    def _worker() -> None:
        from takeout_rater.faces.immich import ImmichImportError, import_immich_faces

        worker_conn = None

        def _cb(processed: int, total: int, current: str) -> None:
            progress.processed = processed
            progress.total = total
            progress.current_item = current
            progress.message = f"Matching photos… {processed:,} / {total:,} files checked"

        try:
            worker_conn = _open_worker_conn(request.app)
            result = import_immich_faces(
                worker_conn,
                export_path,
                photos_root,
                thumbs_dir=_configured_thumbs_dir(request.app),
                source_name=source_name,
                on_progress=_cb,
                should_cancel=progress.cancel_event.is_set,
            )
            if result.cancelled:
                progress.message = "Import cancelled — nothing was changed."
            else:
                progress.message = (
                    f"Import complete — {result.faces_imported:,} of"
                    f" {result.faces_in_export:,} face(s) in {result.photos_matched:,} of"
                    f" {result.photos_in_export:,} photo(s), {result.people:,} people"
                    f" ({result.named_people:,} named)."
                )
        except ImmichImportError as exc:
            progress.error = str(exc)
        except Exception as exc:  # noqa: BLE001
            _log.exception("Immich face import failed")
            progress.error = str(exc)
        finally:
            if worker_conn is not None:
                worker_conn.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if progress.error:
                progress.message = f"Error: {progress.error}"
            progress.current_item = ""
            progress.running = False
            progress.done = True

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-import-immich").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/import_immich_faces/cancel")
def cancel_import_immich_faces_job(request: Request) -> JSONResponse:
    """Request cancellation of the running Immich import (``404`` if none is running)."""
    p = _get_jobs(request.app).get("import_immich_faces")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No Immich import is currently running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/send_immich_scores/start
# ---------------------------------------------------------------------------


class _SendImmichScoresBody(BaseModel):
    server_url: str
    api_key: str


@router.post("/api/jobs/send_immich_scores/start")
def start_send_immich_scores_job(request: Request, body: _SendImmichScoresBody) -> JSONResponse:
    """Send all scores to an Immich server that runs the takeout-rater add-on.

    The API key is only used for this job and not stored; see
    :mod:`takeout_rater.export.immich_scores`.

    Returns ``400`` for an unusable address or key and ``409`` if a send is
    already running.
    """
    from takeout_rater.export.immich_scores import ImmichClient, ImmichSendError, send_scores
    from takeout_rater.scoring.scorers.registry import list_specs

    photos_root = _require_photos_root(request)
    jobs = _get_jobs(request.app)
    existing = jobs.get("send_immich_scores")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="Scores are already being sent.")
    try:
        client = ImmichClient(body.server_url, body.api_key)
    except ImmichSendError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    progress = JobProgress(
        job_type="send_immich_scores", running=True, message="Connecting to Immich…"
    )
    jobs["send_immich_scores"] = progress

    def _worker() -> None:
        worker_conn = None

        def _cb(processed: int, total: int, current: str) -> None:
            progress.processed = processed
            progress.total = total
            progress.current_item = current
            progress.message = f"Sending scores… {processed:,} / {total:,} photos"

        try:
            worker_conn = _open_worker_conn(request.app)
            result = send_scores(
                worker_conn,
                photos_root,
                client,
                list_specs(),
                on_progress=_cb,
                should_cancel=progress.cancel_event.is_set,
            )
            progress.message = (
                f"{'Cancelled' if result.cancelled else 'Done'} — Immich now has"
                f" {result.metrics} score(s) for {result.matched:,} photo(s)."
            )
            missing = result.processed - result.matched - result.unreadable
            if missing > 0:
                progress.message += f" {missing:,} photo(s) are not in Immich."
            if result.unreadable:
                progress.message += f" {result.unreadable:,} file(s) could not be read."
        except ImmichSendError as exc:
            progress.error = str(exc)
        except Exception as exc:  # noqa: BLE001
            _log.exception("Sending scores to Immich failed")
            progress.error = str(exc)
        finally:
            if worker_conn is not None:
                worker_conn.close()
            if progress.error:
                progress.message = f"Error: {progress.error}"
            progress.current_item = ""
            progress.running = False
            progress.done = True

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-send-immich").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/send_immich_scores/cancel")
def cancel_send_immich_scores_job(request: Request) -> JSONResponse:
    """Request cancellation of the running send (``404`` if none is running)."""
    p = _get_jobs(request.app).get("send_immich_scores")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No scores are being sent.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/geocode/start
# ---------------------------------------------------------------------------


class _GeocodeStartBody(BaseModel):
    mode: str = "missing_only"  # "missing_only" | "full"


@router.post("/api/jobs/geocode/start")
def start_geocode_job(request: Request, body: _GeocodeStartBody | None = None) -> JSONResponse:
    """Start a background job that adds place names from GPS coordinates.

    Uses an offline GeoNames gazetteer (no network access) to turn each
    asset's ``geo_lat`` / ``geo_lon`` (or EXIF fallback) into country, region
    and city, stored in ``asset_places``.  ``mode="missing_only"`` (default)
    only processes assets without a stored place or whose coordinates changed;
    ``mode="full"`` recomputes everything.

    Returns ``409`` if a geocode job is already running.
    """
    _require_db(request)
    mode = body.mode if body is not None else "missing_only"
    if mode not in ("missing_only", "full"):
        raise HTTPException(status_code=400, detail=f"Unknown mode: {mode!r}")
    jobs = _get_jobs(request.app)
    existing = jobs.get("geocode")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A place-name job is already running.")

    progress = JobProgress(job_type="geocode", running=True, message="Loading place data\u2026")
    jobs["geocode"] = progress
    app = request.app

    def _worker() -> None:
        from takeout_rater.geo.library import geocode_library

        worker_conn = _open_worker_conn(app)
        try:

            def _cb(done: int, total: int) -> None:
                progress.processed = done
                progress.total = total
                progress.message = f"Looking up place names\u2026 {done}\u202f/\u202f{total}"

            result = geocode_library(
                worker_conn,
                missing_only=(mode == "missing_only"),
                on_progress=_cb,
                cancel_check=progress.cancel_event.is_set,
            )
            if result.cancelled:
                progress.message = f"Cancelled — {result.processed} photo(s) processed."
            elif result.processed == 0:
                progress.message = (
                    f"All {result.candidates} geotagged photo(s) already have place names."
                )
            else:
                progress.message = (
                    f"Done — {result.named} of {result.processed} photo(s) got a place name "
                    f"({result.candidates} geotagged in total)."
                )
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-geocode").start()
    return JSONResponse({"status": "started"})


# ---------------------------------------------------------------------------
# POST /api/jobs/ocr/start
# ---------------------------------------------------------------------------


class _OcrStartBody(BaseModel):
    source: str = "thumbnail"  # "thumbnail" | "original"
    accelerator: str = "gpu"  # "gpu" | "cpu"
    min_score: float = 0.6
    redo: bool = False


@router.post("/api/jobs/ocr/start")
def start_ocr_job(body: _OcrStartBody, request: Request) -> JSONResponse:
    """Start a background OCR job that reads text in photos for text search.

    Runs RapidOCR (ONNX Runtime, CUDA when available) on every asset that has
    not been processed yet and stores the recognised text in ``ocr_text``,
    which is indexed by the ``ocr_text_fts`` FTS5 table.

    Body fields
    -----------
    source : str
        ``"thumbnail"`` (default, fast: reads the cached 512 px thumbnails) or
        ``"original"`` (slower: decodes the original photo, downscaled to
        2048 px, which reads much smaller text).  Falls back to the thumbnail
        when an original cannot be decoded.
    accelerator : str
        ``"gpu"`` (CUDA, falling back to CPU) or ``"cpu"``.
    min_score : float
        Drop recognised lines below this confidence (0–1). Default ``0.6``.
    redo : bool
        Process every asset again.  Old results are overwritten asset by
        asset, so a cancelled or failed redo keeps whatever was not reached yet.

    Returns ``409`` if an OCR job is already running.
    """
    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    if body.source not in ("thumbnail", "original"):
        raise HTTPException(status_code=400, detail="source must be 'thumbnail' or 'original'.")
    if body.accelerator not in ("gpu", "cpu"):
        raise HTTPException(status_code=400, detail="accelerator must be 'gpu' or 'cpu'.")
    if not 0.0 <= body.min_score <= 1.0:
        raise HTTPException(status_code=400, detail="min_score must be between 0 and 1.")

    existing = jobs.get("ocr")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="An OCR job is already running.")

    source = body.source
    accelerator = body.accelerator
    min_score = body.min_score
    redo = body.redo
    progress = JobProgress(job_type="ocr", running=True, message="Starting…")
    jobs["ocr"] = progress

    def _worker() -> None:
        from collections import deque
        from concurrent.futures import Future, ThreadPoolExecutor

        from takeout_rater.db.queries import (
            list_asset_ids_without_ocr,
            upsert_ocr_texts,
        )
        from takeout_rater.indexing.thumbnailer import thumb_path_for_id
        from takeout_rater.ocr.engine import ORIGINAL_MAX_SIDE, OcrEngine, load_image_bgr

        worker_conn = _open_worker_conn(request.app)
        thumbs_dir = _configured_thumbs_dir(request.app)
        photos_root = _configured_photos_root(request.app)
        db_batch_size = 64
        prefetch_workers = 4
        # Originals are decoded at up to 2048 px (~12 MB each); keep fewer in flight.
        prefetch_window = 8 if source == "original" else 32
        try:
            if redo:
                asset_ids = [
                    int(r[0])
                    for r in worker_conn.execute("SELECT id FROM assets ORDER BY id").fetchall()
                ]
            else:
                asset_ids = list_asset_ids_without_ocr(worker_conn)
            total = len(asset_ids)
            progress.total = total
            if total == 0:
                progress.message = "All assets already have OCR text."
                progress.running = False
                progress.done = True
                return

            relpaths: dict[int, str] = {}
            if source == "original":
                relpaths = {
                    int(r[0]): r[1]
                    for r in worker_conn.execute("SELECT id, relpath FROM assets").fetchall()
                }

            progress.message = "Loading OCR models…"
            engine = OcrEngine(accelerator=accelerator, min_score=min_score)
            backend = "CUDA" if engine.active_accelerator == "gpu" else "CPU"
            engine_id = engine.engine_id
            progress.diagnostics = {
                "backend": backend,
                "engine": engine_id,
                "source": source,
                "with_text": 0,
                "unreadable": 0,
            }

            def _load(aid: int) -> tuple[int, str, object | None, str]:
                try:
                    return _load_unsafe(aid)
                except Exception:  # noqa: BLE001
                    _log.warning("Could not load image for OCR (asset %s)", aid, exc_info=True)
                    return aid, f"asset {aid}", None, source

            def _load_unsafe(aid: int) -> tuple[int, str, object | None, str]:
                if source == "original" and photos_root is not None:
                    rel = relpaths.get(aid)
                    if rel:
                        img = load_image_bgr(photos_root / rel, max_side=ORIGINAL_MAX_SIDE)
                        if img is not None:
                            return aid, rel, img, "original"
                thumb = thumb_path_for_id(thumbs_dir, aid)
                if not thumb.exists():
                    return aid, thumb.name, None, "thumbnail"
                return aid, thumb.name, load_image_bgr(thumb), "thumbnail"

            rows: list[tuple[int, str, int, float | None, str, str]] = []
            processed = 0
            with_text = 0
            unreadable = 0

            def _handle(aid: int, label: str, img: object | None, used_source: str) -> None:
                nonlocal processed, with_text, unreadable
                progress.current_item = label
                if img is None:
                    unreadable += 1
                    # Leave unreadable assets unprocessed so a later run retries
                    # them (e.g. once thumbnails exist).
                else:
                    try:
                        result = engine.recognize(img)
                    except Exception:  # noqa: BLE001
                        _log.warning("OCR failed for asset %s (%s)", aid, label, exc_info=True)
                        unreadable += 1
                    else:
                        if result.lines:
                            with_text += 1
                        rows.append(
                            (
                                aid,
                                result.text,
                                len(result.lines),
                                result.mean_score,
                                used_source,
                                engine_id,
                            )
                        )
                processed += 1
                if len(rows) >= db_batch_size:
                    upsert_ocr_texts(worker_conn, rows)
                    rows.clear()
                progress.processed = processed
                progress.diagnostics["with_text"] = with_text
                progress.diagnostics["unreadable"] = unreadable
                progress.message = (
                    f"Reading text on {backend}… {processed} / {total} ({with_text} with text)"
                )

            if threading.Thread is not _REAL_THREAD:
                # Tests patch threading.Thread to run synchronously; keep it simple.
                for aid in asset_ids:
                    if progress.cancel_event.is_set():
                        break
                    _handle(*_load(aid))
            else:
                asset_iter = iter(asset_ids)
                pending: deque[Future[tuple[int, str, object | None, str]]] = deque()

                def _fill(executor: ThreadPoolExecutor) -> None:
                    while len(pending) < prefetch_window and not progress.cancel_event.is_set():
                        try:
                            next_aid = next(asset_iter)
                        except StopIteration:
                            break
                        pending.append(executor.submit(_load, next_aid))

                with ThreadPoolExecutor(max_workers=prefetch_workers) as executor:
                    _fill(executor)
                    while pending and not progress.cancel_event.is_set():
                        future = pending.popleft()
                        _fill(executor)
                        try:
                            loaded = future.result()
                        except Exception:  # noqa: BLE001
                            # _load catches its own errors; this only covers the
                            # executor itself failing.  Still count the asset.
                            _log.warning("OCR image prefetch failed", exc_info=True)
                            _handle(-1, "", None, source)
                            continue
                        _handle(*loaded)
                    for future in pending:
                        future.cancel()

            if rows:
                upsert_ocr_texts(worker_conn, rows)

            progress.current_item = ""
            if progress.cancel_event.is_set():
                progress.message = (
                    f"OCR cancelled — {processed} asset(s) processed, {with_text} with text."
                )
            else:
                progress.message = (
                    f"OCR complete — {processed} asset(s) processed, {with_text} with text."
                )
                if unreadable:
                    progress.message += f" {unreadable} could not be read."
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            _log.exception("OCR job failed")
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-ocr")
    thread.start()

    return JSONResponse({"status": "started"})


@router.post("/api/jobs/ocr/cancel")
def cancel_ocr_job(request: Request) -> JSONResponse:
    """Request cancellation of the running OCR job (``404`` if none is running)."""
    jobs = _get_jobs(request.app)
    p = jobs.get("ocr")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No OCR job is currently running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/caption/start
# ---------------------------------------------------------------------------


class _CaptionStartBody(BaseModel):
    model_id: str = "florence-community/Florence-2-base"
    task: str = "<CAPTION>"
    batch_size: int = 8
    accelerator: str = "gpu"  # "gpu" | "cpu"
    redo: bool = False
    skip_with_embedded_prompt: bool = False


@router.post("/api/jobs/caption/start")
def start_caption_job(body: _CaptionStartBody, request: Request) -> JSONResponse:
    """Start a background Florence-2 auto-captioning job.

    Generates captions for photos using ``Florence2ForConditionalGeneration``
    and stores them in ``asset_captions`` (with trigram FTS5 indexing) so they
    can be searched and used as fallback prompts by AI quality scorers.

    Returns ``409`` if a captioning job is already running.
    """
    from takeout_rater.captioning.engine import AVAILABLE_MODELS, AVAILABLE_TASKS

    _require_photos_root(request)
    jobs = _get_jobs(request.app)

    if body.model_id not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model_id: {body.model_id!r}.")
    if body.task not in AVAILABLE_TASKS:
        raise HTTPException(status_code=400, detail=f"Unsupported task: {body.task!r}.")
    if body.accelerator not in ("gpu", "cpu"):
        raise HTTPException(status_code=400, detail="accelerator must be 'gpu' or 'cpu'.")
    if not 1 <= body.batch_size <= 64:
        raise HTTPException(status_code=400, detail="batch_size must be between 1 and 64.")

    existing = jobs.get("caption")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="A captioning job is already running.")

    model_id = body.model_id
    task = body.task
    batch_size = body.batch_size
    accelerator = body.accelerator
    redo = body.redo
    skip_with_embedded_prompt = body.skip_with_embedded_prompt
    progress = JobProgress(job_type="caption", running=True, message="Starting…")
    jobs["caption"] = progress

    def _worker() -> None:
        from collections import deque
        from concurrent.futures import Future, ThreadPoolExecutor

        from takeout_rater.captioning.engine import CaptionEngine, load_image_rgb
        from takeout_rater.captioning.prompts import extract_embedded_prompt_from_metadata
        from takeout_rater.config import get_performance_settings
        from takeout_rater.db.queries import (
            list_asset_ids_without_caption,
            upsert_asset_captions,
        )
        from takeout_rater.indexing.thumbnailer import thumb_path_for_id

        worker_conn = _open_worker_conn(request.app)
        thumbs_dir = _configured_thumbs_dir(request.app)
        photos_root = _configured_photos_root(request.app)
        engine: CaptionEngine | None = None
        try:
            if redo:
                asset_ids = [
                    int(r[0])
                    for r in worker_conn.execute("SELECT id FROM assets ORDER BY id").fetchall()
                ]
            else:
                asset_ids = list_asset_ids_without_caption(worker_conn)

            skipped_embedded = 0
            if skip_with_embedded_prompt and asset_ids:
                embedded_ids: set[int] = set()
                for start in range(0, len(asset_ids), 500):
                    chunk = asset_ids[start : start + 500]
                    placeholders = ",".join("?" * len(chunk))
                    meta_rows = worker_conn.execute(
                        f"SELECT asset_id, exif_json, pnginfo_json FROM asset_metadata"
                        f" WHERE asset_id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    for r in meta_rows:
                        if extract_embedded_prompt_from_metadata(
                            {"exif_json": r[1], "pnginfo_json": r[2]}
                        ):
                            embedded_ids.add(int(r[0]))
                if embedded_ids:
                    before = len(asset_ids)
                    asset_ids = [aid for aid in asset_ids if aid not in embedded_ids]
                    skipped_embedded = before - len(asset_ids)

            total = len(asset_ids)
            progress.total = total
            if total == 0:
                if skipped_embedded:
                    progress.message = (
                        f"All remaining assets already have embedded prompts "
                        f"({skipped_embedded} skipped)."
                    )
                else:
                    progress.message = "All assets already have captions."
                progress.running = False
                progress.done = True
                return

            relpaths: dict[int, str] = {
                int(r[0]): r[1]
                for r in worker_conn.execute("SELECT id, relpath FROM assets").fetchall()
            }

            perf = get_performance_settings()
            fp16 = bool(perf.get("clip_fp16", True))
            progress.message = f"Loading {model_id.rsplit('/', 1)[-1]}…"
            engine = CaptionEngine(
                model_id=model_id,
                task=task,
                accelerator=accelerator,
                fp16=fp16,
            )
            backend = "CUDA" if engine.active_accelerator == "gpu" else "CPU"
            progress.diagnostics = {
                "backend": backend,
                "model_id": model_id,
                "task": task,
                "batch_size": batch_size,
                "captioned": 0,
                "unreadable": 0,
                "skipped_embedded": skipped_embedded,
            }

            def _load(aid: int) -> tuple[int, str, object | None]:
                label = relpaths.get(aid, f"asset {aid}")
                thumb = thumb_path_for_id(thumbs_dir, aid)
                if thumb.exists():
                    img = load_image_rgb(thumb)
                    if img is not None:
                        return aid, label, img
                if photos_root is not None:
                    rel = relpaths.get(aid)
                    if rel:
                        img = load_image_rgb(photos_root / rel)
                        if img is not None:
                            return aid, label, img
                return aid, label, None

            processed = 0
            captioned = 0
            unreadable = 0

            def _flush_batch(items: list[tuple[int, str, object | None]]) -> None:
                nonlocal processed, captioned, unreadable
                assert engine is not None
                valid: list[tuple[int, str, object]] = []
                for aid, label, img in items:
                    progress.current_item = label
                    if img is None:
                        unreadable += 1
                    else:
                        valid.append((aid, label, img))

                db_rows: list[tuple[int, str, str, str]] = []
                if valid:
                    try:
                        texts = engine.caption_batch([img for _, _, img in valid])
                        for (aid, _label, _img), text in zip(valid, texts, strict=True):
                            db_rows.append((aid, text, task, model_id))
                            if text:
                                captioned += 1
                    except Exception:  # noqa: BLE001
                        # Fall back to one-by-one so one bad image does not poison the batch.
                        _log.warning("Batch caption failed; retrying individually", exc_info=True)
                        for aid, label, img in valid:
                            if progress.cancel_event.is_set():
                                break
                            try:
                                text = engine.caption_batch([img])[0]
                                db_rows.append((aid, text, task, model_id))
                                if text:
                                    captioned += 1
                            except Exception:  # noqa: BLE001
                                _log.warning(
                                    "Captioning failed for asset %s (%s)", aid, label, exc_info=True
                                )
                                unreadable += 1

                if db_rows:
                    upsert_asset_captions(worker_conn, db_rows)
                processed += len(items)
                progress.processed = processed
                progress.diagnostics["captioned"] = captioned
                progress.diagnostics["unreadable"] = unreadable
                progress.message = (
                    f"Captioning on {backend}… {processed}\u202f/\u202f{total} "
                    f"({captioned} captioned)"
                )

            if threading.Thread is not _REAL_THREAD:
                for start in range(0, total, batch_size):
                    if progress.cancel_event.is_set():
                        break
                    chunk_ids = asset_ids[start : start + batch_size]
                    _flush_batch([_load(aid) for aid in chunk_ids])
            else:
                prefetch_window = max(batch_size * 2, 16)
                asset_iter = iter(asset_ids)
                pending: deque[Future[tuple[int, str, object | None]]] = deque()

                def _fill(executor: ThreadPoolExecutor) -> None:
                    while len(pending) < prefetch_window and not progress.cancel_event.is_set():
                        try:
                            next_aid = next(asset_iter)
                        except StopIteration:
                            break
                        pending.append(executor.submit(_load, next_aid))

                with ThreadPoolExecutor(max_workers=4) as executor:
                    _fill(executor)
                    batch_buf: list[tuple[int, str, object | None]] = []
                    while pending and not progress.cancel_event.is_set():
                        future = pending.popleft()
                        _fill(executor)
                        try:
                            batch_buf.append(future.result())
                        except Exception:  # noqa: BLE001
                            _log.warning("Caption image prefetch failed", exc_info=True)
                            batch_buf.append((-1, "", None))
                        if len(batch_buf) >= batch_size:
                            _flush_batch(batch_buf)
                            batch_buf.clear()
                    if batch_buf and not progress.cancel_event.is_set():
                        _flush_batch(batch_buf)
                    for future in pending:
                        future.cancel()

            progress.current_item = ""
            if progress.cancel_event.is_set():
                progress.message = (
                    f"Captioning cancelled — {processed} asset(s) processed, {captioned} captioned."
                )
            else:
                progress.message = (
                    f"Captioning complete — {processed} asset(s) processed, {captioned} captioned."
                )
                if skipped_embedded:
                    progress.message += f" {skipped_embedded} skipped (embedded prompt)."
                if unreadable:
                    progress.message += f" {unreadable} could not be read."
            progress.running = False
            progress.done = True
        except Exception as exc:  # noqa: BLE001
            _log.exception("Captioning job failed")
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
            progress.current_item = ""
            progress.running = False
            progress.done = True
        finally:
            if engine is not None:
                engine.close()
            worker_conn.close()

    thread = threading.Thread(target=_worker, daemon=True, name="takeout-rater-caption")
    thread.start()

    return JSONResponse({"status": "started"})


@router.post("/api/jobs/caption/cancel")
def cancel_caption_job(request: Request) -> JSONResponse:
    """Request cancellation of the running captioning job (``404`` if none is running)."""
    jobs = _get_jobs(request.app)
    p = jobs.get("caption")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No captioning job is currently running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/trips/start  ·  POST /api/jobs/trips/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/trips/start")
def start_trips_job(request: Request, body: TripDetectBody | None = None) -> JSONResponse:
    """Start (re-)detecting trips and events in the background.

    Body fields mirror :class:`takeout_rater.events.detector.DetectionParams`
    (all optional).  Progress is reported under job type ``"trips"``; the
    stored trips are only replaced at the very end, so cancelling leaves the
    previous result intact.  Returns ``409`` if a trips job is already running.
    """
    from takeout_rater.events.detector import DetectionParams

    _require_db(request)
    jobs = _get_jobs(request.app)
    existing = jobs.get("trips")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="Trip detection is already running.")

    params = DetectionParams(**(body or TripDetectBody()).model_dump())
    progress = JobProgress(job_type="trips", running=True, message="Starting…")
    jobs["trips"] = progress

    def _worker() -> None:
        from takeout_rater.events.service import DetectionCancelled, run_detection

        worker_conn = _open_worker_conn(request.app)
        try:

            def _cb(message: str, step: int, n_steps: int) -> None:
                progress.message = message
                progress.processed = step
                progress.total = n_steps

            summary = run_detection(
                worker_conn,
                params,
                on_progress=_cb,
                should_cancel=progress.cancel_event.is_set,
            )
            progress.diagnostics = summary
            progress.processed = progress.total
            progress.message = (
                f"Found {summary['n_trips']} trip(s) and {summary['n_events']} event(s) "
                f"in {summary['elapsed_s']} s."
            )
        except DetectionCancelled:
            progress.message = "Cancelled — previous trips and events kept."
        except Exception as exc:  # noqa: BLE001
            _log.exception("Trip detection failed")
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
        finally:
            progress.running = False
            progress.done = True
            worker_conn.close()

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-trips").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/trips/cancel")
def cancel_trips_job(request: Request) -> JSONResponse:
    """Request cancellation of a running trip detection job."""
    p = _get_jobs(request.app).get("trips")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No trip detection job is running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/smart_albums/start  ·  POST /api/jobs/smart_albums/cancel
# ---------------------------------------------------------------------------


@router.post("/api/jobs/smart_albums/start")
def start_smart_albums_job(request: Request, body: SmartAlbumsBody | None = None) -> JSONResponse:
    """Cluster CLIP embeddings into named album suggestions in the background.

    Progress is reported under job type ``"smart_albums"``.  Suggestions are
    only replaced at the very end, so cancelling keeps the previous ones; kept
    albums are never touched.  Returns ``409`` if the job is already running.
    """
    from takeout_rater.smart_albums.suggest import SuggestParams

    _require_db(request)
    jobs = _get_jobs(request.app)
    existing = jobs.get("smart_albums")
    if existing is not None and existing.running:
        raise HTTPException(status_code=409, detail="Album suggestion is already running.")

    params = SuggestParams(**(body or SmartAlbumsBody()).model_dump())
    progress = JobProgress(job_type="smart_albums", running=True, message="Starting…")
    jobs["smart_albums"] = progress
    encoder = getattr(request.app.state, "smart_albums_text_encoder", None)  # tests

    def _worker() -> None:
        from takeout_rater.smart_albums.service import SuggestionCancelled, run_suggestions

        worker_conn = _open_worker_conn(request.app)
        try:

            def _cb(message: str, step: int, n_steps: int) -> None:
                progress.message = message
                progress.processed = step
                progress.total = n_steps

            summary = run_suggestions(
                worker_conn,
                params,
                encode_texts=encoder,
                on_progress=_cb,
                should_cancel=progress.cancel_event.is_set,
            )
            progress.diagnostics = summary
            progress.processed = progress.total
            model_lbl = "SigLIP 2" if summary.get("embedding_model") == "siglip2" else "CLIP"
            progress.message = (
                f"Suggested {summary['n_albums']} album(s) from "
                f"{summary['n_photos']:,} photos ({model_lbl}) in {summary['elapsed_s']} s."
            )
        except SuggestionCancelled:
            progress.message = "Cancelled — previous suggestions kept."
        except Exception as exc:  # noqa: BLE001
            _log.exception("Smart album suggestion failed")
            progress.error = str(exc)
            progress.message = f"Error: {exc}"
        finally:
            progress.running = False
            progress.done = True
            worker_conn.close()

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-smart-albums").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/smart_albums/cancel")
def cancel_smart_albums_job(request: Request) -> JSONResponse:
    """Request cancellation of a running smart album suggestion job."""
    p = _get_jobs(request.app).get("smart_albums")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No album suggestion job is running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


# ---------------------------------------------------------------------------
# POST /api/jobs/delete/start  ·  POST /api/jobs/delete/cancel
# ---------------------------------------------------------------------------


class _DeleteStartBody(BaseModel):
    physical: bool = False


def _get_delete_runner_state(
    app: object,
) -> tuple[threading.Lock, deque[tuple[list[int], bool]], set[int]]:
    """Return (lock, pending_batches_deque, inflight_ids_set) stored on *app.state*."""
    state = app.state  # type: ignore[union-attr]
    lock: threading.Lock | None = getattr(state, "delete_runner_lock", None)
    if lock is None:
        lock = threading.Lock()
        state.delete_runner_lock = lock
    pending: deque[tuple[list[int], bool]] | None = getattr(state, "delete_pending_batches", None)
    if pending is None:
        pending = deque()
        state.delete_pending_batches = pending
    inflight: set[int] | None = getattr(state, "delete_inflight_ids", None)
    if inflight is None:
        inflight = set()
        state.delete_inflight_ids = inflight
    return lock, pending, inflight


def _requeue_surviving_assets(conn: sqlite3.Connection, asset_ids: list[int]) -> int:
    """Return any still-existing *asset_ids* to ``deletion_candidates``."""
    if not asset_ids:
        return 0
    from takeout_rater.db.queries import add_deletion_candidates

    return add_deletion_candidates(conn, asset_ids)


@router.post("/api/jobs/delete/start")
def start_delete_job(
    request: Request,
    body: _DeleteStartBody | None = None,
) -> JSONResponse:
    """Detach the current staging deletion queue into a background FIFO runner.

    Snapshotting and clearing ``deletion_candidates`` up front keeps the staging
    queue immediately open for new selections.  If a deletion batch is already
    running, the new batch is appended to the FIFO queue and executes right
    after the current batch finishes (preserving each batch's own ``physical``
    setting).  Any assets that fail or are cancelled before deletion are
    automatically returned to ``deletion_candidates``.
    """
    _require_db(request)
    physical = bool(body.physical) if body is not None else False
    if physical:
        _require_photos_root(request)

    from takeout_rater.db.queries import list_deletion_candidates, remove_deletion_candidates

    snap_conn = _open_worker_conn(request.app)
    try:
        candidates = list_deletion_candidates(snap_conn)
        asset_ids = [int(c["asset_id"]) for c in candidates]
        if asset_ids:
            remove_deletion_candidates(snap_conn, asset_ids)
    finally:
        snap_conn.close()

    jobs = _get_jobs(request.app)
    lock, pending, inflight = _get_delete_runner_state(request.app)

    with lock:
        existing = jobs.get("delete")
        if not asset_ids:
            if existing is not None and existing.running:
                raise HTTPException(status_code=400, detail="Deletion queue is empty.")
            jobs["delete"] = JobProgress(
                job_type="delete",
                running=False,
                done=True,
                message="Deletion queue is empty.",
            )
            return JSONResponse({"status": "started"})

        inflight.update(asset_ids)
        pending.append((asset_ids, physical))

        if existing is not None and existing.running:
            existing.diagnostics = {
                **existing.diagnostics,
                "waiting_batches": len(pending),
                "waiting_assets": sum(len(b[0]) for b in pending),
            }
            return JSONResponse(
                {
                    "status": "queued",
                    "waiting_batches": len(pending),
                    "batch_size": len(asset_ids),
                }
            )

        progress = JobProgress(job_type="delete", running=True, message="Starting deletion…")
        jobs["delete"] = progress
        request.app.state.delete_pending_disk = None

    trash_fn = getattr(request.app.state, "delete_trash_fn", None)  # injectable for tests

    def _worker() -> None:
        from takeout_rater.api.search import invalidate_search_indexes
        from takeout_rater.indexing.prune import delete_assets

        worker_conn = _open_worker_conn(request.app)
        total_deleted = 0
        total_trashed = 0
        total_failed = 0
        batches_run = 0
        any_physical = False
        untrashed_assets = 0
        untrashed_relpaths: list[str] = []
        untrashed_sidecars: list[str] = []
        all_errors: list[str] = []
        active_batch_ids: list[int] = []
        photos_root: Path | None = None

        def _finalize_unlocked() -> None:
            """Finalize progress while holding *lock* so no new batch can strand."""
            parts = [f"Deleted {total_deleted} photo(s) from database"]
            if any_physical:
                parts.append(f"moved {total_trashed} file(s) to Recycle Bin / Trash")
            if batches_run > 1:
                parts.append(f"across {batches_run} batches")
            if total_failed:
                parts.append(f"{total_failed} failed (returned to queue)")
            if progress.cancel_event.is_set():
                progress.message = f"Deletion cancelled — {'; '.join(parts)}."
            else:
                progress.message = f"Deletion complete — {'; '.join(parts)}."
            can_delete_from_disk = bool(
                untrashed_assets > 0
                and untrashed_relpaths
                and photos_root is not None
                and photos_root.is_dir()
            )
            if can_delete_from_disk:
                request.app.state.delete_pending_disk = {
                    "relpaths": list(dict.fromkeys(untrashed_relpaths)),
                    "sidecars": list(dict.fromkeys(untrashed_sidecars)),
                    "asset_count": untrashed_assets,
                }
            else:
                request.app.state.delete_pending_disk = None
            progress.diagnostics = {
                "assets_deleted": total_deleted,
                "files_trashed": total_trashed,
                "failed_assets": total_failed,
                "batches_run": batches_run,
                "waiting_batches": 0,
                "waiting_assets": 0,
                "can_delete_from_disk": can_delete_from_disk,
                "untrashed_assets": untrashed_assets if can_delete_from_disk else 0,
                **({"errors": all_errors[:20]} if all_errors else {}),
            }
            progress.current_item = ""
            progress.running = False
            progress.done = True

        try:
            photos_root = _configured_photos_root(request.app)
            thumbs_dir = _configured_thumbs_dir(request.app)

            while True:
                requeue_on_cancel: list[int] = []
                next_batch: tuple[list[int], bool] | None = None
                waiting_batches = 0
                waiting_assets = 0
                with lock:
                    if progress.cancel_event.is_set():
                        while pending:
                            rem_ids, _ = pending.popleft()
                            requeue_on_cancel.extend(rem_ids)
                            inflight.difference_update(rem_ids)
                        _finalize_unlocked()
                    elif not pending:
                        # Atomic check-and-idle under the same lock as start_delete_job.
                        _finalize_unlocked()
                    else:
                        next_batch = pending.popleft()
                        active_batch_ids = list(next_batch[0])
                        waiting_batches = len(pending)
                        waiting_assets = sum(len(b[0]) for b in pending)
                if requeue_on_cancel:
                    _requeue_surviving_assets(worker_conn, requeue_on_cancel)
                if next_batch is None:
                    break
                batch_ids, batch_physical = next_batch

                batches_run += 1
                any_physical = any_physical or batch_physical
                batch_total = len(batch_ids)
                progress.processed = 0
                progress.total = batch_total
                progress.phase_started_at = time.time()
                progress.diagnostics = {
                    **progress.diagnostics,
                    "waiting_batches": waiting_batches,
                    "waiting_assets": waiting_assets,
                }
                action_verb = "Trashing & deleting" if batch_physical else "Deleting from database"
                progress.message = f"{action_verb} {batch_total} photo(s)…"

                def _cb(
                    done_n: int,
                    tot: int,
                    relpath: str,
                    verb: str = action_verb,
                ) -> None:
                    progress.processed = done_n
                    progress.total = tot
                    progress.current_item = relpath
                    progress.message = f"{verb}… {done_n}\u202f/\u202f{tot}"

                res = delete_assets(
                    worker_conn,
                    batch_ids,
                    thumbs_dir,
                    photos_root=photos_root,
                    physical=batch_physical,
                    trash_fn=trash_fn,
                    on_progress=_cb,
                    cancel_check=progress.cancel_event.is_set,
                )

                total_deleted += res.assets_deleted
                total_trashed += res.files_trashed
                total_failed += res.failed_assets
                if not batch_physical and res.assets_deleted:
                    untrashed_assets += res.assets_deleted
                    untrashed_relpaths.extend(res.untrashed_relpaths)
                    untrashed_sidecars.extend(res.untrashed_sidecars)
                all_errors.extend(res.errors)

                # Return failed or cancelled surviving assets back to the staging queue.
                if res.failed_assets or res.cancelled:
                    _requeue_surviving_assets(worker_conn, batch_ids)

                requeue_after_cancel: list[int] = []
                with lock:
                    inflight.difference_update(batch_ids)
                    active_batch_ids = []
                    if res.cancelled:
                        while pending:
                            rem_ids, _ = pending.popleft()
                            requeue_after_cancel.extend(rem_ids)
                            inflight.difference_update(rem_ids)
                        _finalize_unlocked()
                        cancelled_now = True
                    else:
                        cancelled_now = False
                        progress.diagnostics = {
                            **progress.diagnostics,
                            "waiting_batches": len(pending),
                            "waiting_assets": sum(len(b[0]) for b in pending),
                        }
                if requeue_after_cancel:
                    _requeue_surviving_assets(worker_conn, requeue_after_cancel)
                if cancelled_now:
                    break
        except Exception as exc:  # noqa: BLE001
            _log.exception("Deletion job failed")
            if active_batch_ids:
                with contextlib.suppress(Exception):
                    _requeue_surviving_assets(worker_conn, active_batch_ids)
            with lock:
                inflight.difference_update(active_batch_ids)
                while pending:
                    rem_ids, _ = pending.popleft()
                    with contextlib.suppress(Exception):
                        _requeue_surviving_assets(worker_conn, rem_ids)
                    inflight.difference_update(rem_ids)
                progress.error = str(exc)
                progress.message = f"Error: {exc}"
                progress.current_item = ""
                progress.running = False
                progress.done = True
        finally:
            worker_conn.close()
            _invalidate_clip_caches(request.app.state)
            invalidate_search_indexes(request.app.state)

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-delete").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/delete/trash-last")
def trash_last_deleted_files(request: Request) -> JSONResponse:
    """Move files from the most recent DB-only deletion run to Recycle Bin / Trash."""
    _require_db(request)
    photos_root = _require_photos_root(request)
    jobs = _get_jobs(request.app)
    lock, pending, inflight = _get_delete_runner_state(request.app)

    with lock:
        existing = jobs.get("delete")
        if existing is not None and existing.running:
            raise HTTPException(
                status_code=409,
                detail="A deletion job is already running.",
            )
        pending_disk = getattr(request.app.state, "delete_pending_disk", None)
        if not pending_disk or not (pending_disk.get("relpaths") or pending_disk.get("sidecars")):
            raise HTTPException(
                status_code=400,
                detail="No recently deleted database-only photos available to remove from disk.",
            )
        relpaths = list(pending_disk.get("relpaths", []))
        sidecars = list(pending_disk.get("sidecars", []))
        asset_count = int(pending_disk.get("asset_count", len(relpaths) or len(sidecars)))
        request.app.state.delete_pending_disk = None
        progress = JobProgress(
            job_type="delete",
            running=True,
            message=f"Moving files for {asset_count} photo(s) to Recycle Bin / Trash…",
        )
        jobs["delete"] = progress

    trash_fn = getattr(request.app.state, "delete_trash_fn", None)

    def _worker() -> None:
        from takeout_rater.api.search import invalidate_search_indexes
        from takeout_rater.indexing.prune import delete_assets, trash_relpaths

        worker_conn = _open_worker_conn(request.app)
        thumbs_dir = _configured_thumbs_dir(request.app)
        try:
            progress.processed = 0
            progress.total = len(relpaths) + len(sidecars)
            progress.phase_started_at = time.time()

            def _cb(done_n: int, tot: int, relpath: str) -> None:
                progress.processed = done_n
                progress.total = tot
                progress.current_item = relpath
                progress.message = (
                    f"Moving files to Recycle Bin / Trash… {done_n}\u202f/\u202f{tot}"
                )

            res = trash_relpaths(
                worker_conn,
                relpaths,
                sidecars,
                photos_root=photos_root,
                trash_fn=trash_fn,
                on_progress=_cb,
                cancel_check=progress.cancel_event.is_set,
            )

            total_deleted = 0
            total_trashed = res.files_trashed
            total_failed = res.failed_files
            all_errors = list(res.errors)
            untrashed_relpaths = list(res.remaining_relpaths)
            untrashed_sidecars = list(res.remaining_sidecars)
            untrashed_assets = len(untrashed_relpaths) or len(untrashed_sidecars)

            # Drain any normal deletion batches queued while disk trashing was running.
            extra_batches = 0
            while True:
                requeue_on_cancel: list[int] = []
                next_batch: tuple[list[int], bool] | None = None
                with lock:
                    if progress.cancel_event.is_set():
                        while pending:
                            rem_ids, _ = pending.popleft()
                            requeue_on_cancel.extend(rem_ids)
                            inflight.difference_update(rem_ids)
                    elif pending:
                        next_batch = pending.popleft()
                        progress.diagnostics = {
                            **progress.diagnostics,
                            "waiting_batches": len(pending),
                            "waiting_assets": sum(len(b[0]) for b in pending),
                        }
                    if next_batch is None:
                        parts: list[str] = []
                        if total_deleted:
                            parts.append(f"Deleted {total_deleted} photo(s) from database")
                        if total_trashed or not total_deleted:
                            parts.append(
                                f"Moved {total_trashed} file(s) to Recycle Bin / Trash"
                                if not parts
                                else f"moved {total_trashed} file(s) to Recycle Bin / Trash"
                            )
                        if total_failed:
                            parts.append(f"{total_failed} failed")
                        prefix = (
                            "Deletion cancelled"
                            if (res.cancelled or progress.cancel_event.is_set())
                            else "Deletion complete"
                        )
                        progress.message = f"{prefix} — {'; '.join(parts)}."
                        can_retry_disk = bool(untrashed_relpaths or untrashed_sidecars)
                        if can_retry_disk:
                            request.app.state.delete_pending_disk = {
                                "relpaths": list(dict.fromkeys(untrashed_relpaths)),
                                "sidecars": list(dict.fromkeys(untrashed_sidecars)),
                                "asset_count": untrashed_assets
                                or len(untrashed_relpaths)
                                or len(untrashed_sidecars),
                            }
                        else:
                            request.app.state.delete_pending_disk = None
                        progress.diagnostics = {
                            "assets_deleted": total_deleted,
                            "files_trashed": total_trashed,
                            "failed_assets": total_failed,
                            "batches_run": extra_batches,
                            "waiting_batches": 0,
                            "waiting_assets": 0,
                            "can_delete_from_disk": can_retry_disk,
                            "untrashed_assets": untrashed_assets if can_retry_disk else 0,
                            **({"errors": all_errors[:20]} if all_errors else {}),
                        }
                        progress.current_item = ""
                        progress.running = False
                        progress.done = True
                if requeue_on_cancel:
                    _requeue_surviving_assets(worker_conn, requeue_on_cancel)
                if next_batch is None:
                    break

                batch_ids, batch_physical = next_batch
                extra_batches += 1
                action_verb = "Trashing & deleting" if batch_physical else "Deleting from database"
                progress.processed = 0
                progress.total = len(batch_ids)
                progress.phase_started_at = time.time()

                def _bcb(
                    done_n: int,
                    tot: int,
                    rp: str,
                    verb: str = action_verb,
                ) -> None:
                    progress.processed = done_n
                    progress.total = tot
                    progress.current_item = rp
                    progress.message = f"{verb}… {done_n}\u202f/\u202f{tot}"

                bres = delete_assets(
                    worker_conn,
                    batch_ids,
                    thumbs_dir,
                    photos_root=photos_root,
                    physical=batch_physical,
                    trash_fn=trash_fn,
                    on_progress=_bcb,
                    cancel_check=progress.cancel_event.is_set,
                )
                total_deleted += bres.assets_deleted
                total_trashed += bres.files_trashed
                total_failed += bres.failed_assets
                all_errors.extend(bres.errors)
                if not batch_physical and bres.assets_deleted:
                    untrashed_assets += bres.assets_deleted
                    untrashed_relpaths.extend(bres.untrashed_relpaths)
                    untrashed_sidecars.extend(bres.untrashed_sidecars)
                if bres.failed_assets or bres.cancelled:
                    _requeue_surviving_assets(worker_conn, batch_ids)
                with lock:
                    inflight.difference_update(batch_ids)
        except Exception as exc:  # noqa: BLE001
            _log.exception("Disk deletion job failed")
            with lock:
                request.app.state.delete_pending_disk = {
                    "relpaths": relpaths,
                    "sidecars": sidecars,
                    "asset_count": asset_count,
                }
                while pending:
                    rem_ids, _ = pending.popleft()
                    with contextlib.suppress(Exception):
                        _requeue_surviving_assets(worker_conn, rem_ids)
                    inflight.difference_update(rem_ids)
                progress.error = str(exc)
                progress.message = f"Error: {exc}"
                progress.current_item = ""
                progress.running = False
                progress.done = True
        finally:
            worker_conn.close()
            _invalidate_clip_caches(request.app.state)
            invalidate_search_indexes(request.app.state)

    threading.Thread(target=_worker, daemon=True, name="takeout-rater-delete-disk").start()
    return JSONResponse({"status": "started"})


@router.post("/api/jobs/delete/cancel")
def cancel_delete_job(request: Request) -> JSONResponse:
    """Request cancellation of a running deletion job."""
    p = _get_jobs(request.app).get("delete")
    if p is None or not p.running:
        raise HTTPException(status_code=404, detail="No deletion job is running.")
    p.cancel_event.set()
    return JSONResponse({"status": "cancelling"})


@router.post("/api/jobs/delete/dismiss")
def dismiss_delete_job(request: Request) -> JSONResponse:
    """Dismiss the completed deletion job summary banner and re-open the queue."""
    jobs = _get_jobs(request.app)
    lock, _pending, _inflight = _get_delete_runner_state(request.app)
    with lock:
        p = jobs.get("delete")
        if p is not None and p.running:
            raise HTTPException(
                status_code=409,
                detail="Cannot dismiss while the deletion job is still running.",
            )
        jobs.pop("delete", None)
        request.app.state.delete_pending_disk = None
    return JSONResponse({"status": "dismissed"})
