"""Recompute, in the background, what a data repair removed.

The work runs through the ordinary embed and score jobs, so it shows up on the
Jobs page and can be cancelled there.  Anything not finished stays recorded in
the library and is resumed the next time the library is opened.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI

from takeout_rater.db.repairs import SIGLIP2_TRT_BATCH, finish_repair, pending_repair

_log = logging.getLogger(__name__)

#: Jobs that compute embeddings or scores, or need the GPU for long.
_BUSY_JOBS = ("index", "rescan", "embed", "score")
_POLL_SECONDS = 2.0


def start_pending_repairs(app: FastAPI) -> threading.Thread | None:
    """Start recomputing removed data for the library *app* has open, if any.

    Returns the worker thread, or ``None`` when there is nothing to do.
    """
    conn = app.state.db_conn
    if conn is None or app.state.photos_root is None:
        return None
    pending = pending_repair(conn, SIGLIP2_TRT_BATCH)
    if pending is None:
        return None
    thread = threading.Thread(
        target=_recompute_siglip2,
        args=(app, app.state.db_root, pending),
        daemon=True,
        name="takeout-rater-repair",
    )
    thread.start()
    return thread


def _wait_until_idle(app: FastAPI) -> None:
    while True:
        jobs = app.state.jobs
        if not any(name in jobs and jobs[name].running for name in _BUSY_JOBS):
            return
        time.sleep(_POLL_SECONDS)


def _run_job(app: FastAPI, name: str, start: Any, body: Any) -> bool:
    """Start one job once the others are done; return whether it succeeded."""
    _wait_until_idle(app)
    start(request=SimpleNamespace(app=app), body=body)
    progress = app.state.jobs[name]
    _wait_until_idle(app)
    return progress.error is None and not progress.cancel_event.is_set()


def _recompute_siglip2(app: FastAPI, db_root: Any, pending: dict[str, Any]) -> None:
    from takeout_rater.api import jobs
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY, get_backbone

    try:
        if not get_backbone(SIGLIP2_MODEL_KEY).available():
            return
        _log.warning("Recomputing SigLIP 2 data removed by the TensorRT batch repair")
        steps: list[tuple[str, Any, Any]] = []
        if pending["embeddings"]:
            body: Any = jobs._EmbedStartBody(model=SIGLIP2_MODEL_KEY)
            steps.append(("embed", jobs.start_embed_job, body))
        for scorer_id, variant_id in pending["scores"]:
            body = jobs._ScoreStartBody(scorer_id=scorer_id, variant_id=variant_id)
            steps.append(("score", jobs.start_score_job, body))

        for name, start, body in steps:
            # The user may have switched libraries while we were waiting.
            if app.state.db_root != db_root or not _run_job(app, name, start, body):
                return
        if app.state.db_root == db_root:
            conn = jobs._open_worker_conn(app)
            try:
                finish_repair(conn, SIGLIP2_TRT_BATCH)
            finally:
                conn.close()
    except Exception:  # noqa: BLE001
        _log.warning("Recomputing SigLIP 2 data failed; retrying next time", exc_info=True)
