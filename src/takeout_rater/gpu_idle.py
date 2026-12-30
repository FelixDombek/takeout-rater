"""Free GPU memory while the server is idle.

Model loaders call :func:`mark_used` whenever they hand out a model.  After
:func:`idle_timeout_seconds` without use, :func:`release_if_idle` asks each
loaded model module to give up its GPU memory: PyTorch models move to system
RAM (the next loader call moves them back) and TensorRT sessions are dropped.

A release never overlaps work that might hold a model: it waits until no
background job is running and no HTTP request is in flight, and requests that
arrive during a release are held back until it has finished.  It never waits
for a model that is still loading; that one is tried again later.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import sys
import threading
import time
from typing import Any

_log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 600.0
#: Modules that cache GPU models and provide ``release_gpu_memory()``.
_MODEL_MODULES = (
    "takeout_rater.scoring.scorers.clip_backbone",
    "takeout_rater.scoring.scorers.siglip2_backbone",
    "takeout_rater.tagging.wd_tagger",
)

_state_lock = threading.Lock()
_last_use = 0.0
_used_since_release = False
_requests_in_flight = 0
_releasing = False


def idle_timeout_seconds() -> float:
    """Return the idle time before a release; ``0`` or less disables it.

    Set with ``TAKEOUT_RATER_GPU_IDLE_SECONDS``, default 10 minutes.
    """
    raw = os.environ.get("TAKEOUT_RATER_GPU_IDLE_SECONDS", "").strip()
    try:
        return float(raw) if raw else _DEFAULT_TIMEOUT_SECONDS
    except ValueError:
        return _DEFAULT_TIMEOUT_SECONDS


def mark_used() -> None:
    """Record that a GPU model is being used now."""
    global _last_use, _used_since_release  # noqa: PLW0603
    _last_use = time.monotonic()
    _used_since_release = True


def release_if_idle(app: Any, timeout: float) -> bool:
    """Release GPU memory if nothing has used it for *timeout* seconds.

    Returns ``True`` when a release ran.
    """
    global _releasing, _used_since_release  # noqa: PLW0603
    from takeout_rater.api.jobs import running_job_types

    with _state_lock:
        # Includes cancelled jobs from a previous library that have not stopped yet.
        if running_job_types(app):
            # Start counting only once the job has finished.
            if _used_since_release:
                mark_used()
            return False
        if not _used_since_release or _requests_in_flight or time.monotonic() - _last_use < timeout:
            return False
        _releasing = True
    released_all = False
    try:
        released_all = _release_models()
    finally:
        with _state_lock:
            # Try again later for anything that was busy.
            _used_since_release = not released_all
            _releasing = False
    return True


def _release_models() -> bool:
    """Release every loaded model; ``False`` if one was busy loading."""
    released_all = True
    for name in _MODEL_MODULES:
        # A module that was never imported holds no model.
        module = sys.modules.get(name)
        if module is None:
            continue
        try:
            released_all = module.release_gpu_memory() and released_all
        except Exception:  # noqa: BLE001
            _log.warning("Could not release GPU memory held by %s", name, exc_info=True)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if released_all:
        _log.info("Released GPU memory after being idle")
    return released_all


def start_watcher(app: Any) -> threading.Event | None:
    """Check for idleness in the background until the returned event is set."""
    timeout = idle_timeout_seconds()
    if timeout <= 0:
        return None
    stop = threading.Event()

    def _watch() -> None:
        while not stop.wait(min(30.0, timeout / 4)):
            release_if_idle(app, timeout)

    threading.Thread(target=_watch, daemon=True, name="takeout-rater-gpu-idle").start()
    return stop


class RequestTracker:
    """ASGI middleware that keeps requests and GPU releases from overlapping."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Count the request as in flight while the wrapped app handles it."""
        global _requests_in_flight  # noqa: PLW0603
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        while True:
            with _state_lock:
                if not _releasing:
                    _requests_in_flight += 1
                    break
            await asyncio.sleep(0.05)
        try:
            await self.app(scope, receive, send)
        finally:
            with _state_lock:
                _requests_in_flight -= 1
