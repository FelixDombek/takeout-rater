"""Progress and remaining-time estimates for the 3-D embedding map build.

The build is a handful of steps with very different costs, and most of them
(nearest neighbours, HDBSCAN) are single library calls that report nothing
while they run.  A fixed percentage per step is therefore a poor guide.
:class:`BuildProgress` instead predicts each step's duration from the number
of photos, corrects that prediction with the durations measured in the
previous build (see :func:`load_timings`), and switches to the measured epoch
rate as soon as UMAP's layout loop is running.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

_log = logging.getLogger(__name__)

STAGE_LOAD = "load"
STAGE_REDUCE = "reduce"
STAGE_NEIGHBORS = "neighbors"
STAGE_LAYOUT = "layout"
STAGE_CLUSTER = "cluster"
STAGE_FINALIZE = "finalize"

FULL_BUILD = (
    STAGE_LOAD,
    STAGE_REDUCE,
    STAGE_NEIGHBORS,
    STAGE_LAYOUT,
    STAGE_CLUSTER,
    STAGE_FINALIZE,
)
CLUSTER_ONLY = (STAGE_CLUSTER, STAGE_FINALIZE)

_LABELS = {
    STAGE_LOAD: "Loading embeddings…",
    STAGE_REDUCE: "Reducing dimensions (PCA)…",
    STAGE_NEIGHBORS: "Finding similar photos…",
    STAGE_LAYOUT: "Arranging photos in 3-D…",
    STAGE_CLUSTER: "Clustering…",
    STAGE_FINALIZE: "Finalizing…",
}

#: Reference size for the default costs below.
_REF_N = 100_000
#: Step -> (seconds for ``_REF_N`` photos, growth exponent).  Measured on a
#: 4-core machine; only used until a build has been timed on this one.
_COSTS = {
    STAGE_LOAD: (5.0, 1.0),
    STAGE_REDUCE: (4.0, 1.0),
    STAGE_NEIGHBORS: (20.0, 1.0),
    STAGE_LAYOUT: (55.0, 1.0),
    "cluster:kmeans": (1.0, 1.0),
    "cluster:hdbscan": (180.0, 2.2),
    STAGE_FINALIZE: (1.0, 1.0),
}
#: UMAP runs 500 epochs up to this many samples and 200 above it.
_UMAP_SMALL_N = 10_000
#: A measured duration says little about a library of a very different size.
_MAX_SIZE_RATIO = 4.0
#: Epochs to see before the measured rate replaces the prediction.  The first
#: one is never counted: it can include just-in-time compilation.
_MIN_EPOCHS = 4

Timings = dict[str, dict[str, float]]


class BuildCancelled(Exception):
    """Raised inside the build when the user cancels it."""


def _work(key: str, n: int) -> float:
    """Return the size of step *key* for *n* photos, relative to ``_REF_N``."""
    work = (max(n, 1) / _REF_N) ** _COSTS[key][1]
    if key == STAGE_LAYOUT and n <= _UMAP_SMALL_N:
        work *= 500 / 200
    return work


def load_timings(path: Path) -> Timings:
    """Read the step durations of the previous build, or ``{}`` if unusable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {
            key: {"n": float(raw[key]["n"]), "seconds": float(raw[key]["seconds"])}
            for key in _COSTS
            if key in raw
        }
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _log.warning("Ignoring unreadable embedding-map timings %s: %s", path, exc)
        return {}


def save_timings(path: Path, timings: Timings) -> None:
    """Store step durations for the next build.  Failure only costs accuracy."""
    try:
        path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    except OSError as exc:
        _log.warning("Could not save embedding-map timings to %s: %s", path, exc)


class BuildProgress:
    """Tracks one map build; written by the worker, read by request threads.

    Args:
        stages: The steps this build will run, in order.
        n: Number of photos.
        clustering_method: ``"kmeans"`` or ``"hdbscan"``.
        timings: Durations from earlier builds (see :func:`load_timings`).
        should_cancel: Checked between steps and epochs.
        clock: Monotonic time source (replaced in tests).
    """

    def __init__(
        self,
        stages: Iterable[str] = FULL_BUILD,
        n: int = 0,
        clustering_method: str = "kmeans",
        timings: Timings | None = None,
        should_cancel: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stages = tuple(stages)
        self._n = n
        self._method = clustering_method
        self._timings: Timings = dict(timings or {})
        self._should_cancel = should_cancel
        self._clock = clock
        self._lock = threading.Lock()
        self._started = clock()
        self._stage: str | None = None
        self._stage_started = self._started
        self._epoch = 0
        self._n_epochs = 0
        self._first_epoch_at = 0.0
        self._last_epoch_at = 0.0
        self._fraction = 0.0

    def _key(self, stage: str) -> str:
        return f"{STAGE_CLUSTER}:{self._method}" if stage == STAGE_CLUSTER else stage

    def _predict(self, stage: str) -> float:
        key = self._key(stage)
        past = self._timings.get(key)
        if past and past["n"] > 0 and self._n > 0:
            ratio = self._n / past["n"]
            if 1 / _MAX_SIZE_RATIO <= ratio <= _MAX_SIZE_RATIO:
                return past["seconds"] * _work(key, self._n) / _work(key, int(past["n"]))
        return _COSTS[key][0] * _work(key, self._n)

    def _check_cancel(self) -> None:
        if self._should_cancel is not None and self._should_cancel():
            raise BuildCancelled

    def _record(self, now: float) -> None:
        if self._stage is not None:
            self._timings[self._key(self._stage)] = {
                "n": self._n,
                "seconds": round(now - self._stage_started, 3),
            }

    def begin(self, stage: str) -> None:
        """Mark the previous step as finished and *stage* as running."""
        self._check_cancel()
        with self._lock:
            now = self._clock()
            self._record(now)
            self._stage = stage
            self._stage_started = now

    def epoch(self, done: int, total: int) -> None:
        """Report that *done* of *total* UMAP layout epochs have finished."""
        self._check_cancel()
        with self._lock:
            now = self._clock()
            if done <= 1:
                self._first_epoch_at = now
            self._last_epoch_at = now
            self._epoch = done
            self._n_epochs = total

    def finish(self) -> Timings:
        """Mark the last step as finished and return all known durations."""
        with self._lock:
            self._record(self._clock())
            self._stage = None
            return dict(self._timings)

    def _stage_remaining(self, now: float) -> float:
        elapsed = now - self._stage_started
        if self._stage == STAGE_LAYOUT and self._epoch > _MIN_EPOCHS:
            per_epoch = (self._last_epoch_at - self._first_epoch_at) / (self._epoch - 1)
            since_last = now - self._last_epoch_at
            return max(0.0, per_epoch * (self._n_epochs - self._epoch) - since_last)
        # A step that outlasts its prediction has no known end.  Assume it needs
        # a bit more in proportion, rather than claiming that it is about done.
        return max(self._predict(self._stage or "") - elapsed, 0.15 * elapsed)

    def snapshot(self) -> dict[str, object]:
        """Return message, fraction, elapsed and estimated remaining seconds."""
        with self._lock:
            now = self._clock()
            elapsed = now - self._started
            if self._stage is None:
                return {
                    "message": "Starting…",
                    "fraction": 0.0,
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": None,
                }
            position = self._stages.index(self._stage)
            remaining = self._stage_remaining(now) + sum(
                self._predict(stage) for stage in self._stages[position + 1 :]
            )
            # A longer estimate must not move the bar backwards.
            total = elapsed + remaining
            self._fraction = max(self._fraction, elapsed / total if total > 0 else 0.0)
            message = _LABELS[self._stage]
            if self._stage == STAGE_LAYOUT and self._n_epochs:
                message = f"{message} {self._epoch} / {self._n_epochs}"
            return {
                "message": f"Step {position + 1} of {len(self._stages)}: {message}",
                "fraction": round(self._fraction, 4),
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(remaining, 1),
            }
