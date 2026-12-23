"""Tests for the embedding-map progress and remaining-time estimates."""

from __future__ import annotations

from pathlib import Path

import pytest

from takeout_rater.clustering.embedding_map_progress import (
    CLUSTER_ONLY,
    FULL_BUILD,
    BuildCancelled,
    BuildProgress,
    load_timings,
    save_timings,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _run(clock: _Clock, seconds: dict[str, float], **kwargs) -> BuildProgress:
    """Run a build whose steps take *seconds* and return its finished progress."""
    progress = BuildProgress(clock=clock, **kwargs)
    for stage, duration in seconds.items():
        progress.begin(stage)
        clock.now += duration
    return progress


_SECONDS = {
    "load": 10.0,
    "reduce": 5.0,
    "neighbors": 40.0,
    "layout": 200.0,
    "cluster": 2.0,
    "finalize": 1.0,
}


def test_second_build_uses_measured_durations() -> None:
    clock = _Clock()
    timings = _run(clock, _SECONDS, n=100_000).finish()

    progress = BuildProgress(n=100_000, timings=timings, clock=clock)
    progress.begin("load")
    assert progress.snapshot()["eta_seconds"] == pytest.approx(258.0)
    clock.now += 10
    progress.begin("reduce")
    clock.now += 5
    progress.begin("neighbors")
    clock.now += 20  # the estimate counts down inside a step that reports nothing
    assert progress.snapshot()["eta_seconds"] == pytest.approx(223.0)


def test_measured_durations_scale_with_library_size() -> None:
    clock = _Clock()
    timings = _run(clock, _SECONDS, n=50_000).finish()
    progress = BuildProgress(n=100_000, timings=timings, clock=clock)
    progress.begin("load")
    assert progress.snapshot()["eta_seconds"] == pytest.approx(516.0)


def test_timings_of_a_much_smaller_library_are_ignored() -> None:
    clock = _Clock()
    tiny = _run(clock, _SECONDS, n=100).finish()
    etas = []
    for timings in (tiny, None):
        progress = BuildProgress(n=100_000, timings=timings, clock=clock)
        progress.begin("load")
        etas.append(progress.snapshot()["eta_seconds"])
    assert etas[0] == etas[1]


def test_epoch_rate_replaces_prediction() -> None:
    clock = _Clock()
    progress = BuildProgress(("layout",), n=100_000, clock=clock)
    progress.begin("layout")
    clock.now += 60  # compiling: must not count towards the rate
    for done in range(1, 51):
        progress.epoch(done, 200)
        clock.now += 2
    # The 51st epoch is due right now, and 149 more follow it.
    assert progress.snapshot()["eta_seconds"] == pytest.approx(150 * 2 - 2)
    assert "50 / 200" in str(progress.snapshot()["message"])


def test_overrunning_step_keeps_time_left_and_bar_never_moves_back() -> None:
    clock = _Clock()
    progress = BuildProgress(CLUSTER_ONLY, n=100_000, clock=clock)
    progress.begin("cluster")
    fractions = []
    for _ in range(20):
        clock.now += 30
        snap = progress.snapshot()
        assert snap["eta_seconds"] > 1
        fractions.append(snap["fraction"])
    assert fractions == sorted(fractions)
    assert fractions[-1] < 1


def test_clustering_methods_are_timed_separately() -> None:
    clock = _Clock()
    timings = _run(clock, {"cluster": 90.0}, n=1000, clustering_method="hdbscan").finish()
    assert set(timings) == {"cluster:hdbscan"}


def test_cancel_is_raised_at_steps_and_epochs() -> None:
    cancelled = False
    progress = BuildProgress(FULL_BUILD, should_cancel=lambda: cancelled)
    progress.begin("layout")
    cancelled = True
    with pytest.raises(BuildCancelled):
        progress.epoch(1, 200)
    with pytest.raises(BuildCancelled):
        progress.begin("cluster")


def test_timings_round_trip_and_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "timings.json"
    assert load_timings(path) == {}
    timings = {"layout": {"n": 100.0, "seconds": 3.0}}
    save_timings(path, timings)
    assert load_timings(path) == timings
    for bad in ("not json", "[]", '{"layout": 3}'):
        path.write_text(bad, encoding="utf-8")
        assert load_timings(path) == {}
