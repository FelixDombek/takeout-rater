"""Tests for releasing GPU memory while the server is idle."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from takeout_rater import gpu_idle
from takeout_rater.scoring.scorers import clip_backbone, siglip2_backbone
from takeout_rater.tagging import wd_tagger


@pytest.fixture()
def released(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Reset the idle state and record releases instead of performing them."""
    calls: list[bool] = []
    monkeypatch.setattr(gpu_idle, "_release_models", lambda: calls.append(True) or True)
    monkeypatch.setattr(gpu_idle, "_used_since_release", False)
    monkeypatch.setattr(gpu_idle, "_requests_in_flight", 0)
    return calls


def _app(**running: bool) -> SimpleNamespace:
    jobs = {name: SimpleNamespace(job_type=name, running=value) for name, value in running.items()}
    return SimpleNamespace(state=SimpleNamespace(jobs=jobs))


def test_releases_once_after_the_idle_time(released: list[bool]) -> None:
    app = _app()
    assert not gpu_idle.release_if_idle(app, 0)  # nothing was loaded

    gpu_idle.mark_used()
    assert not gpu_idle.release_if_idle(app, 3600)
    assert gpu_idle.release_if_idle(app, 0)
    assert not gpu_idle.release_if_idle(app, 0)
    assert released == [True]


def test_jobs_and_requests_block_a_release(
    released: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu_idle.mark_used()
    assert not gpu_idle.release_if_idle(_app(score=True), 0)

    monkeypatch.setattr(gpu_idle, "_requests_in_flight", 1)
    assert not gpu_idle.release_if_idle(_app(score=False), 0)
    assert released == []


def test_idle_time_starts_when_the_job_ends(
    released: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu_idle.mark_used()
    monkeypatch.setattr(gpu_idle, "_last_use", gpu_idle._last_use - 7200)
    gpu_idle.release_if_idle(_app(score=True), 3600)

    assert not gpu_idle.release_if_idle(_app(score=False), 3600)
    assert released == []


@pytest.mark.parametrize(
    ("raw", "expected"), [("", 600.0), ("30", 30.0), ("0", 0.0), ("soon", 600.0)]
)
def test_idle_timeout_setting(monkeypatch: pytest.MonkeyPatch, raw: str, expected: float) -> None:
    monkeypatch.setenv("TAKEOUT_RATER_GPU_IDLE_SECONDS", raw)
    assert gpu_idle.idle_timeout_seconds() == expected


def test_released_clip_model_returns_to_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MagicMock()
    device = SimpleNamespace(type="cuda")
    monkeypatch.setattr(clip_backbone, "_clip_model", model)
    monkeypatch.setattr(clip_backbone, "_device", device)
    monkeypatch.setattr(clip_backbone, "_offloaded", False)

    clip_backbone.release_gpu_memory()
    model.cpu.assert_called_once()
    assert clip_backbone.get_clip_model()[0] is model
    model.to.assert_called_once_with(device)


def test_released_siglip2_model_returns_to_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MagicMock()
    device = SimpleNamespace(type="cuda")
    sessions = {(8, True): (MagicMock(), MagicMock())}
    monkeypatch.setattr(siglip2_backbone, "_model", model)
    monkeypatch.setattr(siglip2_backbone, "_device", device)
    monkeypatch.setattr(siglip2_backbone, "_model_fp16", True)
    monkeypatch.setattr(siglip2_backbone, "_offloaded", False)
    monkeypatch.setattr(siglip2_backbone, "_trt_sessions", sessions)

    siglip2_backbone.release_gpu_memory()
    model.cpu.assert_called_once()
    assert not sessions
    assert siglip2_backbone.get_siglip2_model(fp16=True)[0] is model
    model.to.assert_called_once_with(device)


def test_released_tagger_returns_to_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MagicMock()
    device = SimpleNamespace(type="cuda")
    monkeypatch.setattr(wd_tagger, "_CACHED_BUNDLE", (model, device, []))
    monkeypatch.setattr(wd_tagger, "_OFFLOADED", False)

    wd_tagger.release_gpu_memory()
    model.cpu.assert_called_once()
    assert wd_tagger._get_wd_model()[0] is model
    model.to.assert_called_once_with(device)


def test_detached_job_blocks_a_release(released: list[bool]) -> None:
    app = _app()
    app.state.detached_jobs = [SimpleNamespace(job_type="embed", running=True)]
    gpu_idle.mark_used()
    assert not gpu_idle.release_if_idle(app, 0)
    assert released == []


def test_model_being_loaded_is_skipped_and_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MagicMock()
    monkeypatch.setattr(clip_backbone, "_clip_model", model)
    monkeypatch.setattr(clip_backbone, "_device", SimpleNamespace(type="cuda"))
    monkeypatch.setattr(clip_backbone, "_offloaded", False)
    monkeypatch.setattr(gpu_idle, "_used_since_release", False)
    monkeypatch.setattr(gpu_idle, "_requests_in_flight", 0)
    monkeypatch.setattr(gpu_idle, "_MODEL_MODULES", (clip_backbone.__name__,))
    gpu_idle.mark_used()

    with clip_backbone._lock:  # a loader holds this while it downloads
        gpu_idle.release_if_idle(_app(), 0)
    model.cpu.assert_not_called()

    assert gpu_idle.release_if_idle(_app(), 0)
    model.cpu.assert_called_once()
