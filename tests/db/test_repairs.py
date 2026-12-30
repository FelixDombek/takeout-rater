"""Tests for one-time data repairs and the background recompute they trigger."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from takeout_rater.api import jobs, repairs
from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    bulk_upsert_image_embeddings,
    upsert_asset,
    upsert_asset_scores,
)
from takeout_rater.db.repairs import SIGLIP2_TRT_BATCH, pending_repair
from takeout_rater.embeddings import search_backbones

_KEY = search_backbones.SIGLIP2_MODEL_KEY


def _unrepaired_library(tmp_path: Path) -> None:
    """Create a library that holds data but has never been repaired."""
    conn = open_library_db(tmp_path)
    aid = upsert_asset(
        conn,
        {
            "relpath": "a.jpg",
            "filename": "a.jpg",
            "ext": ".jpg",
            "size_bytes": 1,
            "sha256": "1" * 64,
            "indexed_at": 1,
        },
    )
    bulk_upsert_image_embeddings(conn, _KEY, [(aid, b"\x00" * 8)])
    bulk_upsert_image_embeddings(conn, "other-model", [(aid, b"\x00" * 8)])
    upsert_asset_scores(conn, "clip_iqa", "siglip2_so400m", [(aid, "quality", 0.5)])
    upsert_asset_scores(conn, "clip_iqa", "vit_l14_openai", [(aid, "quality", 0.5)])
    conn.execute("DROP TABLE data_repairs")
    conn.commit()
    conn.close()


def _rows(conn: Any, sql: str) -> list[str]:
    return sorted(r[0] for r in conn.execute(sql))


def test_siglip2_repair_runs_once_and_keeps_other_data(tmp_path: Path) -> None:
    _unrepaired_library(tmp_path)

    conn = open_library_db(tmp_path)
    assert _rows(conn, "SELECT model_key FROM image_embeddings") == ["other-model"]
    assert _rows(conn, "SELECT variant_id FROM asset_scores") == ["vit_l14_openai"]
    assert pending_repair(conn, SIGLIP2_TRT_BATCH) == {
        "embeddings": True,
        "scores": [["clip_iqa", "siglip2_so400m"]],
    }
    bulk_upsert_image_embeddings(conn, _KEY, [(1, b"\x00" * 8)])
    conn.commit()
    conn.close()

    conn = open_library_db(tmp_path)
    assert _KEY in _rows(conn, "SELECT model_key FROM image_embeddings")
    conn.close()


def test_new_library_has_nothing_to_recompute(tmp_path: Path) -> None:
    conn = open_library_db(tmp_path)
    assert pending_repair(conn, SIGLIP2_TRT_BATCH) is None
    conn.close()


@pytest.mark.parametrize("fail", [False, True])
def test_recompute_runs_jobs_in_order_and_resumes_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    _unrepaired_library(tmp_path)
    conn = open_library_db(tmp_path)
    app: Any = SimpleNamespace(
        state=SimpleNamespace(db_conn=conn, db_root=tmp_path, photos_root=tmp_path, jobs={})
    )
    started: list[str] = []

    def _fake_start(name: str) -> Any:
        def start(request: Any, body: Any) -> None:
            started.append(name)
            progress = jobs.JobProgress(job_type=name, running=False)
            progress.error = "boom" if fail else None
            request.app.state.jobs[name] = progress

        return start

    monkeypatch.setattr(jobs, "start_embed_job", _fake_start("embed"))
    monkeypatch.setattr(jobs, "start_score_job", _fake_start("score"))
    monkeypatch.setattr(jobs, "_open_worker_conn", lambda _app: open_library_db(tmp_path))
    monkeypatch.setitem(
        search_backbones.BACKBONES,
        _KEY,
        replace(search_backbones.BACKBONES[_KEY], available=lambda: True),
    )

    thread = repairs.start_pending_repairs(app)
    assert thread is not None
    thread.join(timeout=10)

    assert started == (["embed"] if fail else ["embed", "score"])
    assert (pending_repair(conn, SIGLIP2_TRT_BATCH) is not None) is fail
    conn.close()
