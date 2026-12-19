"""Scoring pipeline: runs a scorer over indexed assets and writes results to the DB.

Usage example::

    from takeout_rater.scoring.scorers.simple import SimpleScorer

    scorer = SimpleScorer.create(variant_id="blur")
    run_scorer(conn, scorer, thumbs_dir)

The function iterates over assets in configurable batches, calls
``scorer.score_batch()``, and writes each result directly to
``asset_scores`` via ``INSERT OR REPLACE``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path

from takeout_rater.db.queries import (
    list_asset_ids_without_score,
    upsert_asset_scores,
)
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.scoring.scorers.base import BaseScorer, LibraryScorer

_logger = logging.getLogger(__name__)

#: Default number of assets handed to one ``score_batch()`` call.  Scorers split
#: this into their own GPU-sized chunks and decode chunk N+1 while chunk N runs
#: on the GPU (see ``_run_pipelined_batches``); that overlap only happens when a
#: call spans several chunks, so this is deliberately much larger than the
#: per-model batch sizes.  It also sets how often progress is reported and
#: scores are committed.
DEFAULT_SCORE_BATCH_SIZE = 256


def _score_batch_with_context(
    scorer: BaseScorer,
    paths: list[Path],
    scorer_id: str,
    variant_id: str,
) -> list[dict[str, float]]:
    """Call ``scorer.score_batch(paths)`` and re-raise with scorer/asset context.

    If ``score_batch`` raises any exception, the error is logged at ERROR level
    with the scorer ID, variant, and the paths of the failing batch, then
    re-raised as a :exc:`RuntimeError` whose message includes the same context.
    This ensures that the job-panel error message identifies both the scorer and
    the affected assets rather than showing a bare library-level traceback.

    Args:
        scorer: Instantiated scorer.
        paths: Batch of thumbnail paths to score.
        scorer_id: Scorer identifier used in error messages.
        variant_id: Variant identifier used in error messages.

    Returns:
        List of score dicts as returned by ``scorer.score_batch``.

    Raises:
        RuntimeError: When ``score_batch`` raises, wrapping the original error
            with scorer and asset path context.
    """
    try:
        return scorer.score_batch(paths)
    except Exception as exc:  # noqa: BLE001
        # Build a compact asset list for the error message.
        _MAX_SHOWN = 3
        shown = [str(p) for p in paths[:_MAX_SHOWN]]
        suffix = f", … (+{len(paths) - _MAX_SHOWN} more)" if len(paths) > _MAX_SHOWN else ""
        asset_summary = ", ".join(shown) + suffix
        _logger.error(
            "Scorer %r (variant %r) failed on %d asset(s) [%s]: %s",
            scorer_id,
            variant_id,
            len(paths),
            asset_summary,
            exc,
        )
        raise RuntimeError(
            f"Scorer {scorer_id!r} (variant {variant_id!r}) failed on "
            f"{len(paths)} asset(s) [{asset_summary}]: {exc}"
        ) from exc


def _run_library_scorer(
    conn: sqlite3.Connection,
    scorer: LibraryScorer,
    *,
    skip_existing: bool,
    diagnostics: dict[str, object],
    emit_diagnostics: Callable[[], None],
    on_progress: Callable[[int, int], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> int:
    """Run a :class:`LibraryScorer` in one pass and write all its rows.

    With *skip_existing* the run is skipped when no scoreable asset lacks a
    current score; otherwise every asset is rescored, because whole-library
    scores (e.g. kNN outliers) change for everyone when photos are added.
    """
    spec = scorer.spec()
    if skip_existing and scorer.pending_count(conn, scorer_version=spec.version) == 0:
        emit_diagnostics()
        return 0
    compute_start = time.perf_counter()
    results = scorer.score_library(conn, on_progress=on_progress, cancel_check=cancel_check)
    diagnostics["score_batch_seconds"] = time.perf_counter() - compute_start
    diagnostics.update(getattr(scorer, "last_diagnostics", None) or {})
    if results is None:  # cancelled
        emit_diagnostics()
        return 0
    rows = [(aid, key, value) for aid, metrics in results for key, value in metrics.items()]
    write_start = time.perf_counter()
    for start in range(0, len(rows), 10_000):
        upsert_asset_scores(
            conn,
            spec.scorer_id,
            scorer.variant_id,
            rows[start : start + 10_000],
            scorer_version=spec.version,
        )
    diagnostics["score_db_write_seconds"] = time.perf_counter() - write_start
    diagnostics["score_assets_total"] = len(results)
    diagnostics["score_assets_seen"] = len(results)
    diagnostics["score_rows_written"] = len(rows)
    emit_diagnostics()
    if on_progress is not None:
        on_progress(len(results), len(results))
    return len(results)


def run_scorer(
    conn: sqlite3.Connection,
    scorer: BaseScorer,
    thumbs_dir: Path,
    *,
    asset_ids: list[int] | None = None,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    skip_existing: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    on_diagnostics: Callable[[dict[str, object]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> int:
    """Run *scorer* over assets and persist the results to the library DB.

    Scores are written directly to ``asset_scores`` via ``INSERT OR REPLACE``.
    There is no separate "run" record; each score row is self-contained with
    its ``scorer_id``, ``variant_id``, ``metric_key``, ``scorer_version``, and
    ``scored_at`` timestamp.

    Args:
        conn: Open library database connection.
        scorer: Instantiated scorer (must have been created via
            :meth:`~takeout_rater.scoring.scorers.base.BaseScorer.create`).
        thumbs_dir: Directory containing pre-generated thumbnail files.
            Thumbnails are used instead of originals for speed.
        asset_ids: Explicit list of asset IDs to score.  When ``None``
            (default), all assets that lack a score for this scorer/metric
            are scored.
        batch_size: Number of images per ``score_batch()`` call (default
            :data:`DEFAULT_SCORE_BATCH_SIZE`).
        skip_existing: When ``True`` (default) and ``asset_ids`` is ``None``,
            skip assets that already have a score for the *first* metric in
            the variant spec. For single-metric variants this is equivalent to
            skipping fully-scored assets; for multi-metric variants it uses the
            first metric as the primary "scored" indicator.
        on_progress: Optional callback invoked after each batch with
            ``(scored_so_far, total)`` integers.
        on_diagnostics: Optional callback invoked with cumulative counters and
            timings after target selection and each processed batch.
        cancel_check: Optional callable that returns ``True`` when the run
            should be aborted.  Checked after each batch; when it returns
            ``True`` the loop exits early.

    Returns:
        The number of assets scored.
    """
    spec = scorer.spec()
    scorer_id = spec.scorer_id
    variant_id = scorer.variant_id
    scorer_version = spec.version
    started_at = time.perf_counter()
    diagnostics: dict[str, object] = {
        "scorer_id": scorer_id,
        "variant_id": variant_id,
        "scorer_version": scorer_version,
        "score_batch_size": batch_size,
        "score_assets_total": 0,
        "score_assets_seen": 0,
        "score_assets_with_thumbnails": 0,
        "score_thumbnails_missing": 0,
        "score_batches": 0,
        "score_rows_written": 0,
        "score_metrics_written": 0,
        "score_target_select_seconds": 0.0,
        "score_path_build_seconds": 0.0,
        "score_thumbnail_exists_seconds": 0.0,
        "score_batch_seconds": 0.0,
        "score_db_write_seconds": 0.0,
        "score_total_seconds": 0.0,
    }

    def _refresh_cuda_diagnostics() -> None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            diagnostics["torch_cuda_available"] = "not loaded"
            return
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            diagnostics["torch_cuda_available"] = cuda_available
            diagnostics["torch_cuda_device_count"] = (
                int(torch_mod.cuda.device_count()) if cuda_available else 0
            )
            if cuda_available:
                diagnostics["torch_cuda_device"] = torch_mod.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            diagnostics["torch_cuda_available"] = "unknown"

    def _emit_diagnostics() -> None:
        _refresh_cuda_diagnostics()
        diagnostics["score_total_seconds"] = time.perf_counter() - started_at
        assets_seen = int(diagnostics.get("score_assets_seen", 0))
        rows_written = int(diagnostics.get("score_rows_written", 0))
        batches = int(diagnostics.get("score_batches", 0))
        if assets_seen:
            diagnostics["score_batch_ms_per_asset"] = (
                float(diagnostics.get("score_batch_seconds", 0.0)) * 1000.0 / assets_seen
            )
        if rows_written:
            diagnostics["score_db_write_ms_per_row"] = (
                float(diagnostics.get("score_db_write_seconds", 0.0)) * 1000.0 / rows_written
            )
        if batches:
            diagnostics["score_batch_seconds_per_batch"] = (
                float(diagnostics.get("score_batch_seconds", 0.0)) / batches
            )
        if on_diagnostics is not None:
            on_diagnostics(dict(diagnostics))

    def _diag_add(key: str, seconds: float) -> None:
        diagnostics[key] = float(diagnostics.get(key, 0.0)) + seconds

    def _diag_inc(key: str, amount: int = 1) -> None:
        diagnostics[key] = int(diagnostics.get(key, 0)) + amount

    if isinstance(scorer, LibraryScorer):
        return _run_library_scorer(
            conn,
            scorer,
            skip_existing=skip_existing and asset_ids is None,
            diagnostics=diagnostics,
            emit_diagnostics=_emit_diagnostics,
            on_progress=on_progress,
            cancel_check=cancel_check,
        )

    # Determine which assets to score
    stream_all_assets = False
    select_start = time.perf_counter()
    if asset_ids is None:
        variant_metrics = spec.metrics_for_variant(variant_id)
        if skip_existing and variant_metrics:
            variant_spec = next((v for v in spec.variants if v.variant_id == variant_id), None)
            first_metric = (
                variant_spec.primary_metric_key
                if variant_spec is not None and variant_spec.primary_metric_key is not None
                else variant_metrics[0].key
            )
            asset_ids = list_asset_ids_without_score(
                conn, scorer_id, variant_id, first_metric, scorer_version=scorer_version
            )
        else:
            stream_all_assets = True
    _diag_add("score_target_select_seconds", time.perf_counter() - select_start)

    # Nothing to score — return early.
    if asset_ids is not None and not asset_ids:
        _emit_diagnostics()
        return 0

    scored = 0

    if stream_all_assets:
        count_start = time.perf_counter()
        cur = conn.execute("SELECT COUNT(*) FROM assets")
        row = cur.fetchone()
        total = int(row[0]) if row is not None and row[0] is not None else 0
        _diag_add("score_target_select_seconds", time.perf_counter() - count_start)
        diagnostics["score_assets_total"] = total
        _emit_diagnostics()

        id_cur = conn.execute("SELECT id FROM assets ORDER BY id")
        while True:
            if cancel_check is not None and cancel_check():
                break
            id_rows = id_cur.fetchmany(batch_size)
            if not id_rows:
                break

            batch_ids = [int(r[0]) for r in id_rows]

            valid_pairs: list[tuple[int, Path]] = []
            path_start = time.perf_counter()
            for aid in batch_ids:
                thumb = thumb_path_for_id(thumbs_dir, aid)
                exists_start = time.perf_counter()
                if thumb.exists():
                    _diag_add("score_thumbnail_exists_seconds", time.perf_counter() - exists_start)
                    valid_pairs.append((aid, thumb))
                else:
                    _diag_add("score_thumbnail_exists_seconds", time.perf_counter() - exists_start)
                    _diag_inc("score_thumbnails_missing")
            _diag_add("score_path_build_seconds", time.perf_counter() - path_start)
            _diag_inc("score_assets_seen", len(batch_ids))
            _diag_inc("score_assets_with_thumbnails", len(valid_pairs))

            if valid_pairs:
                paths = [p for _, p in valid_pairs]
                batch_start = time.perf_counter()
                score_dicts = _score_batch_with_context(scorer, paths, scorer_id, variant_id)
                _diag_add("score_batch_seconds", time.perf_counter() - batch_start)
                _diag_inc("score_batches")

                rows: list[tuple[int, str, float]] = []
                for (aid, _), score_dict in zip(valid_pairs, score_dicts, strict=True):
                    for metric_key, value in score_dict.items():
                        rows.append((aid, metric_key, value))

                if rows:
                    write_start = time.perf_counter()
                    upsert_asset_scores(
                        conn,
                        scorer_id,
                        variant_id,
                        rows,
                        scorer_version=scorer_version,
                    )
                    _diag_add("score_db_write_seconds", time.perf_counter() - write_start)
                    _diag_inc("score_rows_written", len(rows))
                    _diag_inc("score_metrics_written", sum(len(score) for score in score_dicts))

            scored += len(batch_ids)
            _emit_diagnostics()
            if on_progress is not None:
                on_progress(scored, total)

    else:
        assert asset_ids is not None
        total = len(asset_ids)
        diagnostics["score_assets_total"] = total
        _emit_diagnostics()

        for batch_start in range(0, total, batch_size):
            if cancel_check is not None and cancel_check():
                break
            batch_ids = asset_ids[batch_start : batch_start + batch_size]

            # Build (asset_id, thumb_path) pairs, skipping missing thumbnails
            valid_pairs = []
            path_start = time.perf_counter()
            for aid in batch_ids:
                thumb = thumb_path_for_id(thumbs_dir, aid)
                exists_start = time.perf_counter()
                if thumb.exists():
                    _diag_add("score_thumbnail_exists_seconds", time.perf_counter() - exists_start)
                    valid_pairs.append((aid, thumb))
                else:
                    _diag_add("score_thumbnail_exists_seconds", time.perf_counter() - exists_start)
                    _diag_inc("score_thumbnails_missing")
            _diag_add("score_path_build_seconds", time.perf_counter() - path_start)
            _diag_inc("score_assets_seen", len(batch_ids))
            _diag_inc("score_assets_with_thumbnails", len(valid_pairs))

            if valid_pairs:
                paths = [p for _, p in valid_pairs]
                score_start = time.perf_counter()
                score_dicts = _score_batch_with_context(scorer, paths, scorer_id, variant_id)
                _diag_add("score_batch_seconds", time.perf_counter() - score_start)
                _diag_inc("score_batches")

                rows = []
                for (aid, _), score_dict in zip(valid_pairs, score_dicts, strict=True):
                    for metric_key, value in score_dict.items():
                        rows.append((aid, metric_key, value))

                if rows:
                    write_start = time.perf_counter()
                    upsert_asset_scores(
                        conn,
                        scorer_id,
                        variant_id,
                        rows,
                        scorer_version=scorer_version,
                    )
                    _diag_add("score_db_write_seconds", time.perf_counter() - write_start)
                    _diag_inc("score_rows_written", len(rows))
                    _diag_inc("score_metrics_written", sum(len(score) for score in score_dicts))

            scored += len(batch_ids)
            _emit_diagnostics()
            if on_progress is not None:
                on_progress(scored, total)

    return scored


def run_scorer_by_id(
    conn: sqlite3.Connection,
    scorer_id: str,
    thumbs_dir: Path,
    *,
    variant_id: str | None = None,
    asset_ids: list[int] | None = None,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    skip_existing: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    on_diagnostics: Callable[[dict[str, object]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> int:
    """Look up *scorer_id* in the registry and call :func:`run_scorer`.

    Args:
        conn: Open library database connection.
        scorer_id: ID matching a registered scorer's ``spec().scorer_id``.
        thumbs_dir: Thumbnail directory (see :func:`run_scorer`).
        variant_id: Variant to instantiate; defaults to the spec default.
        asset_ids: Optional explicit asset list (see :func:`run_scorer`).
        batch_size: Batch size (see :func:`run_scorer`).
        skip_existing: Skip already-scored assets (see :func:`run_scorer`).
        on_progress: Progress callback (see :func:`run_scorer`).
        cancel_check: Optional cancel callback (see :func:`run_scorer`).

    Returns:
        The number of assets scored.

    Raises:
        KeyError: If *scorer_id* is not found in the registry.
        RuntimeError: If the scorer is not available (missing optional deps).
    """
    from takeout_rater.scoring.scorers.registry import list_scorers

    cls_map = {cls.spec().scorer_id: cls for cls in list_scorers()}
    if scorer_id not in cls_map:
        raise KeyError(f"Unknown scorer id: {scorer_id!r}")
    cls = cls_map[scorer_id]
    if not cls.is_available():
        raise RuntimeError(
            f"Scorer {scorer_id!r} is not available. "
            f"Install the required extras: {cls.spec().requires_extras}"
        )
    scorer = cls.create(variant_id=variant_id)
    env_batch_size = os.environ.get("TAKEOUT_RATER_SCORE_BATCH_SIZE")
    if env_batch_size and batch_size == DEFAULT_SCORE_BATCH_SIZE:
        with contextlib.suppress(ValueError):
            batch_size = max(1, int(env_batch_size))
    try:
        return run_scorer(
            conn,
            scorer,
            thumbs_dir,
            asset_ids=asset_ids,
            batch_size=batch_size,
            skip_existing=skip_existing,
            on_progress=on_progress,
            on_diagnostics=on_diagnostics,
            cancel_check=cancel_check,
        )
    finally:
        # Scorers that hold heavy resources (models in VRAM, thread pools)
        # may expose close(); release them as soon as the run ends.
        close = getattr(scorer, "close", None)
        if callable(close):
            close()
