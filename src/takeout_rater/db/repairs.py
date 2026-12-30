"""One-time repairs of stored data that an earlier version computed wrongly.

A repair deletes the bad rows and records what still has to be recomputed, so
that :mod:`takeout_rater.api.repairs` can rebuild it in the background.

Repairs deliberately leave ``PRAGMA user_version`` alone: the table layout of
the library is unchanged, so older versions can keep opening it.
"""

from __future__ import annotations

import json
import sqlite3
import time

#: TensorRT mixed up the images of a batch while encoding SigLIP 2.
SIGLIP2_TRT_BATCH = "siglip2_trt_batch"

_SIGLIP2_MODEL_KEY = "siglip2-so400m-16-256"
_SIGLIP2_CLUSTER_METHOD = "siglip2_embedding"
#: ``(scorer_id, variant_id)`` pairs whose scores derive from SigLIP 2 image features.
_SIGLIP2_SCORES: tuple[tuple[str, str], ...] = (
    ("clip_iqa", "siglip2_so400m"),
    ("personal_taste", "siglip2"),
    ("semantic_outlier", "siglip2"),
)


def apply_repairs(conn: sqlite3.Connection) -> None:
    """Run every repair that has not yet been applied to this library.

    The SigLIP 2 repair cannot tell good rows from bad ones, so it removes all
    SigLIP 2 image embeddings, the scores derived from them and the SigLIP 2
    clusterings.  All of these can be recomputed from the thumbnails.
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS data_repairs ("
        " name TEXT PRIMARY KEY, applied_at INTEGER NOT NULL, pending_json TEXT)"
    )
    if _is_applied(conn, SIGLIP2_TRT_BATCH):
        return

    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Another connection may have applied it while we waited for the lock.
        if not _is_applied(conn, SIGLIP2_TRT_BATCH):
            pending = _drop_siglip2_data(conn)
            conn.execute(
                "INSERT INTO data_repairs (name, applied_at, pending_json) VALUES (?, ?, ?)",
                (SIGLIP2_TRT_BATCH, int(time.time()), json.dumps(pending) if pending else None),
            )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _is_applied(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM data_repairs WHERE name = ?", (name,)).fetchone() is not None


def _drop_siglip2_data(conn: sqlite3.Connection) -> dict[str, object] | None:
    """Delete SigLIP 2 derived rows and return what has to be recomputed."""
    n_embeddings = conn.execute(
        "DELETE FROM image_embeddings WHERE model_key = ?", (_SIGLIP2_MODEL_KEY,)
    ).rowcount

    scores: list[tuple[str, str]] = []
    for scorer_id, variant_id in _SIGLIP2_SCORES:
        deleted = conn.execute(
            "DELETE FROM asset_scores WHERE scorer_id = ? AND variant_id = ?",
            (scorer_id, variant_id),
        ).rowcount
        if deleted:
            scores.append((scorer_id, variant_id))

    runs = "SELECT id FROM clustering_runs WHERE method = ?"
    conn.execute(
        "DELETE FROM cluster_members WHERE cluster_id IN "
        f"(SELECT id FROM clusters WHERE run_id IN ({runs}))",
        (_SIGLIP2_CLUSTER_METHOD,),
    )
    conn.execute(f"DELETE FROM clusters WHERE run_id IN ({runs})", (_SIGLIP2_CLUSTER_METHOD,))
    conn.execute("DELETE FROM clustering_runs WHERE method = ?", (_SIGLIP2_CLUSTER_METHOD,))

    if not n_embeddings and not scores:
        return None
    return {"embeddings": bool(n_embeddings), "scores": scores}


def pending_repair(conn: sqlite3.Connection, name: str) -> dict[str, object] | None:
    """Return what repair *name* still has to recompute, or ``None``."""
    row = conn.execute("SELECT pending_json FROM data_repairs WHERE name = ?", (name,)).fetchone()
    return json.loads(row[0]) if row is not None and row[0] else None


def finish_repair(conn: sqlite3.Connection, name: str) -> None:
    """Record that everything repair *name* removed has been recomputed."""
    conn.execute("UPDATE data_repairs SET pending_json = NULL WHERE name = ?", (name,))
    conn.commit()
