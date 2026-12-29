"""FastAPI router for multi-select photo actions and the deletion candidate queue.

Endpoints
---------
GET    /api/albums                        – list albums for the "Add to album" picker
POST   /api/selection/favorite            – set/unset favourite flag on selected assets
POST   /api/selection/album               – add selected assets to an existing or new album
GET    /api/deletion-candidates           – list queued deletion candidates
POST   /api/deletion-candidates           – queue selected assets for deletion
DELETE /api/deletion-candidates           – clear the deletion queue
DELETE /api/deletion-candidates/{asset_id} – remove one asset from the deletion queue
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from takeout_rater.db.queries import (
    add_assets_to_album,
    add_deletion_candidates,
    clear_deletion_candidates,
    count_deletion_candidates,
    create_manual_album,
    get_album,
    list_albums,
    list_deletion_candidate_ids,
    list_deletion_candidates,
    remove_deletion_candidates,
    set_assets_favorited,
)

router = APIRouter()


def _get_conn(request: Request) -> Generator[sqlite3.Connection, None, None]:
    db_path = request.app.state.db_path
    if db_path is not None:
        from takeout_rater.db.connection import open_db

        conn = open_db(db_path)
        try:
            yield conn
        finally:
            conn.close()
        return

    conn = request.app.state.db_conn
    if conn is None:
        raise HTTPException(status_code=503, detail="Library not configured — visit /setup")
    yield conn


class _FavoriteBody(BaseModel):
    asset_ids: list[int]
    favorited: bool = True


class _AddToAlbumBody(BaseModel):
    asset_ids: list[int]
    album_id: int | None = None
    new_album_name: str | None = None


class _AssetIdsBody(BaseModel):
    asset_ids: list[int]


@router.get("/api/albums")
def api_list_albums(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return all albums with photo counts for the selection album picker."""
    return JSONResponse({"albums": list_albums(conn)})


@router.post("/api/selection/favorite")
def api_set_favorite(
    body: _FavoriteBody,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Set or clear the ``favorited`` flag for a batch of selected assets."""
    if not body.asset_ids:
        raise HTTPException(status_code=400, detail="No assets selected.")
    updated = set_assets_favorited(conn, body.asset_ids, body.favorited)
    return JSONResponse({"updated": updated, "favorited": body.favorited})


@router.post("/api/selection/album")
def api_add_to_album(
    body: _AddToAlbumBody,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Add selected assets to an existing album or a newly created album."""
    if not body.asset_ids:
        raise HTTPException(status_code=400, detail="No assets selected.")

    new_name = (body.new_album_name or "").strip()
    if new_name:
        album = create_manual_album(conn, new_name)
        album_id = int(album["id"])
        album_name = str(album["name"])
    elif body.album_id is not None:
        existing = get_album(conn, body.album_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Album {body.album_id} not found.")
        album_id = int(existing["id"])
        album_name = str(existing["name"])
    else:
        raise HTTPException(
            status_code=400, detail="Specify either album_id or a non-empty new_album_name."
        )

    added = add_assets_to_album(conn, album_id, body.asset_ids)
    return JSONResponse({"album_id": album_id, "album_name": album_name, "added": added})


def _inflight_delete_ids(request: Request) -> set[int]:
    """Return a snapshot of asset IDs currently being processed by the deletion runner."""
    lock = getattr(request.app.state, "delete_runner_lock", None)
    inflight = getattr(request.app.state, "delete_inflight_ids", None)
    if inflight is None:
        return set()
    if lock is not None:
        with lock:
            return set(inflight)
    return set(inflight)


@router.get("/api/deletion-candidates")
def api_list_deletion_candidates(
    request: Request,
    ids_only: bool = False,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return all currently queued deletion candidates (or only their IDs)."""
    if ids_only:
        staging_ids = list_deletion_candidate_ids(conn)
        inflight_ids = sorted(_inflight_delete_ids(request))
        return JSONResponse(
            {
                "count": len(staging_ids),
                "asset_ids": staging_ids,
                "inflight_ids": inflight_ids,
            }
        )
    items = list_deletion_candidates(conn)
    return JSONResponse({"count": len(items), "items": items})


@router.post("/api/deletion-candidates")
def api_add_deletion_candidates(
    body: _AssetIdsBody,
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Add selected assets to the deletion candidate staging queue."""
    if not body.asset_ids:
        raise HTTPException(status_code=400, detail="No assets selected.")
    inflight = _inflight_delete_ids(request)
    new_ids = [aid for aid in body.asset_ids if int(aid) not in inflight]
    added = add_deletion_candidates(conn, new_ids) if new_ids else 0
    total = count_deletion_candidates(conn)
    return JSONResponse({"added": added, "count": total})


@router.delete("/api/deletion-candidates")
def api_clear_deletion_candidates(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Remove all assets from the deletion candidate staging queue."""
    removed = clear_deletion_candidates(conn)
    return JSONResponse({"removed": removed, "count": 0})


@router.delete("/api/deletion-candidates/{asset_id}")
def api_remove_deletion_candidate(
    asset_id: int,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Remove a single asset from the deletion candidate staging queue."""
    removed = remove_deletion_candidates(conn, [asset_id])
    total = count_deletion_candidates(conn)
    return JSONResponse({"removed": removed, "count": total})
