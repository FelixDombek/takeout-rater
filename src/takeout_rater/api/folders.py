"""FastAPI router for the list of folders excluded from the Assets page."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from takeout_rater.api.assets import _get_conn
from takeout_rater.db.queries import (
    add_excluded_folder,
    list_excluded_folders,
    remove_excluded_folder,
)

router = APIRouter()


class FolderBody(BaseModel):
    """Request body naming one folder, relative to the photos root."""

    path: str


@router.get("/api/excluded-folders")
def api_list_excluded_folders(
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return ``{"folders": [path, ...]}``."""
    return JSONResponse({"folders": list_excluded_folders(conn)})


@router.post("/api/excluded-folders", status_code=201)
def api_add_excluded_folder(
    body: FolderBody,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Exclude a folder and everything below it; return the updated list."""
    try:
        add_excluded_folder(conn, body.path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse({"folders": list_excluded_folders(conn)}, status_code=201)


@router.delete("/api/excluded-folders")
def api_remove_excluded_folder(
    path: str,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Show a folder again; return the updated list.  404 if it was not excluded."""
    if not remove_excluded_folder(conn, path):
        raise HTTPException(status_code=404, detail=f"Folder {path!r} is not excluded")
    return JSONResponse({"folders": list_excluded_folders(conn)})
