"""FastAPI application factory for the takeout-rater local web UI."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.exceptions import HTTPException as StarletteHTTPException

from takeout_rater.api.albums import router as albums_router
from takeout_rater.api.assets import router as assets_router
from takeout_rater.api.clip_routes import router as clip_router
from takeout_rater.api.clusters import router as clusters_router
from takeout_rater.api.config_routes import router as config_router
from takeout_rater.api.faces import router as faces_router
from takeout_rater.api.folders import router as folders_router
from takeout_rater.api.jobs import router as jobs_router
from takeout_rater.api.map_routes import router as map_router
from takeout_rater.api.moods import router as moods_router
from takeout_rater.api.presets import router as presets_router
from takeout_rater.api.search import router as search_router
from takeout_rater.api.selection import router as selection_router
from takeout_rater.api.smart_albums import router as smart_albums_router
from takeout_rater.api.trips import router as trips_router
from takeout_rater.db.queries import asset_location, is_slow_name_regex

_TEMPLATES_DIR = Path(__file__).parent / "templates"
_STATIC_DIR = Path(__file__).parent / "static"


def _make_templates(templates_dir: Path) -> Environment:
    """Create a Jinja2 environment with custom filters."""
    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html"]),
    )

    def timestamp_fmt(ts: int | None) -> str:
        """Format a Unix timestamp as a human-readable UTC string."""
        if ts is None:
            return "—"
        dt = datetime.fromtimestamp(ts, tz=UTC)
        return dt.strftime("%Y-%m-%d %H:%M UTC")

    def filesizeformat(size: int | None) -> str:
        """Format a file size in bytes as a human-readable string."""
        if size is None:
            return "—"
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024:
                return f"{size:.0f} {unit}"
            size //= 1024
        return f"{size:.0f} TB"

    def static_url(path: str) -> str:
        """Return the URL of a static file, versioned by its modification time.

        Browsers may reuse a cached stylesheet or script without asking, so
        after an update they would combine new pages with old files.
        """
        try:
            version = format((_STATIC_DIR / path).stat().st_mtime_ns, "x")
        except OSError:
            return f"/static/{path}"
        return f"/static/{path}?v={version}"

    env.globals["static_url"] = static_url
    env.filters["timestamp_fmt"] = timestamp_fmt
    env.filters["filesizeformat"] = filesizeformat
    env.globals["asset_location"] = asset_location

    # Expose a TemplateResponse helper that mimics Starlette's Jinja2Templates
    class _TemplateResponder:
        def __init__(self, jinja_env: Environment) -> None:
            self._env = jinja_env

        def TemplateResponse(self, template_name: str, context: dict) -> HTMLResponse:  # noqa: N802
            tmpl = self._env.get_template(template_name)
            return HTMLResponse(tmpl.render(**context))

    return _TemplateResponder(env)  # type: ignore[return-value]


def create_app(
    photos_root: Path | None,
    db_conn: sqlite3.Connection | None,
    db_root: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        photos_root: The photos root directory (directly containing album
            sub-folders), or *None* when the library path has not been
            configured yet.
        db_conn: An open SQLite connection to the library database, or *None*
            when the library is not available yet.
        db_root: Directory where the ``takeout-rater/`` state dir lives.

    Returns:
        A configured :class:`FastAPI` application instance.
    """
    app = FastAPI(
        title="takeout-rater",
        description="Local photo library browser",
        version="0.1.0",
        docs_url=None,  # disable Swagger UI in production use
        redoc_url=None,
    )

    # Attach shared state (may be None when not yet configured)
    app.state.db_conn = db_conn
    app.state.photos_root = photos_root
    app.state.db_root = db_root
    # Path to the SQLite database file — used by per-request connections to
    # avoid sharing a single sqlite3.Connection across threads.
    if db_root is not None:
        from takeout_rater.db.connection import library_db_path

        _candidate = library_db_path(db_root)
        app.state.db_path = _candidate if _candidate.exists() else None
    else:
        app.state.db_path = None
    if db_root is not None:
        from takeout_rater.db.connection import library_state_dir

        app.state.thumbs_dir = library_state_dir(db_root) / "thumbs"
    else:
        app.state.thumbs_dir = None
    app.state.templates = _make_templates(_TEMPLATES_DIR)
    # Mount static assets (CSS, JS shared across pages)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    # Background indexing state (set/updated by the config route)
    app.state.index_progress = None
    # Background job state (set/updated by the jobs router)
    app.state.jobs = {}

    # Config / health routes always available (no DB required)
    app.include_router(config_router)

    # Asset browsing routes (require a DB connection)
    app.include_router(assets_router)
    app.include_router(albums_router)
    app.include_router(clusters_router)
    app.include_router(presets_router)
    app.include_router(folders_router)
    app.include_router(jobs_router)
    app.include_router(search_router)
    app.include_router(selection_router)
    app.include_router(clip_router)
    app.include_router(faces_router)
    app.include_router(map_router)
    app.include_router(trips_router)
    app.include_router(smart_albums_router)
    app.include_router(moods_router)

    @app.exception_handler(sqlite3.OperationalError)
    def retry_without_slow_regex(
        request: Request, exc: sqlite3.OperationalError
    ) -> RedirectResponse:
        """Repeat a request whose filename regex timed out.

        The expression is now known to be slow, so the second attempt ignores
        it and the page says why.  Any other database error is passed on.
        """
        raw_pattern = (request.query_params.get("q") or request.query_params.get("name") or "")[
            :500
        ]
        timed_out = "user-defined function" in str(exc) and (
            is_slow_name_regex(raw_pattern) or is_slow_name_regex(raw_pattern.strip())
        )
        if request.method == "GET" and timed_out:
            return RedirectResponse(str(request.url))
        raise exc

    @app.get("/")
    def redirect_to_browse(request: Request) -> RedirectResponse:
        if request.app.state.db_conn is None:
            return RedirectResponse(url="/setup")
        return RedirectResponse(url="/assets")

    @app.get("/setup", response_class=HTMLResponse)
    def setup_page(request: Request) -> HTMLResponse:
        from takeout_rater.config import (
            get_app_dir,
            get_db_root,
            get_performance_settings,
            get_photos_root,
            list_libraries,
        )

        current = get_photos_root()
        current_db_root = get_db_root()
        templates = request.app.state.templates
        return templates.TemplateResponse(
            "setup.html",
            {
                "request": request,
                "current_path": str(current) if current else None,
                "current_db_root": str(current_db_root) if current_db_root else None,
                "app_dir": str(get_app_dir()),
                "known_libraries": list_libraries(),
                "performance": get_performance_settings(),
            },
        )

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_page(request: Request) -> HTMLResponse:
        if request.app.state.db_conn is None:
            from fastapi.responses import RedirectResponse as _RR

            return _RR(url="/setup")  # type: ignore[return-value]
        templates = request.app.state.templates
        return templates.TemplateResponse("jobs.html", {"request": request})

    @app.get("/scoring", response_class=HTMLResponse)
    def scoring_page(request: Request) -> HTMLResponse:
        if request.app.state.db_conn is None:
            from fastapi.responses import RedirectResponse as _RR

            return _RR(url="/setup")  # type: ignore[return-value]
        templates = request.app.state.templates
        return templates.TemplateResponse("scoring.html", {"request": request})

    @app.get("/search", response_model=None)
    def search_page(
        request: Request,
        q: str = "",
        mode: str = "visual",
        model: str = "",
    ) -> RedirectResponse:
        if request.app.state.db_conn is None:
            return RedirectResponse(url="/setup")
        from urllib.parse import urlencode

        raw_mode = (mode or "visual").strip().lower()
        params: dict[str, str] = {}
        if q:
            params["q"] = q
        if raw_mode == "text":
            # Legacy /search?mode=text links refer to OCR text search.
            params["search_mode"] = "text"
            params["search_fields"] = "ocr"
        elif raw_mode in ("ocr", "captions", "metadata", "filename"):
            params["search_mode"] = "text"
            params["search_fields"] = raw_mode
        elif raw_mode == "all":
            params["search_mode"] = "text"
        elif q:
            params["search_mode"] = "visual"
        if model:
            params["search_model"] = model
        target = f"/assets?{urlencode(params)}" if params else "/assets"
        return RedirectResponse(url=target, status_code=307)

    @app.get("/semantics", response_class=HTMLResponse)
    def semantics_page(request: Request) -> HTMLResponse:
        if request.app.state.db_conn is None:
            from fastapi.responses import RedirectResponse as _RR

            return _RR(url="/setup")  # type: ignore[return-value]
        templates = request.app.state.templates
        return templates.TemplateResponse("clip.html", {"request": request})

    @app.get("/clip")
    def clip_page_redirect() -> RedirectResponse:
        """Legacy redirect: the CLIP page was renamed to /semantics."""
        return RedirectResponse(url="/semantics", status_code=307)

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse | RedirectResponse:
        """Redirect browser navigation to /setup for 503 (library not configured).

        When an HTML-accepting client (e.g. a browser tab) navigates to a page
        route that requires a configured library, return a redirect to /setup
        rather than exposing raw JSON.  All other HTTP exceptions and all
        non-HTML clients continue to receive a JSON error response.
        """
        if exc.status_code == 503 and "text/html" in request.headers.get("accept", ""):
            return RedirectResponse(url="/setup")
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return a compact JSON error instead of FastAPI's default verbose 422 body.

        This prevents raw validation error detail from being rendered directly
        in the browser when query parameters fail type coercion.
        """
        detail = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        return JSONResponse({"detail": detail}, status_code=422)

    return app
