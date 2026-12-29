"""FastAPI router for asset listing, detail, thumbnail and image serving."""

from __future__ import annotations

import datetime
import json
import sqlite3
from collections.abc import Callable, Generator
from functools import partial as partial_fn
from pathlib import Path

import regex
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from takeout_rater.db.queries import (
    ALL_TEXT_SEARCH_FIELDS,
    AssetRow,
    FileFilter,
    PageCursor,
    PlaceFilter,
    SortCriterion,
    count_asset_places,
    count_assets,
    count_assets_deduped,
    count_assets_multi_sort,
    count_assets_newer_than,
    count_assets_with_score,
    get_asset_alias_paths,
    get_asset_by_id,
    get_asset_caption,
    get_asset_faces,
    get_asset_metadata,
    get_asset_place,
    get_asset_scores,
    get_assets_by_ids,
    get_caption_stats,
    get_clip_embedding_for_asset,
    get_metadata_stats,
    get_ocr_stats,
    get_ocr_text,
    get_phash,
    get_taken_at_range,
    is_slow_name_regex,
    list_assets,
    list_assets_by_score,
    list_assets_deduped,
    list_assets_from_ids,
    list_assets_multi_sort,
    list_available_score_metrics_with_variants,
    list_clip_user_tags,
    list_excluded_folders,
    list_folder_tree,
    list_matching_asset_ids,
    list_place_facets,
    list_view_presets,
    search_text_composed,
)
from takeout_rater.indexing.metadata import (
    deserialize_pnginfo,
    enrich_pnginfo_entries,
    extract_sd_params_from_exif,
    read_image_metadata_from_path,
    read_sidecar_json_text,
)
from takeout_rater.indexing.metadata import (
    extract_exif_from_image as _extract_exif_from_image,
)
from takeout_rater.indexing.metadata import (
    extract_pnginfo_from_image as _extract_pnginfo_from_image,
)
from takeout_rater.indexing.thumbnailer import THUMB_MAX_PX, thumb_path_for_id
from takeout_rater.scoring.scorers.registry import list_specs

router = APIRouter()

_PAGE_SIZE = 50

# High-luminance bounding-box / badge colors paired with dark anthracite text.
_FACE_PALETTE: tuple[str, ...] = (
    "#fde047",  # yellow
    "#38bdf8",  # sky cyan
    "#4ade80",  # green
    "#fb923c",  # orange
    "#f472b6",  # pink
    "#c084fc",  # lavender
    "#2dd4bf",  # teal
    "#a3e635",  # lime
    "#fb7185",  # coral
    "#60a5fa",  # cornflower
    "#fdba74",  # peach
    "#67e8f9",  # aqua
)


def _format_phash_lines(phash_hex: str | None) -> list[str]:
    """Split *phash_hex* into 4 equal-length lines (16 chars each for 64-char dhash16)."""
    if not phash_hex:
        return []
    n = len(phash_hex)
    chunk = max(1, (n + 3) // 4)
    return [phash_hex[i : i + chunk] for i in range(0, n, chunk)]


def _thumb_dimensions(
    thumbs_dir: Path | None,
    asset: AssetRow,
) -> tuple[float, float]:
    """Return ``(width, height)`` of the thumbnail coordinate space for *asset*."""
    if thumbs_dir is not None:
        thumb = thumb_path_for_id(thumbs_dir, asset.id)
        if thumb.exists():
            try:
                from PIL import Image

                with Image.open(thumb) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    return float(w), float(h)
            except Exception:  # noqa: BLE001
                pass
    if asset.width and asset.height and asset.width > 0 and asset.height > 0:
        scale = min(1.0, THUMB_MAX_PX / max(asset.width, asset.height))
        return max(1.0, round(asset.width * scale)), max(1.0, round(asset.height * scale))
    return float(THUMB_MAX_PX), float(THUMB_MAX_PX)


def _prepare_asset_faces(
    conn: sqlite3.Connection,
    asset: AssetRow,
    thumbs_dir: Path | None,
) -> tuple[list[dict], str]:
    """Build template-ready face rows and JSON overlay payload for *asset*."""
    raw_faces = get_asset_faces(conn, asset.id)
    if not raw_faces:
        return [], "[]"

    coord_w, coord_h = _thumb_dimensions(thumbs_dir, asset)
    # Guard against boxes slightly exceeding fallback dimensions when thumbnail is absent.
    max_x2 = max(f["bbox"][2] for f in raw_faces)
    max_y2 = max(f["bbox"][3] for f in raw_faces)
    if max_x2 > coord_w * 1.05 or max_y2 > coord_h * 1.05:
        coord_w = max(coord_w, max_x2)
        coord_h = max(coord_h, max_y2)

    prepared: list[dict] = []
    overlay_payload: list[dict] = []
    for idx, f in enumerate(raw_faces, start=1):
        color = _FACE_PALETTE[(idx - 1) % len(_FACE_PALETTE)]
        x1, y1, x2, y2 = f["bbox"]
        nx1 = round(max(0.0, min(1.0, x1 / coord_w)), 4)
        ny1 = round(max(0.0, min(1.0, y1 / coord_h)), 4)
        nx2 = round(max(0.0, min(1.0, x2 / coord_w)), 4)
        ny2 = round(max(0.0, min(1.0, y2 / coord_h)), 4)

        gender = f.get("gender")
        gender_label = "Female" if gender == 0 else ("Male" if gender == 1 else None)
        age = f.get("age")
        age_rounded = round(float(age)) if age is not None else None

        cluster_id = f.get("cluster_id")
        cluster_label = f.get("cluster_label")
        if cluster_id is not None and not cluster_label:
            cluster_label = f"Person #{cluster_id}"

        prepared.append(
            {
                "index": idx,
                "color": color,
                "bbox": [nx1, ny1, nx2, ny2],
                "cluster_id": cluster_id,
                "cluster_label": cluster_label,
                "gender_label": gender_label,
                "age": age_rounded,
                "det_score": f.get("det_score"),
                "quality": f.get("quality"),
                "eyes_open": f.get("eyes_open"),
                "smile": f.get("smile"),
                "facing_camera": f.get("facing_camera"),
                "sharpness": f.get("sharpness"),
                "visible": f.get("visible"),
                "has_attributes": any(
                    f.get(k) is not None
                    for k in (
                        "age",
                        "gender",
                        "quality",
                        "eyes_open",
                        "smile",
                        "facing_camera",
                        "sharpness",
                        "visible",
                    )
                ),
            }
        )
        overlay_payload.append(
            {
                "index": idx,
                "color": color,
                "bbox": [nx1, ny1, nx2, ny2],
            }
        )

    return prepared, json.dumps(overlay_payload, separators=(",", ":"))


def _get_conn(request: Request) -> Generator[sqlite3.Connection, None, None]:
    """Dependency: open a per-request DB connection and close it when done.

    Each request gets its own ``sqlite3.Connection`` so that concurrent
    requests handled in separate threads do not share the same connection
    object, which would cause ``sqlite3.InterfaceError`` under load.

    Redirects to the setup page if the library has not been configured yet.
    """
    db_path = request.app.state.db_path
    if db_path is not None:
        from takeout_rater.db.connection import open_db

        conn = open_db(db_path)
        try:
            yield conn
        finally:
            conn.close()
        return

    # Fallback for in-memory databases (used in tests).
    conn = request.app.state.db_conn
    if conn is None:
        raise HTTPException(status_code=503, detail="Library not configured — visit /setup")
    yield conn


def _get_photos_root(request: Request) -> Path:
    """Dependency: retrieve the photos root path from the app state."""
    return request.app.state.photos_root


def _get_thumbs_dir(request: Request) -> Path:
    """Dependency: retrieve the thumbs directory path from the app state."""
    thumbs_dir = request.app.state.thumbs_dir
    if thumbs_dir is None:
        raise HTTPException(status_code=503, detail="Library not configured — visit /setup")
    return thumbs_dir


def _thumb_versions(thumbs_dir: Path | None, asset_ids: list[int]) -> dict[int, str]:
    """Return a cache-busting version token per asset: its thumbnail's mtime.

    Browse pages link thumbnails as ``/thumbs/<id>?v=<token>`` so the browser
    may cache them for good: a rebuilt library or regenerated thumbnail gets a
    new mtime and therefore a new URL.  Missing thumbnails get no token.
    """
    if thumbs_dir is None:
        return {}
    versions: dict[int, str] = {}
    for asset_id in asset_ids:
        try:
            mtime_ns = thumb_path_for_id(thumbs_dir, asset_id).stat().st_mtime_ns
        except OSError:
            continue
        versions[asset_id] = format(mtime_ns, "x")
    return versions


def _read_sidecar_json(photos_root: Path | None, asset: AssetRow) -> str | None:
    """Return the pretty-printed raw sidecar JSON for *asset*, or ``None``."""
    if photos_root is None or asset.sidecar_relpath is None:
        return None
    return read_sidecar_json_text(photos_root / asset.sidecar_relpath)


def _read_image_metadata(
    photos_root: Path | None, asset: AssetRow
) -> tuple[str | None, list[dict[str, object]] | None]:
    """Return ``(exif_json, pnginfo_entries)`` read in one pass from *asset*'s file."""
    if photos_root is None or asset.relpath is None:
        return None, None
    return read_image_metadata_from_path(photos_root / asset.relpath)


def _read_exif_data(photos_root: Path | None, asset: AssetRow) -> str | None:
    """Return a pretty-printed JSON string of all EXIF data for *asset*, or ``None``."""
    exif_data, _ = _read_image_metadata(photos_root, asset)
    return exif_data


def _parse_score(raw: str | None) -> float | None:
    """Parse a score query parameter, treating blank/missing values as ``None``.

    Silently ignores non-numeric values rather than raising a validation error,
    so that submitting an empty ``min_score=`` or ``max_score=`` form field
    never causes a 422 response.
    """
    if not raw or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_sort_by(sort_by: str | None) -> tuple[str, str, str] | None:
    """Parse a ``sort_by`` query parameter of the form ``scorer_id:variant_id:metric_key``.

    Returns a ``(scorer_id, variant_id, metric_key)`` triple, or ``None`` if
    *sort_by* is absent or malformed.
    """
    if not sort_by:
        return None
    parts = sort_by.split(":")
    if len(parts) != 3:
        return None
    scorer_id, variant_id, metric_key = parts
    if not scorer_id or not variant_id or not metric_key:
        return None
    return scorer_id, variant_id, metric_key


def _parse_cursor(
    direction: str | None, key: str | None, asset_id: int | None
) -> PageCursor | None:
    """Build a :class:`PageCursor` from query parameters, or ``None`` if incomplete."""
    if direction not in ("after", "before") or asset_id is None or key is None:
        return None
    if key == "":
        return PageCursor(direction, None, asset_id)
    try:
        value = float(key)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return PageCursor(direction, int(value) if value.is_integer() else value, asset_id)


def _parse_place(country: str | None, region: str | None, city: str | None) -> PlaceFilter | None:
    """Build a :class:`PlaceFilter` from browse query params (``None`` when unset)."""

    def clean(v: str | None) -> str | None:
        v = (v or "").strip()
        return v[:200] or None

    pf = PlaceFilter(
        country_code=(clean(country) or "").upper() or None,
        admin1=clean(region),
        city=clean(city),
    )
    return None if pf.is_empty() else pf


def _parse_search_fields(raw: str | None) -> tuple[str, ...]:
    """Parse comma-separated text search fields, defaulting to all 4 when unset."""
    if not raw or not raw.strip():
        return ALL_TEXT_SEARCH_FIELDS
    wanted = {part.strip().lower() for part in raw.split(",") if part.strip()}
    selected = tuple(f for f in ALL_TEXT_SEARCH_FIELDS if f in wanted)
    return selected or ALL_TEXT_SEARCH_FIELDS


def _clean_name_regex(name: str | None) -> tuple[str | None, str | None]:
    """Validate the ``name`` query param; return ``(regex, error message)``.

    An invalid or too slow expression yields no regex, so the page still renders (without
    the filter) and can show what is wrong.
    """
    name = (name or "")[:500]
    if not name:
        return None, None
    try:
        regex.compile(name, regex.IGNORECASE)
    except (regex.error, OverflowError, RecursionError) as exc:
        return None, f"Not a valid regex, filter ignored: {exc}"
    if is_slow_name_regex(name):
        return None, "This regex takes too long to evaluate, filter ignored."
    return name, None


def _normalize_folder(raw: str | None) -> str | None:
    """Normalize a relative folder path (forward slashes, no leading/trailing '/')."""
    if raw is None:
        return None
    cleaned = raw.replace("\\", "/").strip("/")
    return cleaned


def _file_filter(
    name_regex: str | None,
    name_not: str | None,
    excluded_folders: list[str],
    *,
    folder: str | None = None,
    folder_recursive: bool = True,
) -> FileFilter | None:
    """Build the :class:`FileFilter` for the browse queries (``None`` when unset)."""
    ff = FileFilter(
        name_regex,
        name_not == "1",
        exclude_folders=bool(excluded_folders),
        folder=_normalize_folder(folder),
        folder_recursive=folder_recursive,
    )
    return None if ff.is_empty() else ff


def _folder_tree_cache_key(
    request: Request,
    conn: sqlite3.Connection,
    photos_root: Path | None,
) -> tuple[object, ...]:
    """Cheap index-only fingerprint that invalidates the cached folder tree on mutations."""
    a_cnt, a_max_id = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM assets").fetchone()
    p_cnt, p_max_id = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM asset_paths"
    ).fetchone()
    excluded = tuple(list_excluded_folders(conn))
    db_id = str(getattr(request.app.state, "db_path", None) or id(conn))
    return (
        db_id,
        str(photos_root or ""),
        int(a_cnt),
        int(a_max_id),
        int(p_cnt),
        int(p_max_id),
        excluded,
    )


@router.get("/api/assets/folders")
def api_assets_folders(
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
    photos_root: Path | None = Depends(_get_photos_root),  # noqa: B008
) -> JSONResponse:
    """Return the nested folder tree for Filesystem Mode on ``/assets``."""
    cache_key = _folder_tree_cache_key(request, conn, photos_root)
    cached = getattr(request.app.state, "folder_tree_cache", None)
    if cached is not None and cached[0] == cache_key:
        return JSONResponse(cached[1])

    tree = list_folder_tree(conn, exclude_folders=True)
    root_label = photos_root.name if photos_root is not None and photos_root.name else "Library"
    payload = {"root_label": root_label, **tree}
    request.app.state.folder_tree_cache = (cache_key, payload)
    return JSONResponse(payload)


@router.get("/assets", response_class=HTMLResponse)
def browse_assets(
    request: Request,
    page: int = 1,
    favorited: str | None = None,
    sort_by: str | None = None,
    min_score: str | None = None,
    max_score: str | None = None,
    sort_desc: str = "1",
    sort_by_2: str | None = None,
    min_score_2: str | None = None,
    max_score_2: str | None = None,
    sort_desc_2: str = "1",
    sort_by_3: str | None = None,
    min_score_3: str | None = None,
    max_score_3: str | None = None,
    sort_desc_3: str = "1",
    sort_by_4: str | None = None,
    min_score_4: str | None = None,
    max_score_4: str | None = None,
    sort_desc_4: str = "1",
    dedupe: str = "1",
    country: str | None = None,
    region: str | None = None,
    city: str | None = None,
    q: str | None = None,
    search_mode: str | None = None,
    search_fields: str | None = None,
    search_invert: str | None = None,
    search_model: str = "auto",
    min_sim: str | None = None,
    top_k: str | None = None,
    name: str | None = None,
    name_not: str | None = None,
    view: str = "grid",
    folder: str | None = None,
    subfolders: str = "1",
    similar_to: int | None = None,
    similar_method: str = "clip",
    similar_threshold: str | None = None,
    partial: str = "0",
    cursor_dir: str | None = None,
    cursor_key: str | None = None,
    cursor_id: int | None = None,
    range_start: int | None = None,
    range_end: int | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
    photos_root: Path | None = Depends(_get_photos_root),  # noqa: B008
) -> Response:
    """Render the unified browse & search page with paginated asset thumbnails.

    Photos in folders on the excluded list (see ``/api/excluded-folders``) are
    always left out.  Supports two top-level search modes — ``visual`` (semantic
    embeddings) and ``text`` (regex across any combination of ``ocr``,
    ``captions``, ``metadata``, and ``filename``) — plus a global invert toggle,
    all composable with folder tree, Favorites, Place, Excluded folders, and
    multi-level score sorting/filtering.
    """
    # Normalize unified search query + top-level mode (Visual | Text) + text
    # fields; preserve legacy ``name=`` and per-source ``search_mode=`` URLs so
    # old bookmarks and tests stay valid.
    raw_mode = (search_mode or "").strip().lower()
    invert_active = search_invert == "1" or name_not == "1"
    if q is None and name is not None:
        effective_q = name
        effective_mode = "text"
        effective_fields: tuple[str, ...] = ("filename",)
    else:
        effective_q = q or ""
        if raw_mode in ("", "visual", "clip"):
            effective_mode = "visual"
            effective_fields = _parse_search_fields(search_fields)
        elif raw_mode == "text":
            effective_mode = "text"
            effective_fields = _parse_search_fields(search_fields)
        elif raw_mode in ("ocr", "captions", "metadata", "filename"):
            effective_mode = "text"
            effective_fields = _parse_search_fields(search_fields) if search_fields else (raw_mode,)
        else:
            effective_mode = "visual"
            effective_fields = ALL_TEXT_SEARCH_FIELDS

    search_query = effective_q.strip()
    search_active = bool(search_query)
    similar_ref_asset: AssetRow | None = (
        get_asset_by_id(conn, similar_to)
        if (similar_to is not None and not search_active)
        else None
    )
    similar_active = similar_ref_asset is not None
    eff_similar_method = (
        similar_method if similar_method in ("clip", "siglip2", "phash") else "clip"
    )
    eff_similar_threshold = _parse_score(similar_threshold) if similar_active else None
    ranked_search_active = (search_active and effective_mode == "visual") or similar_active

    eff_min_sim = _parse_score(min_sim) if effective_mode == "visual" else None
    eff_top_k = 200
    if top_k is not None and top_k.strip():
        try:
            eff_top_k = max(1, min(10_000, int(top_k.strip())))
        except ValueError:
            eff_top_k = 200

    place = _parse_place(country, region, city)
    text_regex: str | None = None
    name_error: str | None = None
    if effective_mode == "text" and search_active:
        text_regex, name_error = _clean_name_regex(effective_q)
    text_search_ready = bool(effective_mode == "text" and text_regex)
    excluded_folders = list_excluded_folders(conn)
    view_mode = "fs" if view == "fs" else "grid"
    selected_folder = (
        _normalize_folder(folder) if (view_mode == "fs" or folder is not None) else None
    )
    include_subfolders = subfolders != "0"
    effective_folder = (
        (selected_folder if selected_folder is not None else "")
        if view_mode == "fs"
        else selected_folder
    )
    files = _file_filter(
        None,
        None,
        excluded_folders,
        folder=effective_folder,
        folder_recursive=include_subfolders,
    )
    page = max(1, page)
    is_range = range_start is not None and range_end is not None
    is_partial = partial == "1" and not is_range
    if is_range:
        assert range_start is not None and range_end is not None
        lo = max(0, min(range_start, range_end))
        hi = max(0, max(range_start, range_end))
        offset = lo
        fetch_limit = hi - lo + 1
    else:
        offset = (page - 1) * _PAGE_SIZE
        # Fetch one extra row so infinite-scroll requests know whether another
        # page follows without running a COUNT over the whole library each time.
        fetch_limit = _PAGE_SIZE + 1
    count_total: Callable[[], int]
    fav_filter: bool | None = True if favorited == "1" else None
    dedup_enabled = dedupe != "0"

    sort_by_date = sort_by == "date"
    sort_parsed = None if sort_by_date else _parse_sort_by(sort_by)
    cursor = (
        _parse_cursor(cursor_dir, cursor_key, cursor_id)
        if (is_partial and not ranked_search_active and not text_search_ready and not sort_by_date)
        else None
    )
    # Normalize sort_by: use the canonical form when valid, None when malformed.
    # This prevents untrusted query text from being propagated into template links.
    canonical_sort_by: str | None = "date" if sort_by_date else None

    # Score map: asset_id → primary sort score; sim_map: visual cosine similarity;
    # snippet_map: FTS5 match snippet HTML.
    score_map: dict[int, float] = {}
    sim_map: dict[int, float] = {}
    sim_bits_map: dict[int, int] = {}
    snippet_map: dict[int, object] = {}
    search_error: str | None = None
    search_notice: dict[str, str] | None = None
    search_used_model: str = ""
    visual_top_k_applied: int | None = None

    # Parse descending flags; default to True (descending) when not explicitly "0".
    eff_desc = sort_desc != "0"

    # Score range is only meaningful when sorting by score; parse safely to float.
    eff_min = _parse_score(min_score) if sort_parsed else None
    eff_max = _parse_score(max_score) if sort_parsed else None

    # Build additional sort criteria (levels 2–4).
    extra_raw = [
        (sort_by_2, min_score_2, max_score_2, sort_desc_2),
        (sort_by_3, min_score_3, max_score_3, sort_desc_3),
        (sort_by_4, min_score_4, max_score_4, sort_desc_4),
    ]
    extra_criteria: list[tuple[str, float | None, float | None, bool]] = []
    # canonical forms for template use: (sort_by, min, max, descending)
    canonical_extra: list[tuple[str, float | None, float | None, bool]] = []
    for sb, mn, mx, sd in extra_raw:
        parsed = _parse_sort_by(sb)
        if parsed is None:
            break  # stop at the first empty/invalid level
        sid, vid, mkey = parsed
        eff_mn = _parse_score(mn)
        eff_mx = _parse_score(mx)
        eff_sd = sd != "0"
        extra_criteria.append((f"{sid}:{vid}:{mkey}", eff_mn, eff_mx, eff_sd))
        canonical_extra.append((f"{sid}:{vid}:{mkey}", eff_mn, eff_mx, eff_sd))

    all_score_criteria: list[SortCriterion] = []
    if sort_parsed is not None:
        scorer_id, variant_id, metric_key = sort_parsed
        canonical_sort_by = f"{scorer_id}:{variant_id}:{metric_key}"
        all_score_criteria.append(
            SortCriterion(scorer_id, variant_id, metric_key, eff_min, eff_max, eff_desc)
        )
        for sb_canon, eff_mn, eff_mx, eff_sd in extra_criteria:
            s_id, v_id, m_key = sb_canon.split(":")
            all_score_criteria.append(SortCriterion(s_id, v_id, m_key, eff_mn, eff_mx, eff_sd))

    # Determine whether we are in multi-sort mode.
    use_multi_sort = sort_parsed is not None and len(extra_criteria) > 0

    if similar_active:
        assert similar_ref_asset is not None
        from takeout_rater.clustering.similarity import find_similar_by_asset

        sim_rows = find_similar_by_asset(
            conn,
            similar_ref_asset.id,
            method=eff_similar_method,
            metric="cosine",
            threshold=eff_similar_threshold,
        )
        has_sql_filter = bool(
            fav_filter is not None or place is not None or files is not None or all_score_criteria
        )
        if has_sql_filter and sim_rows:
            allowed = list_matching_asset_ids(
                conn,
                favorited=fav_filter,
                place=place,
                files=files,
                score_criteria=all_score_criteria or None,
            )
            sim_rows = [r for r in sim_rows if int(r["asset_id"]) in allowed]

        if not sim_rows:
            assets = []
            count_total = lambda: 0  # noqa: E731
        elif sort_by_date or all_score_criteria:
            cand_id_list = [int(r["asset_id"]) for r in sim_rows]
            assets, sim_total, score_map = list_assets_from_ids(
                conn,
                cand_id_list,
                sort_by_date=sort_by_date,
                sort_desc=eff_desc,
                score_criteria=all_score_criteria or None,
                limit=fetch_limit,
                offset=offset,
            )
            score_by_id = {int(r["asset_id"]): r["score"] for r in sim_rows}
            if eff_similar_method == "phash":
                sim_bits_map = {a.id: int(score_by_id[a.id]) for a in assets if a.id in score_by_id}
            else:
                sim_map = {
                    a.id: round(float(score_by_id[a.id]), 3) for a in assets if a.id in score_by_id
                }
            count_total = lambda _t=sim_total: _t  # noqa: E731
        else:
            page_rows = sim_rows[offset : offset + fetch_limit]
            ordered_ids = [int(r["asset_id"]) for r in page_rows]
            by_id = get_assets_by_ids(conn, ordered_ids)
            assets = [by_id[aid] for aid in ordered_ids if aid in by_id]
            if eff_similar_method == "phash":
                sim_bits_map = {
                    int(r["asset_id"]): int(r["score"])
                    for r in page_rows
                    if int(r["asset_id"]) in by_id
                }
            else:
                sim_map = {
                    int(r["asset_id"]): round(float(r["score"]), 3)
                    for r in page_rows
                    if int(r["asset_id"]) in by_id
                }
            n_sim = len(sim_rows)
            count_total = lambda _t=n_sim: _t  # noqa: E731
    elif ranked_search_active and effective_mode == "visual":
        import numpy as np

        from takeout_rater.api.search import _get_search_index, _resolve_model
        from takeout_rater.db.queries import CLIP_L14_MODEL_KEY
        from takeout_rater.embeddings import search_backbones

        model_key = _resolve_model(request, conn, search_model)
        search_used_model = model_key
        if (
            model_key != CLIP_L14_MODEL_KEY
            and not search_backbones.get_backbone(model_key).available()
        ):
            search_error = f"{model_key} is not installed (SigLIP 2 needs open-clip-torch>=2.31)."
            assets = []
            count_total = lambda: 0  # noqa: E731
        else:
            index = _get_search_index(request, conn, model_key)
            if index is None:
                label = search_backbones.get_backbone(model_key).label
                search_notice = {
                    "text": f"No {label} embeddings computed yet. Run Rescan on the Jobs page to compute embeddings.",
                    "href": "/jobs#card-rescan",
                    "link_label": "Open Jobs →",
                }
                assets = []
                count_total = lambda: 0  # noqa: E731
            else:
                try:
                    query_vec = search_backbones.encode_text(model_key, search_query)
                except Exception as exc:  # noqa: BLE001
                    search_error = f"Visual search failed: {exc}"
                    assets = []
                    count_total = lambda: 0  # noqa: E731
                else:
                    if query_vec.shape[0] != index.embeddings.shape[1]:
                        search_error = (
                            f"Embedding dimension mismatch for {model_key}; recompute embeddings."
                        )
                        assets = []
                        count_total = lambda: 0  # noqa: E731
                    else:
                        cand_ids = index.asset_ids
                        cand_scores = index.embeddings @ query_vec.astype(np.float32)

                        has_sql_filter = bool(
                            fav_filter is not None
                            or place is not None
                            or files is not None
                            or all_score_criteria
                        )
                        if has_sql_filter:
                            allowed = list_matching_asset_ids(
                                conn,
                                favorited=fav_filter,
                                place=place,
                                files=files,
                                score_criteria=all_score_criteria or None,
                            )
                            if allowed:
                                mask = np.fromiter(
                                    (int(aid) in allowed for aid in cand_ids),
                                    dtype=bool,
                                    count=cand_ids.shape[0],
                                )
                                cand_ids = cand_ids[mask]
                                cand_scores = cand_scores[mask]
                            else:
                                cand_ids = np.empty(0, dtype=np.int64)
                                cand_scores = np.empty(0, dtype=np.float32)

                        if eff_min_sim is not None and cand_scores.shape[0] > 0:
                            sim_mask = (
                                cand_scores < float(eff_min_sim)
                                if invert_active
                                else cand_scores >= float(eff_min_sim)
                            )
                            cand_ids = cand_ids[sim_mask]
                            cand_scores = cand_scores[sim_mask]

                        rank_scores = cand_scores if invert_active else -cand_scores
                        n_cand = int(cand_scores.shape[0])
                        if n_cand == 0:
                            assets = []
                            count_total = lambda: 0  # noqa: E731
                        elif sort_by_date or all_score_criteria:
                            # Explicit date/score sort: cap to top_k when no min_sim is set so
                            # low-similarity unrelated photos don't dominate the result list.
                            if eff_min_sim is None and n_cand > eff_top_k:
                                top_idx = np.argpartition(rank_scores, eff_top_k - 1)[:eff_top_k]
                                top_idx = top_idx[np.argsort(rank_scores[top_idx], kind="stable")]
                                cand_ids = cand_ids[top_idx]
                                cand_scores = cand_scores[top_idx]
                                visual_top_k_applied = eff_top_k
                            sim_lookup = {
                                int(aid): round(float(sc), 3)
                                for aid, sc in zip(cand_ids, cand_scores, strict=True)
                            }
                            assets, visual_total, score_map = list_assets_from_ids(
                                conn,
                                [int(aid) for aid in cand_ids],
                                sort_by_date=sort_by_date,
                                sort_desc=eff_desc,
                                score_criteria=all_score_criteria or None,
                                limit=fetch_limit,
                                offset=offset,
                            )
                            sim_map = {a.id: sim_lookup[a.id] for a in assets if a.id in sim_lookup}
                            count_total = lambda _t=visual_total: _t  # noqa: E731
                        else:
                            end = min(n_cand, offset + fetch_limit)
                            if offset >= n_cand:
                                page_indices = np.empty(0, dtype=np.int64)
                            else:
                                top_idx = (
                                    np.argpartition(rank_scores, end - 1)[:end]
                                    if end < n_cand
                                    else np.arange(n_cand)
                                )
                                top_idx = top_idx[np.argsort(rank_scores[top_idx], kind="stable")]
                                page_indices = top_idx[offset:end]
                            ordered_ids = [int(cand_ids[i]) for i in page_indices]
                            by_id = get_assets_by_ids(conn, ordered_ids)
                            assets = [by_id[aid] for aid in ordered_ids if aid in by_id]
                            sim_map = {
                                int(cand_ids[i]): round(float(cand_scores[i]), 3)
                                for i in page_indices
                                if int(cand_ids[i]) in by_id
                            }
                            count_total = lambda _t=n_cand: _t  # noqa: E731
    elif text_search_ready:
        assert text_regex is not None
        from takeout_rater.api.search import _snippet_html

        if (
            not invert_active
            and effective_fields == ("ocr",)
            and get_ocr_stats(conn)["processed"] == 0
        ):
            search_notice = {
                "text": "No photos have been read by OCR yet. Run OCR on the Jobs page to make text searchable.",
                "href": "/jobs#card-ocr",
                "link_label": "Run OCR on Jobs →",
            }
            assets = []
            count_total = lambda: 0  # noqa: E731
        elif (
            not invert_active
            and effective_fields == ("captions",)
            and get_caption_stats(conn)["captioned"] == 0
        ):
            search_notice = {
                "text": "No photos have captions yet. Run Auto-Captioning on the Jobs page first.",
                "href": "/jobs#card-caption",
                "link_label": "Run Captioning on Jobs →",
            }
            assets = []
            count_total = lambda: 0  # noqa: E731
        elif (
            not invert_active
            and effective_fields == ("metadata",)
            and get_metadata_stats(conn)["indexed"] == 0
        ):
            search_notice = {
                "text": "No photo metadata has been indexed yet. Run Rescan on the Jobs page to index EXIF, PNGInfo, and sidecar JSON.",
                "href": "/jobs#card-rescan",
                "link_label": "Run Rescan on Jobs →",
            }
            assets = []
            count_total = lambda: 0  # noqa: E731
        else:
            assets, text_total, score_map, raw_snippets = search_text_composed(
                conn,
                text_regex,
                effective_fields,
                invert=invert_active,
                dedupe=dedup_enabled,
                favorited=fav_filter,
                place=place,
                files=files,
                sort_desc=eff_desc,
                score_criteria=all_score_criteria or None,
                limit=fetch_limit,
                offset=offset,
            )
            snippet_map = {aid: _snippet_html(s) for aid, s in raw_snippets.items() if s}
            count_total = lambda _t=text_total: _t  # noqa: E731
    elif sort_parsed is not None:
        scorer_id, variant_id, metric_key = sort_parsed
        if use_multi_sort:
            asset_score_pairs = list_assets_multi_sort(
                conn,
                all_score_criteria,
                limit=fetch_limit,
                offset=offset,
                favorited=fav_filter,
                place=place,
                files=files,
            )
            assets = [a for a, _ in asset_score_pairs]
            score_map = {a.id: s for a, s in asset_score_pairs}
            count_total = partial_fn(
                count_assets_multi_sort,
                conn,
                all_score_criteria,
                favorited=fav_filter,
                place=place,
                files=files,
            )
        else:
            asset_score_pairs = list_assets_by_score(
                conn,
                scorer_id,
                metric_key,
                variant_id=variant_id,
                limit=fetch_limit,
                offset=offset,
                cursor=cursor if cursor is not None and cursor.key is not None else None,
                descending=eff_desc,
                favorited=fav_filter,
                place=place,
                files=files,
                min_score=eff_min,
                max_score=eff_max,
            )
            assets = [a for a, _ in asset_score_pairs]
            score_map = {a.id: s for a, s in asset_score_pairs}
            count_total = partial_fn(
                count_assets_with_score,
                conn,
                scorer_id,
                metric_key,
                variant_id=variant_id,
                favorited=fav_filter,
                place=place,
                files=files,
                min_score=eff_min,
                max_score=eff_max,
            )
    elif dedup_enabled:
        date_order = (
            "taken_at ASC, id ASC" if (sort_by_date and not eff_desc) else "taken_at DESC, id DESC"
        )
        assets = list_assets_deduped(
            conn,
            limit=fetch_limit,
            offset=offset,
            order_by=date_order,
            cursor=cursor,
            favorited=fav_filter,
            place=place,
            files=files,
        )
        count_total = partial_fn(
            count_assets_deduped, conn, favorited=fav_filter, place=place, files=files
        )
    else:
        date_order = (
            "taken_at ASC, id ASC" if (sort_by_date and not eff_desc) else "taken_at DESC, id DESC"
        )
        assets = list_assets(
            conn,
            limit=fetch_limit,
            offset=offset,
            order_by=date_order,
            cursor=cursor,
            favorited=fav_filter,
            place=place,
            files=files,
        )
        count_total = partial_fn(count_assets, conn, favorited=fav_filter, place=place, files=files)

    if is_range:
        return JSONResponse({"asset_ids": [a.id for a in assets]})

    if (
        cursor is not None
        and cursor.direction == "before"
        and not use_multi_sort
        and not ranked_search_active
        and not text_search_ready
    ):
        # "before" pages end where the requested page's successor starts, so a
        # next page always exists; the extra row (if any) is at the front.
        has_more = True
        assets = assets[-_PAGE_SIZE:]
    else:
        has_more = len(assets) > _PAGE_SIZE
        assets = assets[:_PAGE_SIZE]
    thumb_v = _thumb_versions(request.app.state.thumbs_dir, [a.id for a in assets])

    if is_partial:
        templates = request.app.state.templates
        return templates.TemplateResponse(
            "browse_partial.html",
            {
                "request": request,
                "assets": assets,
                "page": page,
                "has_more": has_more,
                "score_map": score_map,
                "sim_map": sim_map,
                "sim_bits_map": sim_bits_map,
                "snippet_map": snippet_map,
                "thumb_v": thumb_v,
            },
        )

    total = count_total()
    total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
    if total and page > total_pages:
        # E.g. a reload after excluding a folder made the list shorter.
        return RedirectResponse(str(request.url.include_query_params(page=total_pages)))

    # Build sort options from registered scorer specs, but only include
    # metrics that actually have scored results from a completed run.
    available_triples = list_available_score_metrics_with_variants(conn)
    spec_by_id = {spec.scorer_id: spec for spec in list_specs()}
    variant_by_key = {
        (spec.scorer_id, v.variant_id): v for spec in list_specs() for v in spec.variants
    }
    sort_options = []
    for scorer_id, variant_id, metric_key in sorted(available_triples):
        spec = spec_by_id.get(scorer_id)
        if spec is None:
            continue
        variant = variant_by_key.get((scorer_id, variant_id))
        metric = next(
            (m for m in spec.metrics_for_variant(variant_id) if m.key == metric_key), None
        )
        if metric is None:
            continue
        value = f"{scorer_id}:{variant_id}:{metric_key}"
        v_name = variant.display_name if variant else variant_id
        label = f"{spec.display_name} – {v_name} – {metric.display_name}"
        sort_options.append((value, label))

    # Load saved presets for the toolbar
    presets = list_view_presets(conn)

    # When sorting by score, also fetch the total indexed count so the
    # template can distinguish "no indexed photos" from "no scored photos".
    total_indexed = count_assets(conn) if sort_parsed is not None and total == 0 else None

    # Place filter facets: countries always, regions/cities
    # for the selected country.  ``places_total`` = 0 hides the section.
    place_facets: dict = {}
    has_geotagged = False
    places_total = count_asset_places(conn)
    if not places_total:
        has_geotagged = (
            conn.execute(
                "SELECT 1 FROM assets WHERE geo_lat != 0 OR geo_lon != 0"
                " OR geo_exif_lat != 0 OR geo_exif_lon != 0 LIMIT 1"
            ).fetchone()
            is not None
        )
    if places_total:
        place_facets = list_place_facets(
            conn,
            country_code=place.country_code if place else None,
            admin1=place.admin1 if place else None,
        )

    templates = request.app.state.templates
    return templates.TemplateResponse(
        "browse.html",
        {
            "request": request,
            "assets": assets,
            "page": page,
            "page_size": _PAGE_SIZE,
            "total_pages": total_pages,
            "total": total,
            "total_indexed": total_indexed,
            "favorited": favorited,
            "sort_by": canonical_sort_by,
            "sort_desc": eff_desc,
            "sort_options": sort_options,
            "score_map": score_map,
            "sim_map": sim_map,
            "sim_bits_map": sim_bits_map,
            "snippet_map": snippet_map,
            "thumb_v": thumb_v,
            "min_score": eff_min,
            "max_score": eff_max,
            # Extra sort criteria passed as a list of (sort_by, min, max, descending) tuples
            # so the template can render them without index-specific variable names.
            "extra_sort_criteria": canonical_extra,
            "presets": presets,
            # dedupe is only actively applied when not sorting by score metric or ranked search
            "dedupe": dedup_enabled and sort_parsed is None and not ranked_search_active,
            "search_query": effective_q,
            "search_mode": effective_mode,
            "search_fields": list(effective_fields),
            "all_text_fields": list(ALL_TEXT_SEARCH_FIELDS),
            "search_invert": invert_active,
            "search_model": search_model,
            "search_used_model": search_used_model,
            "search_active": search_active,
            "ranked_search_active": ranked_search_active,
            "search_error": search_error or name_error,
            "search_notice": search_notice,
            "min_sim": eff_min_sim,
            "top_k": eff_top_k,
            "visual_top_k_applied": visual_top_k_applied,
            "name_regex": (
                effective_q
                if (effective_mode == "text" and effective_fields == ("filename",))
                else ""
            ),
            "name_not": invert_active,
            "name_error": name_error,
            "excluded_folders": excluded_folders,
            "filters_active": bool(files or place or fav_filter or search_active or similar_active),
            "similar_active": similar_active,
            "similar_ref_asset": similar_ref_asset,
            "similar_method": eff_similar_method,
            "similar_threshold": eff_similar_threshold,
            "place": place,
            "place_facets": place_facets,
            "places_total": places_total,
            "has_geotagged": has_geotagged,
            "view_mode": view_mode,
            "selected_folder": selected_folder or "",
            "include_subfolders": include_subfolders,
            "fs_root_label": (
                photos_root.name if photos_root is not None and photos_root.name else "Library"
            ),
        },
    )


@router.get("/assets/{asset_id}", response_class=HTMLResponse)
def asset_detail(
    asset_id: int,
    request: Request,
    partial: str = "0",
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
    photos_root: Path | None = Depends(_get_photos_root),  # noqa: B008
) -> HTMLResponse:
    """Render the detail page for a single asset.

    Query parameters:
    - ``partial``: ``"1"`` to return only the detail fragment (for the
      lightbox panel); ``"0"`` (default) to return the full page.
    """
    asset: AssetRow | None = get_asset_by_id(conn, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found")

    scores = get_asset_scores(conn, asset_id)

    # Collect alias paths — other locations in the Takeout archive where this
    # exact binary file also appears (stored in asset_paths after dedup).
    alias_paths: list[str] = get_asset_alias_paths(conn, asset_id)

    # Prefer DB-stored metadata (populated at import/rescan) to avoid hitting
    # original files on disk; fall back to reading disk for pre-v5 assets.
    stored_meta = get_asset_metadata(conn, asset_id)
    if stored_meta is not None:
        sidecar_json = stored_meta["sidecar_json"]
        exif_data = stored_meta["exif_json"]
        pnginfo_entries = deserialize_pnginfo(stored_meta["pnginfo_json"])
    else:
        sidecar_json = _read_sidecar_json(photos_root, asset)
        exif_data, pnginfo_entries = _read_image_metadata(photos_root, asset)
    pnginfo_entries = enrich_pnginfo_entries(pnginfo_entries)
    exif_parsed_params = extract_sd_params_from_exif(exif_data)

    # Load pHash for the asset (used in both partial and full views).
    phash_row = get_phash(conn, asset_id)
    phash_hex: str | None = phash_row["phash_hex"] if phash_row else None
    phash_lines = _format_phash_lines(phash_hex)

    place = get_asset_place(conn, asset_id)
    ocr_row = get_ocr_text(conn, asset_id)
    caption_row = get_asset_caption(conn, asset_id)
    thumbs_dir = getattr(request.app.state, "thumbs_dir", None)
    faces, faces_json = _prepare_asset_faces(conn, asset, thumbs_dir)

    try:
        is_queued_delete = (
            conn.execute(
                "SELECT 1 FROM deletion_candidates WHERE asset_id = ?", (asset_id,)
            ).fetchone()
            is not None
        )
    except sqlite3.OperationalError:
        is_queued_delete = False

    lock = getattr(request.app.state, "delete_runner_lock", None)
    inflight_set = getattr(request.app.state, "delete_inflight_ids", None)
    if inflight_set is None:
        is_inflight_delete = False
    elif lock is not None:
        with lock:
            is_inflight_delete = asset_id in inflight_set
    else:
        is_inflight_delete = asset_id in inflight_set

    templates = request.app.state.templates
    ctx = {
        "place": place,
        "request": request,
        "asset": asset,
        "scores": scores,
        "alias_paths": alias_paths,
        "sidecar_json": sidecar_json,
        "exif_data": exif_data,
        "exif_parsed_params": exif_parsed_params,
        "pnginfo_entries": pnginfo_entries,
        "phash_hex": phash_hex,
        "phash_lines": phash_lines,
        "faces": faces,
        "faces_json": faces_json,
        "ocr": ocr_row,
        "caption": caption_row,
        "excluded_folders": list_excluded_folders(conn),
        "is_queued_delete": is_queued_delete,
        "is_inflight_delete": is_inflight_delete,
    }
    if partial == "1":
        return templates.TemplateResponse("detail_partial.html", ctx)
    return templates.TemplateResponse("detail.html", ctx)


# ---------------------------------------------------------------------------
# CLIP vocabulary matrix cache
# ---------------------------------------------------------------------------

_VOCAB_MATRIX_LOCK = __import__("threading").Lock()
_USER_TAGS_MATRIX_LOCK = __import__("threading").Lock()


def _encode_terms_for_model(
    terms: list[str],
    model_key: str,
) -> __import__("numpy").ndarray | None:  # type: ignore[name-defined]
    """Encode *terms* with CLIP or SigLIP 2 and return an L2-normalised float32 matrix."""
    try:
        import numpy as np
        import torch

        from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

        if model_key == SIGLIP2_MODEL_KEY:
            from takeout_rater.scoring.scorers.siglip2_backbone import get_siglip2_model

            model, _preprocess, tokenizer, device = get_siglip2_model()
        else:
            from takeout_rater.scoring.scorers.clip_backbone import get_clip_model

            model, _preprocess, tokenizer, device = get_clip_model()
    except ImportError:
        return None

    batch_size = 64
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(terms), batch_size):
            batch = terms[start : start + batch_size]
            tokens = tokenizer(batch).to(device)
            features = model.encode_text(tokens).float()
            features = features / features.norm(dim=-1, keepdim=True)
            vecs.append(features.cpu().numpy())

    return np.vstack(vecs).astype(np.float32)


def _get_vocab_matrix(
    request: Request,
    model_key: str,
    *,
    vocab: str = "small",
) -> tuple[__import__("numpy").ndarray, list[str]] | None:  # type: ignore[name-defined]
    """Return the cached ``(vocab_matrix, vocab_terms)`` pair for *vocab* and *model_key*."""
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY
    from takeout_rater.tagging.vocabularies import get_vocab_matrix as _load_disk_vocab_matrix

    # Preserve legacy app.state attributes for the default "small" vocabulary so
    # existing callers and tests injecting mock matrices keep working.
    if vocab == "small":
        attr = "siglip2_vocab_matrix" if model_key == SIGLIP2_MODEL_KEY else "clip_vocab_matrix"
        cached = getattr(request.app.state, attr, None)
        if cached is not None:
            return cached

    raw_cache = getattr(request.app.state, "vocab_matrices", None)
    cache_map: dict[tuple[str, str], tuple[object, list[str]]] = (
        raw_cache if isinstance(raw_cache, dict) else {}
    )
    cache_key = (vocab, model_key)
    if cache_key in cache_map:
        return cache_map[cache_key]  # type: ignore[return-value]

    with _VOCAB_MATRIX_LOCK:
        if vocab == "small":
            attr = "siglip2_vocab_matrix" if model_key == SIGLIP2_MODEL_KEY else "clip_vocab_matrix"
            cached = getattr(request.app.state, attr, None)
            if cached is not None:
                return cached
        raw_cache = getattr(request.app.state, "vocab_matrices", None)
        if not isinstance(raw_cache, dict):
            raw_cache = {}
            request.app.state.vocab_matrices = raw_cache
        cache_map = raw_cache
        if cache_key in cache_map:
            return cache_map[cache_key]  # type: ignore[return-value]

        result = _load_disk_vocab_matrix(
            vocab,
            model_key,
            _encode_terms_for_model,
            use_disk_cache=(vocab != "small"),
        )
        if result is None:
            return None
        cache_map[cache_key] = result
        if vocab == "small":
            attr = "siglip2_vocab_matrix" if model_key == SIGLIP2_MODEL_KEY else "clip_vocab_matrix"
            setattr(request.app.state, attr, result)
        return result


def _get_harvested_vocab_matrix(
    request: Request,
    conn: sqlite3.Connection,
    model_key: str,
) -> tuple[__import__("numpy").ndarray, list[str], int] | None:  # type: ignore[name-defined]
    """Return cached ``(matrix, terms, harvested_count)`` scoped to the active library & backbone."""
    from takeout_rater.tagging.harvest import harvest_library_terms

    lib_key = str(getattr(request.app.state, "db_path", "") or "")
    cache_key = (lib_key, model_key)
    raw_cache = getattr(request.app.state, "harvested_vocab_matrices", None)
    cache_map: dict[tuple[str, str], tuple[object, list[str], int]] = (
        raw_cache if isinstance(raw_cache, dict) else {}
    )
    if cache_key in cache_map:
        return cache_map[cache_key]  # type: ignore[return-value]

    with _VOCAB_MATRIX_LOCK:
        raw_cache = getattr(request.app.state, "harvested_vocab_matrices", None)
        if not isinstance(raw_cache, dict):
            raw_cache = {}
            request.app.state.harvested_vocab_matrices = raw_cache
        cache_map = raw_cache
        if cache_key in cache_map:
            return cache_map[cache_key]  # type: ignore[return-value]

        terms, harvested_count = harvest_library_terms(conn)
        matrix = _encode_terms_for_model(terms, model_key)
        if matrix is None:
            return None
        result = (matrix, terms, harvested_count)
        cache_map[cache_key] = result
        return result


def _get_clip_vocab_matrix(
    request: Request,
) -> tuple[__import__("numpy").ndarray, list[str]] | None:  # type: ignore[name-defined]
    """Return the cached ``(vocab_matrix, vocab_terms)`` pair for CLIP ViT-L/14."""
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

    return _get_vocab_matrix(request, CLIP_L14_MODEL_KEY)


def _get_user_tags_matrix(
    request: Request,
    user_tags: list[str],
    model_key: str | None = None,
) -> tuple[__import__("numpy").ndarray, list[str]] | None:  # type: ignore[name-defined]
    """Return the cached ``(matrix, terms)`` pair for user-defined tags.

    Cached separately per backbone on ``app.state.clip_user_tags_matrix`` and
    ``app.state.siglip2_user_tags_matrix``.  Invalidated by the tag management
    API whenever tags are added or removed.
    """
    if not user_tags:
        return None

    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    key = model_key or CLIP_L14_MODEL_KEY
    attr = "siglip2_user_tags_matrix" if key == SIGLIP2_MODEL_KEY else "clip_user_tags_matrix"
    tags_key = frozenset(user_tags)

    cached = getattr(request.app.state, attr, None)
    if cached is not None:
        cached_key, cached_matrix, cached_terms = cached
        if cached_key == tags_key:
            return (cached_matrix, cached_terms)

    with _USER_TAGS_MATRIX_LOCK:
        cached = getattr(request.app.state, attr, None)
        if cached is not None:
            cached_key, cached_matrix, cached_terms = cached
            if cached_key == tags_key:
                return (cached_matrix, cached_terms)

        terms = list(user_tags)
        matrix = _encode_terms_for_model(terms, key)
        if matrix is None:
            return None
        setattr(request.app.state, attr, (tags_key, matrix, terms))
        return (matrix, terms)


def _resolve_asset_embedding_backbone(
    conn: sqlite3.Connection,
    request: Request,
    asset_id: int,
    requested: str,
    *,
    require_text_model: bool = False,
) -> tuple[str, str, bytes | None, list[str]]:
    """Resolve ``auto`` | ``clip`` | ``siglip2`` for a single asset.

    Returns ``(short_name, model_key, blob_or_none, available_short_names)``.
    """
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY, get_image_embedding_for_asset
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    clip_blob = get_clip_embedding_for_asset(conn, asset_id)
    siglip2_blob = get_image_embedding_for_asset(conn, SIGLIP2_MODEL_KEY, asset_id)

    available: list[str] = []
    if siglip2_blob is not None:
        available.append("siglip2")
    if clip_blob is not None:
        available.append("clip")

    req = requested if requested in ("auto", "clip", "siglip2") else "auto"
    if req == "siglip2":
        return "siglip2", SIGLIP2_MODEL_KEY, siglip2_blob, available
    if req == "clip":
        return "clip", CLIP_L14_MODEL_KEY, clip_blob, available

    # Auto mode: prefer SigLIP 2 when this asset has a SigLIP 2 embedding
    # (and, when text encoding is needed, SigLIP 2 is installed or already cached).
    if siglip2_blob is not None:
        can_use_siglip2 = True
        if require_text_model and getattr(request.app.state, "siglip2_vocab_matrix", None) is None:
            from takeout_rater.scoring.scorers.siglip2_backbone import is_available as _s2_avail

            can_use_siglip2 = _s2_avail()
        if can_use_siglip2:
            return "siglip2", SIGLIP2_MODEL_KEY, siglip2_blob, available
    return "clip", CLIP_L14_MODEL_KEY, clip_blob, available


@router.get("/api/assets/{asset_id}/clip-words")
def get_clip_words(
    asset_id: int,
    request: Request,
    top_k: int = 20,
    model: str = "auto",
    mode: str | None = None,
    vocab: str | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
    photos_root: Path | None = Depends(_get_photos_root),  # noqa: B008
) -> JSONResponse:
    """Return the top-K tag-cloud words for *asset_id* using the configured tag source.

    The active source is controlled from the Semantics page (``config.json``)
    and can optionally be overridden per request via ``mode`` / ``vocab``:

    - ``mode="vocab"`` (default): compares stored CLIP/SigLIP 2 embedding
      against ``vocab`` (``"small"`` | ``"ram"`` | ``"openimages"``) + user tags.
    - ``mode="harvested"``: compares stored CLIP/SigLIP 2 embedding against
      terms harvested from this library's captions & AI prompts + base/user tags.
    - ``mode="tagger"``: returns calibrated tags from WD-EVA02-Large-Tagger-v3
      (stored in ``asset_tags`` or computed on demand for this photo).
    - ``mode="caption"``: extracts open-vocabulary keywords directly from this
      photo's stored Florence-2 caption and/or PNGInfo/EXIF prompt.
    """
    import numpy as np

    from takeout_rater.config import TAG_CLOUD_MODES, TAG_CLOUD_VOCABS, get_tag_cloud_settings
    from takeout_rater.db.queries import get_asset_tags
    from takeout_rater.tagging.harvest import extract_photo_keywords
    from takeout_rater.tagging.vocabularies import VOCAB_LABELS
    from takeout_rater.tagging.wd_tagger import (
        WD_TAGGER_MODEL_ID,
        tag_single_asset,
    )
    from takeout_rater.tagging.wd_tagger import (
        is_available as _wd_available,
    )

    top_k = max(1, min(top_k, 100))
    cfg = get_tag_cloud_settings()
    eff_mode = mode if (mode in TAG_CLOUD_MODES) else str(cfg["mode"])
    eff_vocab = vocab if (vocab in TAG_CLOUD_VOCABS) else str(cfg["vocab"])
    raw_thr = cfg.get("tagger_threshold", 0.35)
    tagger_thr = float(raw_thr) if isinstance(raw_thr, (int, float)) else 0.35

    # ── Mode 4: Open-vocabulary keywords from caption & AI prompt ──────────
    if eff_mode == "caption":
        asset = get_asset_by_id(conn, asset_id)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found")
        cap_row = get_asset_caption(conn, asset_id)
        cap_text = cap_row["caption"] if cap_row else None
        stored_meta = get_asset_metadata(conn, asset_id)
        if stored_meta is not None:
            exif_data = stored_meta["exif_json"]
            pnginfo_entries = deserialize_pnginfo(stored_meta["pnginfo_json"])
        else:
            exif_data, pnginfo_entries = _read_image_metadata(photos_root, asset)
        pnginfo_entries = enrich_pnginfo_entries(pnginfo_entries)
        exif_parsed_params = extract_sd_params_from_exif(exif_data)
        words = extract_photo_keywords(cap_text, pnginfo_entries, exif_parsed_params, top_k=top_k)
        return JSONResponse(
            {
                "words": words,
                "mode": "caption",
                "mode_label": "Caption & Prompt Keywords",
                "model": "caption",
                "available_models": [],
                "empty_hint": (
                    "No caption or AI prompt stored for this photo yet. "
                    "Run Auto-Captioning on the Jobs page."
                ),
            }
        )

    # ── Mode 3: Dedicated multi-label tagger (WD-EVA02-Large-Tagger-v3) ────
    if eff_mode == "tagger":
        asset = get_asset_by_id(conn, asset_id)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found")
        stored_tags = get_asset_tags(conn, asset_id, WD_TAGGER_MODEL_ID)
        if stored_tags is None:
            if not _wd_available():
                return JSONResponse(
                    {
                        "words": [],
                        "mode": "tagger",
                        "mode_label": "WD-EVA02 Tagger",
                        "model": "wd-eva02",
                        "available_models": [],
                        "error": "tagger_unavailable",
                        "empty_hint": "WD-EVA02 tagger requires torch, timm, and huggingface_hub.",
                    }
                )
            try:
                thumbs_dir = getattr(request.app.state, "thumbs_dir", None)
                stored_tags = tag_single_asset(
                    conn, asset_id, asset.relpath, photos_root, thumbs_dir
                )
            except Exception as exc:  # noqa: BLE001
                return JSONResponse(
                    {
                        "words": [],
                        "mode": "tagger",
                        "mode_label": "WD-EVA02 Tagger",
                        "model": "wd-eva02",
                        "available_models": [],
                        "error": f"tagger_failed: {exc}",
                        "empty_hint": f"Tagger failed: {exc}",
                    }
                )
        filtered = [
            {
                "word": t["word"],
                "score": round(float(t["score"]), 4),
                "category": t.get("category", "general"),
                "user_tag": False,
            }
            for t in (stored_tags or [])
            if float(t["score"]) >= tagger_thr
        ][:top_k]
        return JSONResponse(
            {
                "words": filtered,
                "mode": "tagger",
                "mode_label": f"WD-EVA02 Tagger (≥ {int(round(tagger_thr * 100))}%)",
                "model": "wd-eva02",
                "threshold": tagger_thr,
                "available_models": [],
                "empty_hint": (
                    f"No tags reached ≥ {int(round(tagger_thr * 100))}% confidence. "
                    "Lower the threshold on the Semantics page."
                ),
            }
        )

    # ── Modes 1 & 2: Embedding-based (CLIP / SigLIP 2) ─────────────────────
    short_name, model_key, blob, available = _resolve_asset_embedding_backbone(
        conn, request, asset_id, model, require_text_model=True
    )
    meta: dict[str, object] = {
        "model": short_name,
        "available_models": available,
        "mode": eff_mode,
        "vocab": eff_vocab if eff_mode == "vocab" else "harvested",
        "mode_label": (
            VOCAB_LABELS.get(eff_vocab, eff_vocab)
            if eff_mode == "vocab"
            else "Library-harvested vocabulary"
        ),
    }
    if blob is None:
        return JSONResponse({"words": [], "error": "no_embedding", **meta})

    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    if eff_mode == "harvested":
        try:
            harv = _get_harvested_vocab_matrix(request, conn, model_key)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"words": [], "error": f"vocab_error: {exc}", **meta})
        if harv is None:
            return JSONResponse({"words": [], "error": "clip_unavailable", **meta})
        vocab_matrix, vocab_terms, harvested_count = harv
        meta["harvested_count"] = harvested_count
        meta["mode_label"] = f"Library-harvested (+{harvested_count:,} terms)"
    else:
        try:
            if eff_vocab == "small" and model_key != SIGLIP2_MODEL_KEY:
                vocab_res = _get_clip_vocab_matrix(request)
            else:
                vocab_res = _get_vocab_matrix(request, model_key, vocab=eff_vocab)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"words": [], "error": f"vocab_error: {exc}", **meta})
        if vocab_res is None:
            return JSONResponse({"words": [], "error": "clip_unavailable", **meta})
        vocab_matrix, vocab_terms = vocab_res
        meta["vocab_size"] = len(vocab_terms)

    dim = int(vocab_matrix.shape[1])
    expected_bytes = dim * 4  # float32 = 4 bytes each
    if len(blob) != expected_bytes:
        return JSONResponse({"words": [], "error": "embedding_corrupt", **meta})

    image_vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    norm = float(np.linalg.norm(image_vec))
    if norm > 0:
        image_vec /= norm

    # Build combined matrix: active vocabulary + user-defined custom tags
    user_tags = list_clip_user_tags(conn)
    user_tag_set = set(user_tags)
    vocab_terms_set = set(vocab_terms)
    novel_user_tags = [t for t in user_tags if t not in vocab_terms_set]

    user_matrix_result = _get_user_tags_matrix(request, novel_user_tags, model_key=model_key)

    if user_matrix_result is not None:
        user_matrix, user_terms = user_matrix_result
        combined_matrix = np.vstack([vocab_matrix, user_matrix])
        combined_terms = vocab_terms + user_terms
    else:
        combined_matrix = vocab_matrix
        combined_terms = vocab_terms

    scores = combined_matrix @ image_vec  # shape (V,)
    top_k = min(top_k, len(combined_terms))
    ranked = np.argsort(-scores)[:top_k]

    words = [
        {
            "word": combined_terms[int(i)],
            "score": round(float(scores[i]), 4),
            "user_tag": combined_terms[int(i)] in user_tag_set,
        }
        for i in ranked
    ]
    return JSONResponse({"words": words, **meta})


@router.get("/api/assets/{asset_id}/similar")
def get_similar_assets(
    asset_id: int,
    request: Request,  # noqa: ARG001
    method: str = "clip",
    metric: str = "cosine",
    threshold: float | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return photos similar to this asset via CLIP embeddings or pHash.

    Query parameters:
    - ``method``: ``"clip"`` (default) or ``"phash"``.
    - ``metric``: For CLIP only — ``"cosine"`` (default), ``"euclidean"``, or
      ``"combined"``.  Ignored for pHash.
    - ``threshold``: Similarity / distance threshold.  Defaults per method:

      - clip/cosine:     0.85  (min cosine similarity, range 0–1)
      - clip/euclidean:  0.45  (max L2 distance, range 0–2)
      - clip/combined:   0.46  (max angular distance in radians, range 0–π)
      - phash:           20    (max Hamming distance in bits, range 0–256)

    Returns JSON::

        {
          "asset_id": <int>,
          "method": <str>,
          "metric": <str|null>,
          "results": [
            {"asset_id": <int>, "score": <float>,
             "taken_at": <int|null>, "filename": <str>},
            ...
          ]
        }

    ``score`` semantics depend on method/metric:
    - clip/cosine: cosine similarity (higher = more similar)
    - clip/euclidean: L2 distance (lower = more similar)
    - clip/combined: angular distance in radians (lower = more similar)
    - phash: Hamming distance in bits (lower = more similar)

    On error an ``"error"`` key is added: ``"no_embedding"`` or ``"no_phash"``.
    """
    from takeout_rater.clustering.similarity import find_similar_by_asset

    if method not in ("clip", "siglip2", "phash"):
        method = "clip"
    if metric not in ("cosine", "euclidean", "combined"):
        metric = "cosine"

    asset = get_asset_by_id(conn, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found")

    results = find_similar_by_asset(
        conn, asset_id, method=method, metric=metric, threshold=threshold
    )

    response_metric = metric if method in ("clip", "siglip2") else None
    base = {"asset_id": asset_id, "method": method, "metric": response_metric}

    if not results:
        # Distinguish "no data" from "no matches above threshold"
        if method == "phash":
            no_data = (
                conn.execute("SELECT 1 FROM phash WHERE asset_id = ?", (asset_id,)).fetchone()
                is None
            )
            if no_data:
                return JSONResponse({**base, "results": [], "error": "no_phash"})
        elif method == "siglip2":
            from takeout_rater.db.queries import get_image_embedding_for_asset
            from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

            if get_image_embedding_for_asset(conn, SIGLIP2_MODEL_KEY, asset_id) is None:
                return JSONResponse({**base, "results": [], "error": "no_embedding"})
        else:
            from takeout_rater.db.queries import (
                get_clip_embedding_for_asset as _gce,
            )

            if _gce(conn, asset_id) is None:
                return JSONResponse({**base, "results": [], "error": "no_embedding"})

    return JSONResponse({**base, "results": results})


@router.post("/api/search-by-image")
async def search_by_image(
    request: Request,  # noqa: ARG001
    file: UploadFile,
    method: str = "clip",
    metric: str = "cosine",
    threshold: float | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Find photos similar to an uploaded image via CLIP or pHash.

    The uploaded image is **not** stored in the database.  Use this endpoint
    to implement *search by image*: upload any reference image and find
    visually or semantically similar photos already in the library.

    Body: multipart/form-data with a ``file`` field containing an image.

    Query parameters:
    - ``method``: ``"clip"`` (default) or ``"phash"``.
    - ``metric``: For CLIP — ``"cosine"`` (default), ``"euclidean"``, or
      ``"combined"``.  Ignored for pHash.
    - ``threshold``: Similarity / distance threshold.  Same defaults as
      :func:`get_similar_assets`.

    Returns JSON in the same format as :func:`get_similar_assets`.
    """
    import io

    if method not in ("clip", "siglip2", "phash"):
        method = "clip"
    if metric not in ("cosine", "euclidean", "combined"):
        metric = "cosine"

    # Limit upload to 50 MB
    _MAX_BYTES = 50 * 1024 * 1024
    image_bytes = await file.read(_MAX_BYTES + 1)
    if len(image_bytes) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file too large (max 50 MB).")

    try:
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not open image: {exc}") from exc

    base = {"method": method, "metric": metric if method in ("clip", "siglip2") else None}

    if method == "phash":
        from takeout_rater.clustering.phash import (
            compute_dhash_from_image,
        )
        from takeout_rater.clustering.similarity import (
            find_similar_by_phash_hex,
        )

        try:
            phash_hex = compute_dhash_from_image(img)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"pHash computation failed: {exc}") from exc

        results = find_similar_by_phash_hex(conn, phash_hex, threshold=threshold)
        return JSONResponse({**base, "results": results})

    if method == "siglip2":
        import numpy as np

        from takeout_rater.clustering.similarity import find_similar_by_embedding
        from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY, encode_images

        try:
            vec = encode_images(SIGLIP2_MODEL_KEY, [img.convert("RGB")])[0]
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="SigLIP 2 dependencies not available. Install torch and open_clip.",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"SigLIP 2 embedding failed: {exc}"
            ) from exc

        ref_blob = np.asarray(vec, dtype="<f4").tobytes()
        results = find_similar_by_embedding(
            conn, ref_blob, metric=metric, threshold=threshold, model_key=SIGLIP2_MODEL_KEY
        )
        return JSONResponse({**base, "results": results})

    # CLIP path
    import struct

    try:
        import torch

        from takeout_rater.scoring.scorers.clip_backbone import (
            EMBEDDING_DIM,
            get_clip_model,
        )

        model, preprocess, _tokenizer, device = get_clip_model()
        img_rgb = img.convert("RGB")
        img_tensor = preprocess(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            features = model.encode_image(img_tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            vec = features.cpu().float().numpy().flatten()
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="CLIP dependencies not available. Install torch and open_clip.",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CLIP embedding failed: {exc}") from exc

    from takeout_rater.clustering.similarity import (
        find_similar_by_embedding,
    )

    ref_blob = struct.pack(f"{EMBEDDING_DIM}f", *vec)
    results = find_similar_by_embedding(conn, ref_blob, metric=metric, threshold=threshold)
    return JSONResponse({**base, "results": results})


@router.get("/api/assets/{asset_id}/clip-embedding")
def get_clip_embedding(
    asset_id: int,
    request: Request,
    model: str = "auto",
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return the raw image embedding (SigLIP 2 or CLIP) as a list of floats.

    Returns ``{"values": [...], "raw_values": [...], "dim": int,
    "model": "siglip2"|"clip", "available_models": [...]}`` or
    ``{"values": null, ...}`` when no embedding is stored.
    """
    import struct

    short_name, _model_key, blob, available = _resolve_asset_embedding_backbone(
        conn, request, asset_id, model, require_text_model=False
    )
    meta = {"model": short_name, "available_models": available}
    if blob is None or len(blob) == 0 or len(blob) % 4 != 0:
        return JSONResponse({"values": None, **meta})

    dim = len(blob) // 4
    expected_dim = 1152 if short_name == "siglip2" else 768
    if dim != expected_dim:
        return JSONResponse({"values": None, **meta})

    raw_values = list(struct.unpack(f"{dim}f", blob))
    vmin = min(raw_values)
    vmax = max(raw_values)
    span = vmax - vmin
    norm_values = [(v - vmin) / span for v in raw_values] if span > 0 else [0.5] * dim
    return JSONResponse(
        {
            "values": [round(v, 4) for v in norm_values],
            "raw_values": [round(v, 5) for v in raw_values],
            "dim": dim,
            **meta,
        }
    )


@router.post("/api/upload/analyze")
async def analyze_uploaded_image(
    request: Request,
    file: UploadFile,
    top_k: int = 20,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Compute EXIF, pHash, and CLIP data for an uploaded image without storing it.

    Nothing is written to the database.  Use this to populate the info tabs
    on the detail page when the user drops an arbitrary reference image.

    Body: multipart/form-data with a ``file`` field containing an image.

    Returns JSON::

        {
          "phash": <str|null>,           // 64-char dhash16 hex
          "exif":  <str|null>,           // pretty-printed JSON string
          "clip_embedding": <[float]|null>, // 768 values, min-max normalised
          "clip_words": <[{word, score, user_tag}]|null>  // null = model unavailable
        }
    """
    import io

    top_k = max(1, min(top_k, 100))

    _MAX_BYTES = 50 * 1024 * 1024
    image_bytes = await file.read(_MAX_BYTES + 1)
    if len(image_bytes) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file too large (max 50 MB).")

    try:
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not open image: {exc}") from exc

    result: dict[str, object] = {}

    # ── pHash ──────────────────────────────────────────────────────────────
    try:
        from takeout_rater.clustering.phash import compute_dhash_from_image

        result["phash"] = compute_dhash_from_image(img)
    except Exception:  # noqa: BLE001
        result["phash"] = None

    # ── EXIF & PNGInfo ─────────────────────────────────────────────────────
    exif_json = _extract_exif_from_image(img)
    result["exif"] = exif_json
    result["exif_parsed_params"] = extract_sd_params_from_exif(exif_json)
    result["pnginfo"] = enrich_pnginfo_entries(_extract_pnginfo_from_image(img))

    # ── CLIP embedding + words ─────────────────────────────────────────────
    try:
        import numpy as np
        import torch

        from takeout_rater.scoring.scorers.clip_backbone import (
            EMBEDDING_DIM,
            get_clip_model,
        )

        model, preprocess, _tokenizer, device = get_clip_model()
        img_rgb = img.convert("RGB")
        img_tensor = preprocess(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            features = model.encode_image(img_tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            vec = features.cpu().float().numpy().flatten()

        # Min-max normalise to [0,1] for canvas rendering
        values = list(vec)
        vmin, vmax = min(values), max(values)
        span = vmax - vmin
        result["clip_embedding"] = (
            [round((v - vmin) / span, 4) for v in values] if span > 0 else [0.5] * EMBEDDING_DIM
        )
        result["clip_embedding_raw"] = [round(float(v), 5) for v in values]

        # CLIP words: reuse the same vocab/user-tag machinery as get_clip_words
        vocab = _get_clip_vocab_matrix(request)
        if vocab is not None:
            vocab_matrix, vocab_terms = vocab
            image_vec = np.array(vec, dtype=np.float32)
            norm = np.linalg.norm(image_vec)
            if norm > 0:
                image_vec = image_vec / norm

            user_tags = list_clip_user_tags(conn)
            user_tag_set = set(user_tags)
            vocab_terms_set = set(vocab_terms)
            novel_user_tags = [t for t in user_tags if t not in vocab_terms_set]
            user_matrix_result = _get_user_tags_matrix(request, novel_user_tags)

            if user_matrix_result is not None:
                combined_matrix = np.vstack([vocab_matrix, user_matrix_result[0]])
                combined_terms = vocab_terms + user_matrix_result[1]
            else:
                combined_matrix = vocab_matrix
                combined_terms = vocab_terms

            scores_arr = combined_matrix @ image_vec
            top_k_actual = min(top_k, len(combined_terms))
            ranked = np.argsort(-scores_arr)[:top_k_actual]
            result["clip_words"] = [
                {
                    "word": combined_terms[int(i)],
                    "score": round(float(scores_arr[i]), 4),
                    "user_tag": combined_terms[int(i)] in user_tag_set,
                }
                for i in ranked
            ]
        else:
            result["clip_words"] = None

    except ImportError:
        result["clip_embedding"] = None
        result["clip_words"] = None
    except Exception:  # noqa: BLE001
        result["clip_embedding"] = None
        result["clip_words"] = None

    return JSONResponse(result)


@router.get("/thumbs/{asset_id}")
def serve_thumbnail(
    asset_id: int,
    request: Request,
    v: str | None = None,
    thumbs_dir: Path = Depends(_get_thumbs_dir),  # noqa: B008
) -> FileResponse:
    """Serve the JPEG thumbnail for an asset.

    Returns 404 if the thumbnail has not been generated yet.

    Without ``v``, ``Cache-Control: no-cache`` is set so that browsers always
    revalidate against the server's ``ETag`` before using a cached thumbnail.
    Otherwise browsers apply heuristic freshness and can serve a stale cached
    thumbnail after a full database rebuild where the same asset ID maps to a
    completely different photo.

    With ``v`` equal to the file's current version (its mtime, see
    :func:`_thumb_versions`) the response is cacheable for a year: a rebuilt
    or regenerated thumbnail changes the version and therefore the URL.
    """
    thumb = thumb_path_for_id(thumbs_dir, asset_id)
    try:
        mtime_ns = thumb.stat().st_mtime_ns
    except OSError:
        raise HTTPException(
            status_code=404, detail=f"Thumbnail for asset {asset_id} not found"
        ) from None
    # A URL carrying the thumbnail's current version (see _thumb_versions)
    # names exactly this file, so the browser may keep it without asking
    # again.  Unversioned or stale URLs keep revalidating.
    if v is not None and v == format(mtime_ns, "x"):
        cache = "public, max-age=31536000, immutable"
    else:
        cache = "no-cache"
    return FileResponse(str(thumb), media_type="image/jpeg", headers={"Cache-Control": cache})


@router.get("/image/{asset_id}")
def serve_image(
    asset_id: int,
    request: Request,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
    photos_root: Path | None = Depends(_get_photos_root),  # noqa: B008
) -> FileResponse:
    """Serve the original full-size image for an asset.

    Falls back to the thumbnail if the original file is not accessible.
    Returns 404 if neither the original nor the thumbnail is available.
    """
    asset: AssetRow | None = get_asset_by_id(conn, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id} not found")

    if photos_root is not None and asset.relpath is not None:
        image_path = photos_root / asset.relpath
        if image_path.exists():
            media_type = asset.mime or "application/octet-stream"
            return FileResponse(
                str(image_path), media_type=media_type, headers={"Cache-Control": "no-cache"}
            )

    raise HTTPException(status_code=404, detail=f"Original image for asset {asset_id} not found")


@router.get("/api/timeline")
def get_timeline(
    request: Request,
    favorited: str | None = None,
    dedupe: str = "1",
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return the year range of photos available in the library.

    Query parameters mirror those of ``/assets`` so the timeline always reflects
    the currently active view filter.

    - ``favorited``: ``"1"`` to restrict to favorited assets.
    - ``dedupe``: ``"0"`` to include duplicate files; defaults to ``"1"``.

    Returns a JSON object with:
    - ``has_data``: ``false`` when no photos have ``taken_at`` metadata.
    - ``min_year``: integer – oldest year with photos.
    - ``max_year``: integer – newest year with photos.
    """
    min_ts, max_ts = get_taken_at_range(conn)
    if min_ts is None or max_ts is None:
        return JSONResponse({"has_data": False})

    min_year = datetime.datetime.fromtimestamp(min_ts, tz=datetime.UTC).year
    max_year = datetime.datetime.fromtimestamp(max_ts, tz=datetime.UTC).year

    return JSONResponse({"has_data": True, "min_year": min_year, "max_year": max_year})


@router.get("/api/timeline/seek")
def timeline_seek(
    request: Request,
    timestamp: int,
    favorited: str | None = None,
    dedupe: str = "1",
    country: str | None = None,
    region: str | None = None,
    city: str | None = None,
    name: str | None = None,
    name_not: str | None = None,
    view: str = "grid",
    folder: str | None = None,
    subfolders: str = "1",
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return the 1-based page number for the given Unix timestamp.

    Assets are sorted by ``taken_at DESC`` (newest first), so this counts the
    number of assets *newer* than *timestamp* and divides by the page size.

    Query parameters:
    - ``timestamp``: Unix timestamp (seconds) to seek to.
    - ``favorited``: ``"1"`` to restrict to favorited assets.
    - ``dedupe``: ``"0"`` to include duplicate files; defaults to ``"1"``.
    - ``country`` / ``region`` / ``city``: place filters, as on ``/assets``.
    - ``name`` / ``name_not``: filename filter, as on ``/assets``.
    - ``view`` / ``folder`` / ``subfolders``: filesystem folder filter, as on ``/assets``.

    Returns ``{"page": N}`` where *N* is the 1-based page that contains photos
    taken around the requested time.
    """
    fav_filter: bool | None = True if favorited == "1" else None
    dedup_enabled = dedupe != "0"
    effective_folder = (folder if folder is not None else "") if view == "fs" else folder

    count = count_assets_newer_than(
        conn,
        timestamp,
        favorited=fav_filter,
        place=_parse_place(country, region, city),
        files=_file_filter(
            _clean_name_regex(name)[0],
            name_not,
            list_excluded_folders(conn),
            folder=effective_folder,
            folder_recursive=(subfolders != "0"),
        ),
        deduped=dedup_enabled,
    )
    page = max(1, count // _PAGE_SIZE + 1)
    return JSONResponse({"page": page})


@router.get("/api/places")
def get_places(
    country: str | None = None,
    region: str | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return place-name facets with photo counts.

    - Always: ``countries`` – ``[{"code", "name", "count"}]``.
    - With ``country`` (ISO code): ``regions`` and ``cities`` –
      ``[{"name", "count"}]``; ``cities`` is narrowed to ``region`` when given.
    - ``total``: number of photos with a place name.
    """
    place = _parse_place(country, region, None)
    facets = list_place_facets(
        conn,
        country_code=place.country_code if place else None,
        admin1=place.admin1 if place else None,
    )
    return JSONResponse({"total": count_asset_places(conn), **facets})
