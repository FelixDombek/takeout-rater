"""FastAPI router for asset listing, detail, thumbnail and image serving."""

from __future__ import annotations

import datetime
import json
import sqlite3
from collections.abc import Callable, Generator
from functools import partial as partial_fn
from pathlib import Path
from typing import Any

import regex
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from takeout_rater.db.queries import (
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
    get_asset_faces,
    get_asset_place,
    get_asset_scores,
    get_clip_embedding_for_asset,
    get_ocr_text,
    get_phash,
    get_taken_at_range,
    is_slow_name_regex,
    list_assets,
    list_assets_by_score,
    list_assets_deduped,
    list_assets_multi_sort,
    list_available_score_metrics_with_variants,
    list_clip_user_tags,
    list_excluded_folders,
    list_place_facets,
    list_view_presets,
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
    """Return the pretty-printed raw sidecar JSON for *asset*, or ``None``.

    Reads ``photos_root / asset.sidecar_relpath`` when both values are
    available and the file exists.  Returns ``None`` on any I/O or parse error
    so that the UI can gracefully degrade.
    """
    if photos_root is None or asset.sidecar_relpath is None:
        return None
    sidecar_path = photos_root / asset.sidecar_relpath
    try:
        raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not raw:
            return None
        return json.dumps(raw, indent=2, ensure_ascii=False)
    except (OSError, json.JSONDecodeError):
        return None


# Windows XP* EXIF tags are stored as UTF-16-LE byte strings.
_EXIF_UTF16LE_TAGS: frozenset[int] = frozenset(
    {
        0x9C9B,  # XPTitle
        0x9C9C,  # XPComment
        0x9C9D,  # XPAuthor
        0x9C9E,  # XPKeywords
        0x9C9F,  # XPSubject
    }
)
_EXIF_USER_COMMENT_TAG: int = 0x9286
_EXIF_PADDING_TAG: int = 0xEA1C
_EXTRA_EXIF_TAG_NAMES: dict[int, str] = {
    _EXIF_PADDING_TAG: "Padding",
}


def _decode_utf16_bytes(payload: bytes, *, default_endian: str = "le") -> str:
    """Decode UTF-16 *payload*, auto-detecting BOM or byte order when absent."""
    if not payload:
        return ""
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        trimmed = payload[: len(payload) - (len(payload) % 2)]
        return trimmed.decode("utf-16", errors="replace").rstrip("\x00")

    even_len = len(payload) - (len(payload) % 2)
    trimmed = payload[:even_len]
    if not trimmed:
        return ""

    even_nuls = sum(1 for b in trimmed[0::2] if b == 0)
    odd_nuls = sum(1 for b in trimmed[1::2] if b == 0)
    if even_nuls > odd_nuls:
        encoding = "utf-16-be"
    elif odd_nuls > even_nuls:
        encoding = "utf-16-le"
    else:
        encoding = "utf-16-be" if default_endian == "be" else "utf-16-le"
    return trimmed.decode(encoding, errors="replace").rstrip("\x00")


def _looks_like_utf16(data: bytes) -> str | None:
    """Return ``'utf-16-le'`` / ``'utf-16-be'`` if *data* looks like unprefixed UTF-16."""
    if len(data) < 4 or len(data) % 2 != 0:
        return None
    n_pairs = len(data) // 2
    evens = data[0::2]
    odds = data[1::2]
    even_nuls = sum(1 for b in evens if b == 0)
    odd_nuls = sum(1 for b in odds if b == 0)
    even_print = sum(1 for b in evens if b in (9, 10, 13) or 32 <= b <= 126)
    odd_print = sum(1 for b in odds if b in (9, 10, 13) or 32 <= b <= 126)
    if odd_nuls >= n_pairs * 0.6 and even_print >= n_pairs * 0.5:
        return "utf-16-le"
    if even_nuls >= n_pairs * 0.6 and odd_print >= n_pairs * 0.5:
        return "utf-16-be"
    return None


def _decode_exif_bytes(value: bytes, tag_id: int | None = None) -> str:
    """Decode raw EXIF bytes into a readable string (UTF-16, UserComment, or summary)."""
    if tag_id == _EXIF_PADDING_TAG:
        return f"<{len(value)} bytes padding>"

    if tag_id in _EXIF_UTF16LE_TAGS:
        return _decode_utf16_bytes(value, default_endian="le")

    if tag_id == _EXIF_USER_COMMENT_TAG and len(value) >= 8:
        prefix = value[:8]
        payload = value[8:]
        if prefix == b"UNICODE\x00":
            return _decode_utf16_bytes(payload, default_endian="be")
        if prefix == b"ASCII\x00\x00\x00":
            try:
                return payload.decode("utf-8").rstrip("\x00")
            except UnicodeDecodeError:
                return payload.decode("latin-1").rstrip("\x00")
        if prefix == b"JIS\x00\x00\x00\x00\x00":
            try:
                return payload.decode("shift_jis").rstrip("\x00")
            except UnicodeDecodeError:
                return payload.decode("utf-8", errors="replace").rstrip("\x00")
        if prefix == b"\x00\x00\x00\x00\x00\x00\x00\x00":
            return _decode_exif_bytes(payload, tag_id=None)

    if value.startswith((b"\xff\xfe", b"\xfe\xff")):
        return _decode_utf16_bytes(value, default_endian="le")

    utf16_enc = _looks_like_utf16(value)
    if utf16_enc is not None:
        return value.decode(utf16_enc, errors="replace").rstrip("\x00")

    stripped = value.rstrip(b"\x00")
    if not stripped:
        return f"<{len(value)} bytes padding>" if len(value) >= 16 else ""

    # Summarize opaque binary blobs (e.g. MakerNote, padding) instead of dumping NUL/control noise.
    non_printable = sum(1 for b in stripped if b < 32 and b not in (9, 10, 13))
    if len(value) >= 32 and (
        non_printable / len(stripped) > 0.25 or len(stripped) < len(value) * 0.25
    ):
        return f"<{len(value)} bytes binary>"

    try:
        return stripped.decode("utf-8")
    except UnicodeDecodeError:
        return stripped.decode("latin-1")


def _make_exif_serializable(value: Any, tag_id: int | None = None) -> Any:
    """Recursively convert a PIL EXIF value to a JSON-serialisable type."""
    if isinstance(value, bytes):
        return _decode_exif_bytes(value, tag_id=tag_id)
    if isinstance(value, str):
        return value.rstrip("\x00")
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_make_exif_serializable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _make_exif_serializable(v) for k, v in value.items()}
    try:
        return float(value) if hasattr(value, "numerator") else value
    except Exception:  # noqa: BLE001
        return str(value)


def _extract_exif_from_image(img: object) -> str | None:
    """Return pretty-printed EXIF JSON extracted from an already-open PIL Image.

    Returns ``None`` when no EXIF data is present or on any error.
    """
    try:
        from PIL import ExifTags
    except ImportError:
        return None

    def _tag_name(tid: int) -> str:
        return ExifTags.TAGS.get(tid) or _EXTRA_EXIF_TAG_NAMES.get(tid) or f"Tag_{tid:#06x}"

    try:
        exif = img.getexif()  # type: ignore[union-attr]
        if not exif:
            return None

        data: dict[str, object] = {}
        for tag_id, value in exif.items():
            data[_tag_name(tag_id)] = _make_exif_serializable(value, tag_id=tag_id)

        try:
            exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            if exif_ifd:
                section: dict[str, object] = {}
                for tag_id, value in exif_ifd.items():
                    section[_tag_name(tag_id)] = _make_exif_serializable(value, tag_id=tag_id)
                data["ExifIFD"] = section
        except Exception:  # noqa: BLE001
            pass

        try:
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if gps_ifd:
                section = {}
                for tag_id, value in gps_ifd.items():
                    section[ExifTags.GPSTAGS.get(tag_id, f"Tag_{tag_id:#06x}")] = (
                        _make_exif_serializable(value, tag_id=tag_id)
                    )
                data["GPSIFD"] = section
        except Exception:  # noqa: BLE001
            pass

        if not data:
            return None
        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return None


def _extract_pnginfo_from_image(img: object) -> list[dict[str, object]] | None:
    """Return PNG text-chunk metadata entries from an already-open PIL Image.

    Reads ``img.text`` (PNG ``tEXt``, ``zTXt``, and ``iTXt`` chunks — used by
    Automatic1111/Forge ``parameters``, ComfyUI ``prompt``/``workflow``, NovelAI
    metadata, and standard PNG comments).  JSON-valued chunks are pretty-printed
    and flagged with ``is_json=True`` for syntax highlighting; multi-line plain
    text chunks are preserved verbatim.  Returns ``None`` when no non-empty PNG
    text metadata is present.
    """
    raw_text = getattr(img, "text", None)
    if not isinstance(raw_text, dict) or not raw_text:
        return None

    entries: list[dict[str, object]] = []
    for raw_key, raw_val in raw_text.items():
        key = str(raw_key).strip()
        val_str = str(raw_val)
        stripped = val_str.strip()
        if not key or not stripped:
            continue
        is_json = False
        formatted = val_str
        if stripped[0] in ("{", "["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (dict, list)):
                    formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
                    is_json = True
            except (ValueError, TypeError):
                pass
        entries.append({"key": key, "value": formatted, "is_json": is_json})

    return entries or None


def _read_image_metadata(
    photos_root: Path | None, asset: AssetRow
) -> tuple[str | None, list[dict[str, object]] | None]:
    """Return ``(exif_json, pnginfo_entries)`` read in one pass from *asset*'s file."""
    if photos_root is None or asset.relpath is None:
        return None, None
    image_path = photos_root / asset.relpath
    if not image_path.exists():
        return None, None
    try:
        from PIL import Image
    except ImportError:
        return None, None

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass

    from takeout_rater.indexing.thumbnailer import allow_large_local_images

    allow_large_local_images()
    try:
        with Image.open(image_path) as img:
            return _extract_exif_from_image(img), _extract_pnginfo_from_image(img)
    except Exception:  # noqa: BLE001
        return None, None


def _read_exif_data(photos_root: Path | None, asset: AssetRow) -> str | None:
    """Return a pretty-printed JSON string of all EXIF data for *asset*, or ``None``.

    Reads EXIF tags from the original image file using Pillow, including the
    main IFD, EXIF sub-IFD, and GPS sub-IFD.  Tag IDs are resolved to their
    human-readable names where possible.  Returns ``None`` on any error so
    that the UI can gracefully degrade.
    """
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


def _file_filter(
    name_regex: str | None, name_not: str | None, excluded_folders: list[str]
) -> FileFilter | None:
    """Build the :class:`FileFilter` for the browse queries (``None`` when unset)."""
    ff = FileFilter(name_regex, name_not == "1", exclude_folders=bool(excluded_folders))
    return None if ff.is_empty() else ff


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
    name: str | None = None,
    name_not: str | None = None,
    partial: str = "0",
    cursor_dir: str | None = None,
    cursor_key: str | None = None,
    cursor_id: int | None = None,
    range_start: int | None = None,
    range_end: int | None = None,
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> Response:
    """Render the browse page with paginated asset thumbnails.

    Photos in folders on the excluded list (see ``/api/excluded-folders``) are
    always left out.

    Query parameters:
    - ``page``: 1-based page number (default 1).
    - ``favorited``: ``"1"`` to show only favorited assets.
    - ``sort_by``: ``"scorer_id:variant_id:metric_key"`` to sort by a score metric
      (e.g. ``"blur:default:sharpness"``).  Only scored assets are shown.
    - ``min_score`` / ``max_score``: Inclusive score range for the primary
      sort metric.  Blank or non-numeric values are silently ignored.
    - ``sort_desc``: ``"1"`` (default) to sort descending; ``"0"`` for ascending.
    - ``sort_by_2`` … ``sort_by_4``: Optional secondary / tertiary / quaternary
      sort metrics, each in ``"scorer_id:variant_id:metric_key"`` form.  Each can
      have its own ``min_score_N`` / ``max_score_N`` range filter and
      ``sort_desc_N`` direction flag.
      Secondary+ criteria use LEFT JOINs: assets without a secondary score still
      appear, sorted last.
    - ``dedupe``: ``"1"`` (default) to hide exact duplicate files (same SHA-256
      content hash); ``"0"`` to show all physical copies.
    - ``country`` / ``region`` / ``city``: Optional place filters (ISO country
      code, first-level region name, city name) matched against
      ``asset_places``.  Only geotagged photos with a looked-up place match.
    - ``name``: regular expression searched in the filename, ignoring
      case.  ``name_not=1`` shows the files that do not match instead.  An
      invalid expression is ignored and reported in the sidebar.
    - ``partial``: ``"1"`` to return only a card fragment (for infinite scroll
      fetch requests); ``"0"`` (default) to return the full page.
    - ``cursor_dir`` / ``cursor_key`` / ``cursor_id``: optional keyset position
      (see :class:`PageCursor`) for partial requests.  ``after`` + the last
      card of page N-1, or ``before`` + the first card of page N+1, return
      page N without stepping over all earlier rows.  ``cursor_key`` is the
      card's sort value (``taken_at`` or score; empty for no date).  Ignored
      for multi-level sorts, which always use ``page``.
    """
    place = _parse_place(country, region, city)
    name_regex, name_error = _clean_name_regex(name)
    excluded_folders = list_excluded_folders(conn)
    files = _file_filter(name_regex, name_not, excluded_folders)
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

    sort_parsed = _parse_sort_by(sort_by)
    cursor = _parse_cursor(cursor_dir, cursor_key, cursor_id) if is_partial else None
    # Normalize sort_by: use the canonical form when valid, None when malformed.
    # This prevents untrusted query text from being propagated into template links.
    canonical_sort_by: str | None = None

    # Score map: asset_id → score value (populated when sorting by score)
    score_map: dict[int, float] = {}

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

    # Determine whether we are in multi-sort mode.
    use_multi_sort = sort_parsed is not None and len(extra_criteria) > 0

    if sort_parsed is not None:
        scorer_id, variant_id, metric_key = sort_parsed
        canonical_sort_by = f"{scorer_id}:{variant_id}:{metric_key}"

        if use_multi_sort:
            criteria = [
                SortCriterion(scorer_id, variant_id, metric_key, eff_min, eff_max, eff_desc)
            ]
            for sb_canon, eff_mn, eff_mx, eff_sd in extra_criteria:
                s_id, v_id, m_key = sb_canon.split(":")
                criteria.append(SortCriterion(s_id, v_id, m_key, eff_mn, eff_mx, eff_sd))

            asset_score_pairs = list_assets_multi_sort(
                conn,
                criteria,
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
                criteria,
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
        assets = list_assets_deduped(
            conn,
            limit=fetch_limit,
            offset=offset,
            cursor=cursor,
            favorited=fav_filter,
            place=place,
            files=files,
        )
        count_total = partial_fn(
            count_assets_deduped, conn, favorited=fav_filter, place=place, files=files
        )
    else:
        assets = list_assets(
            conn,
            limit=fetch_limit,
            offset=offset,
            cursor=cursor,
            favorited=fav_filter,
            place=place,
            files=files,
        )
        count_total = partial_fn(count_assets, conn, favorited=fav_filter, place=place, files=files)

    if is_range:
        return JSONResponse({"asset_ids": [a.id for a in assets]})

    if cursor is not None and cursor.direction == "before" and not use_multi_sort:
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
            "thumb_v": thumb_v,
            "min_score": eff_min,
            "max_score": eff_max,
            # Extra sort criteria passed as a list of (sort_by, min, max, descending) tuples
            # so the template can render them without index-specific variable names.
            "extra_sort_criteria": canonical_extra,
            "presets": presets,
            # dedupe is only actively applied when not sorting by score metric
            "dedupe": dedup_enabled and sort_parsed is None,
            "name_regex": name or "",
            "name_not": name_not == "1",
            "name_error": name_error,
            "excluded_folders": excluded_folders,
            "filters_active": bool(files or place or fav_filter),
            "place": place,
            "place_facets": place_facets,
            "places_total": places_total,
            "has_geotagged": has_geotagged,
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

    # Load raw sidecar JSON for the main asset.
    sidecar_json = _read_sidecar_json(photos_root, asset)

    # Load EXIF and PNG info metadata from the original image file in one pass.
    exif_data, pnginfo_entries = _read_image_metadata(photos_root, asset)

    # Load pHash for the asset (used in both partial and full views).
    phash_row = get_phash(conn, asset_id)
    phash_hex: str | None = phash_row["phash_hex"] if phash_row else None
    phash_lines = _format_phash_lines(phash_hex)

    place = get_asset_place(conn, asset_id)
    ocr_row = get_ocr_text(conn, asset_id)
    thumbs_dir = getattr(request.app.state, "thumbs_dir", None)
    faces, faces_json = _prepare_asset_faces(conn, asset, thumbs_dir)

    templates = request.app.state.templates
    ctx = {
        "place": place,
        "request": request,
        "asset": asset,
        "scores": scores,
        "alias_paths": alias_paths,
        "sidecar_json": sidecar_json,
        "exif_data": exif_data,
        "pnginfo_entries": pnginfo_entries,
        "phash_hex": phash_hex,
        "phash_lines": phash_lines,
        "faces": faces,
        "faces_json": faces_json,
        "ocr": ocr_row,
        "excluded_folders": list_excluded_folders(conn),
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
) -> tuple[__import__("numpy").ndarray, list[str]] | None:  # type: ignore[name-defined]
    """Return the cached ``(vocab_matrix, vocab_terms)`` pair for *model_key*."""
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    attr = "siglip2_vocab_matrix" if model_key == SIGLIP2_MODEL_KEY else "clip_vocab_matrix"
    cached = getattr(request.app.state, attr, None)
    if cached is not None:
        return cached

    with _VOCAB_MATRIX_LOCK:
        cached = getattr(request.app.state, attr, None)
        if cached is not None:
            return cached

        from takeout_rater.scoring.scorers.clip_vocab import CLIP_VOCAB_TERMS

        terms = list(CLIP_VOCAB_TERMS)
        matrix = _encode_terms_for_model(terms, model_key)
        if matrix is None:
            return None
        result = (matrix, terms)
        setattr(request.app.state, attr, result)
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
    conn: sqlite3.Connection = Depends(_get_conn),  # noqa: B008
) -> JSONResponse:
    """Return the top-K visual concepts matching this asset's embedding.

    Compares the stored image embedding (SigLIP 2 or CLIP) against a curated
    vocabulary of visual concept phrases (predefined terms plus any user-defined
    tags) using cosine similarity and returns the best matches.

    Query parameters:
    - ``top_k``: Number of top matches to return (default 20, max 100).
    - ``model``: ``"auto"`` (default — prefers SigLIP 2 when stored and available,
      else CLIP), ``"siglip2"``, or ``"clip"``.

    Returns JSON ``{"words": [{"word": str, "score": float, "user_tag": bool}, ...],
    "model": "siglip2"|"clip", "available_models": [...]}`` or
    ``{"words": [], "error": "no_embedding", ...}`` when no embedding is stored.
    """
    import numpy as np

    top_k = max(1, min(top_k, 100))

    short_name, model_key, blob, available = _resolve_asset_embedding_backbone(
        conn, request, asset_id, model, require_text_model=True
    )
    meta = {"model": short_name, "available_models": available}
    if blob is None:
        return JSONResponse({"words": [], "error": "no_embedding", **meta})

    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    vocab = (
        _get_vocab_matrix(request, SIGLIP2_MODEL_KEY)
        if model_key == SIGLIP2_MODEL_KEY
        else _get_clip_vocab_matrix(request)
    )
    if vocab is None:
        return JSONResponse({"words": [], "error": "clip_unavailable", **meta})

    vocab_matrix, vocab_terms = vocab

    dim = int(vocab_matrix.shape[1])
    expected_bytes = dim * 4  # float32 = 4 bytes each
    if len(blob) != expected_bytes:
        return JSONResponse({"words": [], "error": "embedding_corrupt", **meta})

    image_vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    norm = float(np.linalg.norm(image_vec))
    if norm > 0:
        image_vec /= norm

    # Build combined matrix: predefined vocab + user-defined tags
    user_tags = list_clip_user_tags(conn)
    user_tag_set = set(user_tags)
    # Filter out user tags that duplicate predefined terms to avoid overlap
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
    result["exif"] = _extract_exif_from_image(img)
    result["pnginfo"] = _extract_pnginfo_from_image(img)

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

    Returns ``{"page": N}`` where *N* is the 1-based page that contains photos
    taken around the requested time.
    """
    fav_filter: bool | None = True if favorited == "1" else None
    dedup_enabled = dedupe != "0"

    count = count_assets_newer_than(
        conn,
        timestamp,
        favorited=fav_filter,
        place=_parse_place(country, region, city),
        files=_file_filter(_clean_name_regex(name)[0], name_not, list_excluded_folders(conn)),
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
