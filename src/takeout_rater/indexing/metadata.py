"""Extract, normalize, and index sidecar JSON, EXIF, and PNGInfo metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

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

# EXIF keys that add noise rather than useful search terms.
_EXIF_SKIP_SEARCH_KEYS: frozenset[str] = frozenset(
    {
        "MakerNote",
        "Padding",
        "ComponentsConfiguration",
        "ExifVersion",
        "FlashpixVersion",
        "FileSource",
        "SceneType",
        "SubsecTime",
        "SubsecTimeOriginal",
        "SubsecTimeDigitized",
        "OffsetTime",
        "OffsetTimeOriginal",
        "OffsetTimeDigitized",
        "PrintImageMatching",
        "InteroperabilityOffset",
        "ExifOffset",
        "GPSInfo",
        "Orientation",
        "ResolutionUnit",
        "XResolution",
        "YResolution",
        "YCbCrPositioning",
        "ColorSpace",
        "ExifImageWidth",
        "ExifImageHeight",
    }
)

# Sidecar JSON keys that are numeric coordinates/timestamps rather than searchable text.
_SIDECAR_SKIP_SEARCH_KEYS: frozenset[str] = frozenset(
    {
        "timestamp",
        "formatted",
        "latitude",
        "longitude",
        "altitude",
        "latitudeSpan",
        "longitudeSpan",
        "photoTakenTime",
        "creationTime",
        "photoLastModifiedTime",
        "geoData",
        "geoDataExif",
    }
)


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


def extract_exif_from_image(img: object) -> str | None:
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


def extract_pnginfo_from_image(img: object) -> list[dict[str, object]] | None:
    """Return PNG text-chunk metadata entries from an already-open PIL Image.

    Reads ``img.text`` (PNG ``tEXt``, ``zTXt``, and ``iTXt`` chunks). JSON-valued
    chunks are pretty-printed and flagged with ``is_json=True``; multi-line plain
    text chunks are preserved verbatim. Returns ``None`` when no non-empty PNG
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


def read_sidecar_json_text(sidecar_path: Path | None) -> str | None:
    """Return pretty-printed sidecar JSON text from *sidecar_path*, or ``None``."""
    if sidecar_path is None:
        return None
    try:
        raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not raw:
            return None
        return json.dumps(raw, indent=2, ensure_ascii=False)
    except (OSError, json.JSONDecodeError):
        return None


def read_image_metadata_from_path(
    image_path: Path,
) -> tuple[str | None, list[dict[str, object]] | None]:
    """Open *image_path* header-only and return ``(exif_json, pnginfo_entries)``."""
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
            return extract_exif_from_image(img), extract_pnginfo_from_image(img)
    except Exception:  # noqa: BLE001
        return None, None


def _collect_json_strings(obj: Any, *, skip_keys: frozenset[str], out: list[str]) -> None:
    """Recursively collect searchable ``key: value`` lines from a JSON structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            if key in skip_keys:
                continue
            if isinstance(v, str):
                s = v.strip()
                if s and not (s.startswith("<") and s.endswith(">")):
                    out.append(f"{key}: {s}")
            elif isinstance(v, bool):
                continue
            elif isinstance(v, (int, float)):
                # Only keep meaningful scalar numbers when not inside deeply nested noise.
                out.append(f"{key}: {v}")
            elif isinstance(v, (dict, list)):
                _collect_json_strings(v, skip_keys=skip_keys, out=out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, (dict, list)):
                _collect_json_strings(item, skip_keys=skip_keys, out=out)


def _collect_prompt_strings(obj: Any, out: list[str]) -> None:
    """Collect string values (prompts, models, node classes) from ComfyUI JSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                s = v.strip()
                if s:
                    out.append(f"{k}: {s}" if k == "class_type" else s)
            elif isinstance(v, (dict, list)):
                _collect_prompt_strings(v, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, (dict, list)):
                _collect_prompt_strings(item, out)


def build_metadata_search_text(
    sidecar_json: str | None,
    exif_json: str | None,
    pnginfo_entries: list[dict[str, object]] | None,
) -> str:
    """Build clean searchable plain text for FTS5 indexing & match snippets.

    Skips ComfyUI ``workflow`` layout JSON and opaque EXIF binary placeholders
    so the FTS5 index stays compact and snippets stay human-readable.
    """
    lines: list[str] = []

    if sidecar_json:
        try:
            parsed = json.loads(sidecar_json)
            _collect_json_strings(parsed, skip_keys=_SIDECAR_SKIP_SEARCH_KEYS, out=lines)
        except (ValueError, TypeError):
            pass

    if exif_json:
        try:
            parsed = json.loads(exif_json)
            _collect_json_strings(parsed, skip_keys=_EXIF_SKIP_SEARCH_KEYS, out=lines)
        except (ValueError, TypeError):
            pass

    if pnginfo_entries:
        for entry in pnginfo_entries:
            key = str(entry.get("key") or "").strip()
            val = str(entry.get("value") or "").strip()
            if not key or not val:
                continue
            # ComfyUI workflow JSON is full of node pixel coordinates & link IDs;
            # keep it in pnginfo_json for display but exclude it from FTS5.
            if key.lower() == "workflow":
                continue
            if entry.get("is_json"):
                try:
                    parsed = json.loads(val)
                    _collect_prompt_strings(parsed, lines)
                except (ValueError, TypeError):
                    lines.append(f"{key}: {val}")
            else:
                lines.append(f"{key}: {val}")

    # Deduplicate consecutive identical lines while preserving order.
    deduped: list[str] = []
    seen_last: str | None = None
    for line in lines:
        cleaned = " ".join(line.split())
        if cleaned and cleaned != seen_last:
            deduped.append(cleaned)
            seen_last = cleaned
    return "\n".join(deduped)


def serialize_pnginfo(entries: list[dict[str, object]] | None) -> str | None:
    """Serialize *entries* to JSON for DB storage, or ``None`` if empty."""
    if not entries:
        return None
    return json.dumps(entries, ensure_ascii=False)


def deserialize_pnginfo(raw: str | None) -> list[dict[str, object]] | None:
    """Deserialize ``asset_metadata.pnginfo_json`` back into entry dicts."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return parsed
    except (ValueError, TypeError):
        pass
    return None


# ---------------------------------------------------------------------------
# Stable Diffusion / A1111 / SD.Next PNGInfo parameter parser
# ---------------------------------------------------------------------------

_SD_KV_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _./()\-]{0,50}:(?:\s|$)")
_SD_NEG_PROMPT_RE = re.compile(r"^Negative prompt:(.*)$", re.IGNORECASE)
_SD_KNOWN_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "steps",
        "sampler",
        "cfg scale",
        "seed",
        "size",
        "model",
        "model hash",
        "app",
        "pipeline",
        "operations",
        "version",
        "schedule type",
        "denoising strength",
        "clip skip",
        "hires upscale",
        "hires steps",
        "hires upscaler",
        "vae",
        "vae hash",
        "distilled cfg scale",
        "guidance",
    }
)


def _unwrap_quoted(val: str) -> str:
    """Strip a single enclosing pair of double quotes, preserving internal escapes."""
    if len(val) < 2 or val[0] != '"' or val[-1] != '"':
        return val
    escaped = False
    for idx in range(1, len(val) - 1):
        ch = val[idx]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return val
    if escaped:
        return val
    return val[1:-1].replace('\\"', '"')


def _parse_sd_kv_line(line: str) -> list[dict[str, str]] | None:
    """Parse a comma-separated A1111 / SD.Next parameter line into key/value dicts."""
    s = line.strip()
    if not s or not _SD_KV_KEY_RE.match(s):
        return None

    segments: list[str] = []
    start = 0
    in_quote = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0

    for i, ch in enumerate(s):
        if escaped:
            escaped = False
            continue
        if in_quote:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == "," and brace_depth == 0 and bracket_depth == 0:
            rest = s[i + 1 :].lstrip()
            if _SD_KV_KEY_RE.match(rest):
                segments.append(s[start:i])
                start = i + 1

    segments.append(s[start:])

    pairs: list[dict[str, str]] = []
    for seg in segments:
        k, sep, v = seg.strip().partition(":")
        key = k.strip()
        if not sep or not key:
            return None
        pairs.append({"key": key, "value": _unwrap_quoted(v.strip())})

    if not pairs:
        return None

    if len(pairs) >= 2:
        if not any(p["key"].lower() in _SD_KNOWN_PARAM_KEYS for p in pairs):
            return None
    else:
        if pairs[0]["key"].lower() != "steps" or not pairs[0]["value"].isdigit():
            return None

    return pairs


_SWARMUI_PARAM_LABELS: dict[str, str] = {
    "model": "Model",
    "steps": "Steps",
    "cfgscale": "CFG scale",
    "seed": "Seed",
    "sampler": "Sampler",
    "scheduler": "Scheduler",
    "aspectratio": "Aspect ratio",
    "width": "Width",
    "height": "Height",
    "images": "Images",
    "batchsize": "Batch size",
    "automaticvae": "Automatic VAE",
    "vae": "VAE",
    "loras": "LoRAs",
    "loraweights": "LoRA weights",
    "swarm_version": "SwarmUI version",
    "refinermodel": "Refiner model",
    "refinercontrolpercentage": "Refiner control",
    "refinerupscale": "Refiner upscale",
    "refinerupscalemethod": "Refiner upscaler",
    "clipstopatlayer": "CLIP skip",
    "initimagecreativity": "Denoising strength",
    "variationseed": "Variation seed",
    "variationseedstrength": "Variation strength",
    "date": "Date",
    "prep_time": "Prep time",
    "generation_time": "Generation time",
}


def _format_swarmui_key(key: str) -> str:
    """Convert a SwarmUI JSON key into a readable table label."""
    cleaned = key.strip()
    mapped = _SWARMUI_PARAM_LABELS.get(cleaned.lower())
    if mapped is not None:
        return mapped
    return cleaned.replace("_", " ").strip().capitalize()


def _format_swarmui_value(value: Any) -> str:
    """Format a SwarmUI JSON parameter value as a clean display string."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        if not value:
            return ""
        if all(isinstance(x, (str, int, float, bool)) for x in value):
            parts = [_format_swarmui_value(x) for x in value]
            return ", ".join(p for p in parts if p)
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        if not value:
            return ""
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _parse_swarmui_parameters(text: str) -> list[dict[str, str]] | None:
    """Parse SwarmUI JSON metadata (``sui_image_params``) into table rows."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        data = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    params = data.get("sui_image_params")
    if not isinstance(params, dict) or not params:
        return None

    rows: list[dict[str, str]] = []
    prompt = _format_swarmui_value(params.get("prompt"))
    if prompt:
        rows.append({"key": "Prompt", "value": prompt})
    neg_raw = params.get("negativeprompt")
    if neg_raw is None:
        neg_raw = params.get("negative_prompt")
    neg_prompt = _format_swarmui_value(neg_raw)
    if neg_prompt:
        rows.append({"key": "Negative prompt", "value": neg_prompt})

    has_size = (
        params.get("width") not in (None, "")
        and params.get("height") not in (None, "")
        and not isinstance(params.get("width"), (bool, dict, list))
        and not isinstance(params.get("height"), (bool, dict, list))
    )
    size_emitted = False
    for raw_k, raw_v in params.items():
        lk = str(raw_k).strip().lower()
        if lk in ("prompt", "negativeprompt", "negative_prompt"):
            continue
        if has_size and lk in ("width", "height"):
            if not size_emitted:
                w_str = _format_swarmui_value(params["width"])
                h_str = _format_swarmui_value(params["height"])
                if w_str and h_str:
                    rows.append({"key": "Size", "value": f"{w_str}x{h_str}"})
                size_emitted = True
            continue
        val_str = _format_swarmui_value(raw_v)
        if not val_str:
            continue
        rows.append({"key": _format_swarmui_key(str(raw_k)), "value": val_str})

    extra = data.get("sui_extra_data")
    if isinstance(extra, dict):
        for raw_k, raw_v in extra.items():
            val_str = _format_swarmui_value(raw_v)
            if not val_str:
                continue
            rows.append({"key": _format_swarmui_key(str(raw_k)), "value": val_str})

    models = data.get("sui_models")
    if isinstance(models, list):
        for entry in models:
            if not isinstance(entry, dict):
                continue
            param_name = str(entry.get("param") or "").strip()
            prefix = _format_swarmui_key(param_name) if param_name else "Model"
            model_file = _format_swarmui_value(entry.get("name"))
            model_hash = _format_swarmui_value(entry.get("hash"))
            if model_file:
                rows.append({"key": f"{prefix} file", "value": model_file})
            if model_hash:
                rows.append({"key": f"{prefix} hash", "value": model_hash})

    return rows or None


def parse_sd_parameters(text: str) -> list[dict[str, str]] | None:
    """Parse Stable Diffusion / A1111 / SD.Next / SwarmUI parameters into table rows.

    Returns a list of ``{"key": ..., "value": ...}`` dicts when *text* follows
    the ``Prompt / Negative prompt / Steps: ..., Size: ..., ...`` format or
    SwarmUI's ``sui_image_params`` JSON schema, or ``None`` if it does not match.
    """
    swarm_rows = _parse_swarmui_parameters(text)
    if swarm_rows is not None:
        return swarm_rows

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None

    kv_pairs = _parse_sd_kv_line(lines[-1])
    if kv_pairs is None:
        return None

    header_lines = lines[:-1]
    neg_idx: int | None = None
    neg_first = ""
    for idx, ln in enumerate(header_lines):
        m = _SD_NEG_PROMPT_RE.match(ln)
        if m:
            neg_idx = idx
            neg_first = m.group(1).strip()
            break

    if neg_idx is not None:
        prompt = "\n".join(header_lines[:neg_idx]).strip()
        neg_rest = "\n".join(header_lines[neg_idx + 1 :]).strip()
        neg_prompt = "\n".join(part for part in (neg_first, neg_rest) if part).strip()
    else:
        prompt = "\n".join(header_lines).strip()
        neg_prompt = ""

    rows: list[dict[str, str]] = []
    if prompt:
        rows.append({"key": "Prompt", "value": prompt})
    if neg_prompt:
        rows.append({"key": "Negative prompt", "value": neg_prompt})
    rows.extend(kv_pairs)
    return rows


def enrich_pnginfo_entries(
    entries: list[dict[str, object]] | None,
) -> list[dict[str, object]] | None:
    """Attach ``parsed_params`` to PNGInfo entries matching SD or SwarmUI parameter syntax."""
    if not entries:
        return entries
    enriched: list[dict[str, object]] = []
    for entry in entries:
        item = dict(entry)
        if isinstance(item.get("value"), str):
            parsed = parse_sd_parameters(str(item["value"]))
            if parsed:
                item["parsed_params"] = parsed
        enriched.append(item)
    return enriched


def extract_sd_params_from_exif(exif_json: str | None) -> list[dict[str, object]] | None:
    """Extract parsed Stable Diffusion parameter tables from EXIF JSON strings.

    Inspects string fields (such as ``ExifIFD.UserComment``) and returns a list
    of ``{"source": "<field>", "rows": [{"key": ..., "value": ...}, ...]}``
    entries for every unique field matching :func:`parse_sd_parameters`, or
    ``None`` when no EXIF field contains SD generation parameters.
    """
    if not exif_json:
        return None
    try:
        data = json.loads(exif_json)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    results: list[dict[str, object]] = []
    seen_values: set[str] = set()

    def _walk(obj: Any, prefix: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = str(k)
                path = f"{prefix}.{key}" if prefix else key
                if isinstance(v, str):
                    stripped = v.strip()
                    if stripped and stripped not in seen_values:
                        parsed = parse_sd_parameters(stripped)
                        if parsed:
                            seen_values.add(stripped)
                            results.append({"source": path, "rows": parsed})
                elif isinstance(v, dict):
                    _walk(v, path)

    _walk(data, "")
    return results or None
