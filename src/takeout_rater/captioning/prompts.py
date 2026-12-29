"""Shared prompt resolver for prompt-conditioned AI quality scorers.

Resolution order per asset:
1. Embedded generation prompt parsed from ``asset_metadata`` (PNGInfo
   ``parameters`` or EXIF ``UserComment``).
2. Auto-generated image caption stored in ``asset_captions`` (Florence-2).
"""

from __future__ import annotations

import sqlite3
from typing import Any

from takeout_rater.indexing.metadata import (
    deserialize_pnginfo,
    extract_sd_params_from_exif,
    parse_sd_parameters,
)

_SQL_CHUNK = 500


def extract_embedded_prompt_from_metadata(meta: dict[str, Any] | None) -> str | None:
    """Return the embedded positive generation prompt from an ``asset_metadata`` row, if any."""
    if not meta:
        return None

    pnginfo_entries = deserialize_pnginfo(meta.get("pnginfo_json"))
    if pnginfo_entries:
        for entry in pnginfo_entries:
            if not isinstance(entry.get("value"), str):
                continue
            parsed = parse_sd_parameters(str(entry["value"]))
            if not parsed:
                continue
            for row in parsed:
                if row.get("key") == "Prompt":
                    val = str(row.get("value") or "").strip()
                    if val:
                        return val

    exif_parsed = extract_sd_params_from_exif(meta.get("exif_json"))
    if exif_parsed:
        for entry in exif_parsed:
            rows = entry.get("rows")
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and row.get("key") == "Prompt":
                    val = str(row.get("value") or "").strip()
                    if val:
                        return val

    return None


def resolve_asset_prompts(
    conn: sqlite3.Connection,
    asset_ids: list[int],
) -> dict[int, tuple[str, str]]:
    """Resolve ``{asset_id: (prompt_text, source)}`` for *asset_ids*.

    *source* is ``"metadata"`` when an embedded generation prompt was found in
    ``asset_metadata`` (PNGInfo / EXIF ``UserComment``), or ``"caption"`` when
    falling back to an auto-generated caption in ``asset_captions``. Assets
    that have neither are omitted from the returned mapping.
    """
    if not asset_ids:
        return {}

    unique_ids = list(dict.fromkeys(int(aid) for aid in asset_ids))
    resolved: dict[int, tuple[str, str]] = {}

    # 1. Prefer embedded generation prompts from asset_metadata.
    for start in range(0, len(unique_ids), _SQL_CHUNK):
        chunk = unique_ids[start : start + _SQL_CHUNK]
        placeholders = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT asset_id, exif_json, pnginfo_json FROM asset_metadata"
            f" WHERE asset_id IN ({placeholders})",
            chunk,
        ).fetchall()
        for r in rows:
            aid = int(r[0])
            prompt = extract_embedded_prompt_from_metadata(
                {"exif_json": r[1], "pnginfo_json": r[2]}
            )
            if prompt:
                resolved[aid] = (prompt, "metadata")

    # 2. Fall back to stored auto-generated captions for remaining assets.
    missing_ids = [aid for aid in unique_ids if aid not in resolved]
    for start in range(0, len(missing_ids), _SQL_CHUNK):
        chunk = missing_ids[start : start + _SQL_CHUNK]
        placeholders = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT asset_id, caption FROM asset_captions"
            f" WHERE asset_id IN ({placeholders}) AND caption != ''",
            chunk,
        ).fetchall()
        for r in rows:
            aid = int(r[0])
            cap = str(r[1] or "").strip()
            if cap:
                resolved[aid] = (cap, "caption")

    return resolved


def list_promptable_asset_ids(conn: sqlite3.Connection) -> set[int]:
    """Return the set of asset IDs that have either a stored caption or an embedded prompt."""
    ids: set[int] = set()
    try:
        for r in conn.execute("SELECT asset_id FROM asset_captions WHERE caption != ''"):
            ids.add(int(r[0]))
    except sqlite3.OperationalError:
        pass

    # Fast path: when every indexed asset already has a stored caption, there
    # is no need to scan asset_metadata (which can hold gigabytes of JSON).
    try:
        total_row = conn.execute("SELECT COUNT(*) FROM assets").fetchone()
        total_assets = int(total_row[0]) if total_row and total_row[0] is not None else 0
    except sqlite3.OperationalError:
        total_assets = 0
    if total_assets > 0 and len(ids) >= total_assets:
        return ids

    try:
        if ids:
            rows = conn.execute(
                "SELECT m.asset_id, m.exif_json, m.pnginfo_json FROM asset_metadata m"
                " WHERE NOT EXISTS ("
                "     SELECT 1 FROM asset_captions c"
                "     WHERE c.asset_id = m.asset_id AND c.caption != ''"
                "   )"
                "   AND ((m.pnginfo_json IS NOT NULL AND m.pnginfo_json != '')"
                "    OR (m.exif_json IS NOT NULL AND ("
                "        m.exif_json LIKE '%Steps:%'"
                "        OR m.exif_json LIKE '%CFG scale:%'"
                "        OR m.exif_json LIKE '%Sampler:%'"
                "        OR m.exif_json LIKE '%sui_image_params%'"
                "    )))"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT asset_id, exif_json, pnginfo_json FROM asset_metadata"
                " WHERE (pnginfo_json IS NOT NULL AND pnginfo_json != '')"
                "    OR (exif_json IS NOT NULL AND ("
                "        exif_json LIKE '%Steps:%'"
                "        OR exif_json LIKE '%CFG scale:%'"
                "        OR exif_json LIKE '%Sampler:%'"
                "        OR exif_json LIKE '%sui_image_params%'"
                "    ))"
            ).fetchall()
    except sqlite3.OperationalError:
        rows = []

    for r in rows:
        aid = int(r[0])
        if aid in ids:
            continue
        if extract_embedded_prompt_from_metadata({"exif_json": r[1], "pnginfo_json": r[2]}):
            ids.add(aid)
    return ids
