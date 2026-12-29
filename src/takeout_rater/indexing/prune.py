"""Remove library rows for photos whose files are gone from disk.

Called at the end of :func:`takeout_rater.indexing.run.run_index`, after the
scan and processing phases.  An asset counts as missing when neither its main
``relpath`` nor any of its duplicate paths (``asset_paths``) exists under the
photos root.  Missing assets are deleted together with everything derived from
them: scores, pHash, embeddings, cluster/album/event membership, faces, OCR,
place names and the cached thumbnail file.

When the main file is gone but a duplicate path still exists (for example
after a folder was renamed), the asset is kept and the surviving path becomes
its main path, so scores and tags carry over.

Safety: pruning only runs when the scan found at least one photo, and it is
skipped entirely when it would remove *every* asset in the library.  Both
cases usually mean the photos folder is unmounted or points elsewhere, not
that the user deleted all their photos.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_log = logging.getLogger(__name__)

_CHUNK = 500

# errno values that mean "this path does not exist".  Anything else (permission
# denied, I/O error on a flaky drive) is treated as "present", so an
# unreadable folder never causes deletions.
_MISSING_ERRNOS = {errno.ENOENT, errno.ENOTDIR}


@dataclass
class PruneResult:
    """Outcome of :func:`prune_missing_assets`."""

    assets_removed: int = 0
    paths_removed: int = 0
    paths_promoted: int = 0
    thumbnails_removed: int = 0
    skipped_reason: str = ""


def _file_missing(path: Path) -> bool:
    try:
        os.stat(path)
    except OSError as exc:
        return exc.errno in _MISSING_ERRNOS
    return False


def list_library_relpaths(photos_root: Path) -> set[str]:
    """Return the relpath of every file under *photos_root*.

    A plain directory listing (no per-file ``stat``), for callers such as
    Rescan that don't scan the tree themselves.  Paths use ``/`` separators
    like stored relpaths.
    """
    found: set[str] = set()
    for dirpath, _dirs, filenames in os.walk(photos_root):
        rel_dir = Path(dirpath).relative_to(photos_root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        found.update(prefix + name for name in filenames)
    return found


def _chunks[T](items: Sequence[T]) -> Iterable[Sequence[T]]:
    for i in range(0, len(items), _CHUNK):
        yield items[i : i + _CHUNK]


def _non_cascading_asset_refs(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return ``(table, column)`` pairs whose FK to ``assets`` does not cascade.

    Read from the live schema so tables added by later migrations are covered
    without touching this module.  ``SET NULL`` references (event covers) are
    handled by SQLite itself and are left out.
    """
    refs: list[tuple[str, str]] = []
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
        )
    ]
    for table in tables:
        for fk in conn.execute(f"PRAGMA foreign_key_list('{table}')"):
            # columns: id, seq, table, from, to, on_update, on_delete, match
            if fk[2] == "assets" and str(fk[6]).upper() not in ("CASCADE", "SET NULL"):
                refs.append((table, fk[3]))
    return refs


def prune_missing_assets(
    conn: sqlite3.Connection,
    photos_root: Path,
    thumbs_dir: Path,
    seen_relpaths: set[str],
    *,
    assets_before: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> PruneResult:
    """Delete assets whose files no longer exist under *photos_root*.

    Args:
        conn: Library database connection (``foreign_keys=ON``).
        photos_root: Root the stored relpaths are relative to.
        thumbs_dir: Thumbnail cache directory; thumbnails of removed assets
            are deleted from it.
        seen_relpaths: Relpaths the scan just found.  Paths in this set are
            known to exist and are not stat'd again.
        assets_before: Number of assets in the library before this indexing
            run added new ones.  Used by the "would remove everything" guard,
            so photos just indexed from a wrong folder don't hide that every
            previously indexed photo is about to be deleted.
        cancel_check: Returns ``True`` to stop before anything is written.

    Returns:
        A :class:`PruneResult` with what was removed, or why nothing was.
    """
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id as _thumb_path

    result = PruneResult()
    if not seen_relpaths:
        result.skipped_reason = "no photos found in the photos folder"
        return result
    if not photos_root.is_dir():
        result.skipped_reason = "photos folder is not reachable"
        return result

    def _missing(relpath: str) -> bool:
        return relpath not in seen_relpaths and _file_missing(photos_root / relpath)

    # Duplicate paths: drop the ones that are gone; remember survivors per asset.
    stale_path_ids: list[int] = []
    surviving_paths: dict[int, list[str]] = {}
    for path_id, asset_id, relpath in conn.execute(
        "SELECT id, asset_id, relpath FROM asset_paths ORDER BY id"
    ).fetchall():
        if _missing(relpath):
            stale_path_ids.append(int(path_id))
        else:
            surviving_paths.setdefault(int(asset_id), []).append(str(relpath))

    # Main paths: missing → promote a surviving duplicate, or delete the asset.
    promote: list[tuple[int, str]] = []
    remove_ids: list[int] = []
    total_assets = 0
    for asset_id, relpath in conn.execute("SELECT id, relpath FROM assets").fetchall():
        total_assets += 1
        if not _missing(relpath):
            continue
        alternatives = surviving_paths.get(int(asset_id))
        if alternatives:
            promote.append((int(asset_id), sorted(alternatives)[0]))
        else:
            remove_ids.append(int(asset_id))

    # Assets added by this run were just seen on disk and are never removed, so
    # compare against the library as it was before the run.
    baseline = total_assets if assets_before is None else min(assets_before, total_assets)
    if remove_ids and len(remove_ids) >= baseline:
        result.skipped_reason = (
            f"all {baseline} previously indexed photos would be removed,"
            " so check that the photos folder is correct"
        )
        return result
    if not (remove_ids or promote or stale_path_ids):
        return result
    if cancel_check is not None and cancel_check():
        result.skipped_reason = "cancelled"
        return result

    refs = _non_cascading_asset_refs(conn)
    conn.commit()
    try:
        conn.execute("BEGIN")
        for chunk in _chunks(stale_path_ids):
            marks = ",".join("?" * len(chunk))
            conn.execute(f"DELETE FROM asset_paths WHERE id IN ({marks})", chunk)  # noqa: S608

        for asset_id, new_relpath in promote:
            conn.execute("DELETE FROM asset_paths WHERE relpath = ?", (new_relpath,))
            conn.execute(
                "UPDATE assets SET relpath = ?, filename = ? WHERE id = ?",
                (new_relpath, new_relpath.rsplit("/", 1)[-1], asset_id),
            )

        for chunk in _chunks(remove_ids):
            marks = ",".join("?" * len(chunk))
            for table, column in refs:
                conn.execute(
                    f"DELETE FROM {table} WHERE {column} IN ({marks})",  # noqa: S608
                    chunk,
                )
            conn.execute(f"DELETE FROM assets WHERE id IN ({marks})", chunk)  # noqa: S608

        if remove_ids:
            _tidy_groupings(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    result.assets_removed = len(remove_ids)
    result.paths_removed = len(stale_path_ids)
    result.paths_promoted = len(promote)

    for asset_id in remove_ids:
        thumb = _thumb_path(thumbs_dir, asset_id)
        with contextlib.suppress(OSError):
            if thumb.exists():
                thumb.unlink()
                result.thumbnails_removed += 1

    _log.info(
        "Pruned %d missing asset(s), %d stale duplicate path(s), promoted %d path(s)",
        result.assets_removed,
        result.paths_removed,
        result.paths_promoted,
    )
    return result


@dataclass
class DeleteResult:
    """Outcome of :func:`delete_assets`."""

    assets_deleted: int = 0
    files_trashed: int = 0
    thumbnails_removed: int = 0
    failed_assets: int = 0
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False
    untrashed_relpaths: list[str] = field(default_factory=list)
    untrashed_sidecars: list[str] = field(default_factory=list)


@dataclass
class TrashFilesResult:
    """Outcome of :func:`trash_relpaths`."""

    files_trashed: int = 0
    failed_files: int = 0
    remaining_relpaths: list[str] = field(default_factory=list)
    remaining_sidecars: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False


def _is_within_root(path: Path, root_resolved: Path) -> bool:
    """Return ``True`` when *path* resolves strictly inside *root_resolved*."""
    resolved = path.resolve()
    return resolved != root_resolved and root_resolved in resolved.parents


def delete_assets(
    conn: sqlite3.Connection,
    asset_ids: list[int],
    thumbs_dir: Path,
    *,
    photos_root: Path | None = None,
    physical: bool = False,
    trash_fn: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> DeleteResult:
    """Delete *asset_ids* from the database (and optionally move files to Trash).

    When *physical* is ``True``, each asset's canonical file, any duplicate
    alias paths in ``asset_paths``, and its sidecar JSON (if any) are moved to
    the OS Recycle Bin / Trash via ``send2trash``.  If trashing fails for an
    asset, that asset is left in the database so the user can inspect or retry
    it.  Cached thumbnails are always removed for deleted assets.
    """
    from takeout_rater.indexing.thumbnailer import thumb_path_for_id as _thumb_path

    result = DeleteResult()
    unique_ids = list(dict.fromkeys(int(aid) for aid in asset_ids))
    if not unique_ids:
        return result

    root_resolved: Path | None = None
    if physical:
        if photos_root is None or not photos_root.is_dir():
            raise ValueError("Photos folder is not reachable for physical deletion.")
        root_resolved = photos_root.resolve()
        if trash_fn is None:
            from send2trash import send2trash

            trash_fn = send2trash

    # Fetch paths for all requested assets up front.
    asset_info: dict[int, tuple[str, str | None]] = {}
    alias_map: dict[int, list[str]] = {}
    for chunk in _chunks(unique_ids):
        marks = ",".join("?" * len(chunk))
        for aid, relpath, sidecar_relpath in conn.execute(
            f"SELECT id, relpath, sidecar_relpath FROM assets WHERE id IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            asset_info[int(aid)] = (str(relpath), str(sidecar_relpath) if sidecar_relpath else None)
        for aid, relpath in conn.execute(
            f"SELECT asset_id, relpath FROM asset_paths WHERE asset_id IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            alias_map.setdefault(int(aid), []).append(str(relpath))

    existing_ids = [aid for aid in unique_ids if aid in asset_info]
    total = len(existing_ids)
    if total == 0:
        return result

    # Track every asset referencing each candidate sidecar so a shared sidecar
    # (e.g. original + "-edited" copy) is only trashed when NO surviving asset
    # still references it.
    sidecar_refs: dict[str, set[int]] = {}
    candidate_sidecars = list(dict.fromkeys(sc for _, sc in asset_info.values() if sc is not None))
    for chunk in _chunks(candidate_sidecars):
        marks = ",".join("?" * len(chunk))
        for ref_id, sc in conn.execute(
            f"SELECT id, sidecar_relpath FROM assets WHERE sidecar_relpath IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            sidecar_refs.setdefault(str(sc), set()).add(int(ref_id))

    db_delete_ids: list[int] = []
    for idx, aid in enumerate(existing_ids, start=1):
        if cancel_check is not None and cancel_check():
            result.cancelled = True
            break
        relpath, _sidecar_relpath = asset_info[aid]
        if on_progress is not None:
            on_progress(idx - 1, total, relpath)

        if physical and photos_root is not None and root_resolved is not None:
            assert trash_fn is not None
            relpaths_to_trash: list[str] = [relpath, *alias_map.get(aid, [])]
            seen_rel: set[str] = set()
            asset_failed = False
            for rp in relpaths_to_trash:
                if rp in seen_rel:
                    continue
                seen_rel.add(rp)
                target = photos_root / rp
                if not _is_within_root(target, root_resolved):
                    result.errors.append(f"Refused to delete path outside library: {rp}")
                    asset_failed = True
                    break
                if target.exists():
                    try:
                        trash_fn(str(target))
                        result.files_trashed += 1
                    except Exception as exc:  # noqa: BLE001
                        result.errors.append(f"{rp}: {exc}")
                        asset_failed = True
                        break
            if asset_failed:
                result.failed_assets += 1
                if on_progress is not None:
                    on_progress(idx, total, relpath)
                continue

        db_delete_ids.append(aid)
        if on_progress is not None:
            on_progress(idx, total, relpath)

    # Trash sidecar files only when every asset referencing them is being deleted.
    if physical and db_delete_ids and photos_root is not None and root_resolved is not None:
        assert trash_fn is not None
        deleted_set = set(db_delete_ids)
        trashed_sidecars: set[str] = set()
        for aid in db_delete_ids:
            _, sidecar_relpath = asset_info[aid]
            if not sidecar_relpath or sidecar_relpath in trashed_sidecars:
                continue
            surviving = sidecar_refs.get(sidecar_relpath, set()) - deleted_set
            if surviving:
                continue
            trashed_sidecars.add(sidecar_relpath)
            target = photos_root / sidecar_relpath
            if not _is_within_root(target, root_resolved):
                result.errors.append(f"Refused to delete path outside library: {sidecar_relpath}")
                continue
            if target.exists():
                try:
                    trash_fn(str(target))
                    result.files_trashed += 1
                except Exception as exc:  # noqa: BLE001
                    result.errors.append(f"{sidecar_relpath}: {exc}")

    if db_delete_ids:
        refs = _non_cascading_asset_refs(conn)
        conn.commit()
        try:
            conn.execute("BEGIN")
            for chunk in _chunks(db_delete_ids):
                marks = ",".join("?" * len(chunk))
                for table, column in refs:
                    conn.execute(
                        f"DELETE FROM {table} WHERE {column} IN ({marks})",  # noqa: S608
                        chunk,
                    )
                conn.execute(f"DELETE FROM assets WHERE id IN ({marks})", chunk)  # noqa: S608
            _tidy_groupings(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        result.assets_deleted = len(db_delete_ids)
        if not physical:
            deleted_set = set(db_delete_ids)
            seen_rel: set[str] = set()
            seen_sc: set[str] = set()
            for aid in db_delete_ids:
                rp, sc = asset_info[aid]
                for candidate_rp in (rp, *alias_map.get(aid, [])):
                    if candidate_rp not in seen_rel:
                        seen_rel.add(candidate_rp)
                        result.untrashed_relpaths.append(candidate_rp)
                if sc and sc not in seen_sc and not (sidecar_refs.get(sc, set()) - deleted_set):
                    seen_sc.add(sc)
                    result.untrashed_sidecars.append(sc)
        for aid in db_delete_ids:
            thumb = _thumb_path(thumbs_dir, aid)
            with contextlib.suppress(OSError):
                if thumb.exists():
                    thumb.unlink()
                    result.thumbnails_removed += 1

    return result


def trash_relpaths(
    conn: sqlite3.Connection,
    relpaths: list[str],
    sidecars: list[str],
    *,
    photos_root: Path | None,
    trash_fn: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TrashFilesResult:
    """Move previously DB-deleted photo files and unshared sidecars to Trash.

    Any path currently referenced by a live row in ``assets`` or ``asset_paths``
    is skipped so a re-indexed photo is never accidentally removed.  Failed or
    cancelled paths are returned on :class:`TrashFilesResult` so the caller can
    offer a retry.
    """
    result = TrashFilesResult()
    unique_relpaths = list(dict.fromkeys(relpaths))
    unique_sidecars = list(dict.fromkeys(sidecars))
    if not unique_relpaths and not unique_sidecars:
        return result

    if photos_root is None or not photos_root.is_dir():
        raise ValueError("Photos folder is not reachable for physical deletion.")
    root_resolved = photos_root.resolve()
    if trash_fn is None:
        from send2trash import send2trash

        trash_fn = send2trash

    # Defensive check: never trash a file or sidecar referenced by a live DB asset.
    live_relpaths: set[str] = set()
    for chunk in _chunks(unique_relpaths):
        marks = ",".join("?" * len(chunk))
        for (rp,) in conn.execute(
            f"SELECT relpath FROM assets WHERE relpath IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            live_relpaths.add(str(rp))
        for (rp,) in conn.execute(
            f"SELECT relpath FROM asset_paths WHERE relpath IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            live_relpaths.add(str(rp))

    live_sidecars: set[str] = set()
    for chunk in _chunks(unique_sidecars):
        marks = ",".join("?" * len(chunk))
        for (sc,) in conn.execute(
            f"SELECT sidecar_relpath FROM assets WHERE sidecar_relpath IN ({marks})",  # noqa: S608
            chunk,
        ).fetchall():
            if sc:
                live_sidecars.add(str(sc))

    work_images = [rp for rp in unique_relpaths if rp not in live_relpaths]
    work_sidecars = [sc for sc in unique_sidecars if sc not in live_sidecars]
    items: list[tuple[str, bool]] = [
        *((rp, False) for rp in work_images),
        *((sc, True) for sc in work_sidecars),
    ]
    total = len(items)
    if total == 0:
        return result

    for idx, (rp, is_sidecar) in enumerate(items, start=1):
        if cancel_check is not None and cancel_check():
            result.cancelled = True
            for rem_rp, rem_is_sc in items[idx - 1 :]:
                if rem_is_sc:
                    result.remaining_sidecars.append(rem_rp)
                else:
                    result.remaining_relpaths.append(rem_rp)
            break

        if on_progress is not None:
            on_progress(idx - 1, total, rp)

        target = photos_root / rp
        if not _is_within_root(target, root_resolved):
            result.errors.append(f"Refused to delete path outside library: {rp}")
            result.failed_files += 1
            if on_progress is not None:
                on_progress(idx, total, rp)
            continue

        if target.exists():
            try:
                trash_fn(str(target))
                result.files_trashed += 1
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"{rp}: {exc}")
                result.failed_files += 1
                if is_sidecar:
                    result.remaining_sidecars.append(rp)
                else:
                    result.remaining_relpaths.append(rp)

        if on_progress is not None:
            on_progress(idx, total, rp)

    return result


def _tidy_groupings(conn: sqlite3.Connection) -> None:
    """Fix groupings that lost members when assets were deleted."""
    # Duplicate clusters need at least two photos.
    conn.execute(
        "DELETE FROM cluster_members WHERE cluster_id IN ("
        "  SELECT cluster_id FROM cluster_members GROUP BY cluster_id HAVING COUNT(*) < 2)"
    )
    conn.execute("DELETE FROM clusters WHERE id NOT IN (SELECT cluster_id FROM cluster_members)")
    # A cluster whose representative was removed gets its closest member instead.
    conn.execute(
        "UPDATE cluster_members SET is_representative = 1"
        " WHERE rowid IN ("
        "  SELECT (SELECT cm.rowid FROM cluster_members cm"
        "          WHERE cm.cluster_id = c.cluster_id"
        "          ORDER BY cm.distance IS NULL, cm.distance, cm.asset_id LIMIT 1)"
        "  FROM (SELECT cluster_id FROM cluster_members GROUP BY cluster_id"
        "        HAVING MAX(is_representative) = 0) c)"
    )
    # Face clusters whose representative face was removed get their closest face.
    conn.execute(
        "UPDATE face_cluster_members SET is_representative = 1"
        " WHERE rowid IN ("
        "  SELECT (SELECT fm.rowid FROM face_cluster_members fm"
        "          WHERE fm.cluster_id = c.cluster_id"
        "          ORDER BY fm.distance IS NULL, fm.distance, fm.face_id LIMIT 1)"
        "  FROM (SELECT cluster_id FROM face_cluster_members GROUP BY cluster_id"
        "        HAVING MAX(is_representative) = 0) c)"
    )
    # Unnamed face clusters left with no faces.
    conn.execute(
        "DELETE FROM face_clusters WHERE label IS NULL"
        " AND id NOT IN (SELECT cluster_id FROM face_cluster_members)"
    )
    # Trips and events: recount photos, drop the ones left empty.
    conn.execute(
        "UPDATE events SET n_assets ="
        " (SELECT COUNT(*) FROM event_assets ea WHERE ea.event_id = events.id)"
    )
    conn.execute("DELETE FROM events WHERE n_assets = 0")
