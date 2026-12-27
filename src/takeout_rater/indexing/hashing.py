"""SHA-1 of photo files, the content hash that Immich identifies uploads by."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from itertools import islice
from pathlib import Path

logger = logging.getLogger(__name__)

_HASH_WORKERS = 4
_HASH_WINDOW = 32


def _sha1(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            return file_digest(fh, "sha1").hexdigest()
    except OSError:
        logger.warning("Could not read %s", path)
        return None


def sha1_files(
    files: Iterable[tuple[int, str]],
    photos_root: Path,
    should_cancel: Callable[[], bool] = lambda: False,
) -> Iterator[tuple[int, str, str | None]]:
    """Yield ``(asset_id, relpath, sha1)``, reading a few files at a time.

    Args:
        files: ``(asset_id, relpath)`` pairs.
        photos_root: Folder that the paths are relative to.
        should_cancel: Polled between groups of files.

    Yields:
        One tuple per file, in order; ``sha1`` is ``None`` for unreadable files.
    """
    remaining = iter(files)
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
        while not should_cancel() and (chunk := list(islice(remaining, _HASH_WINDOW))):
            hashes = pool.map(_sha1, [photos_root / relpath for _, relpath in chunk])
            for (asset_id, relpath), digest in zip(chunk, hashes, strict=True):
                yield asset_id, relpath, digest
