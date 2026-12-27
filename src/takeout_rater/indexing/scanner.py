"""Walk a Google Photos Takeout directory tree and enumerate image assets."""

from __future__ import annotations

import mimetypes
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

# Image extensions that the indexer will recognise
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".gif", ".bmp", ".tiff", ".tif"}
)

# Sidecar suffix used by Google Photos Takeout
SIDECAR_SUFFIX = ".supplemental-metadata.json"
_SIDECAR_LABEL = SIDECAR_SUFFIX.removesuffix(".json")

# Longest sidecar name (without counter and ``.json``) in exports that cut names
_TRUNCATED_LEN = 46

_COUNTER_RE = re.compile(r"(.+)(\(\d+\))")

# Suffix of photos edited in Google Photos, in the language of the account
_EDITED_RE = re.compile(
    r"(.+)-(?:edited|bearbeitet|modifié|editado|editada|modificato|bewerkt|edytowane)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AssetFile:
    """One image asset discovered during scanning.

    Attributes:
        relpath: Path relative to the scan root (e.g. ``Photos from 2023/img.jpg``).
        abspath: Absolute path to the image file.
        sidecar_path: Absolute path to the sidecar JSON file, or ``None`` if absent.
        mime: MIME type inferred from the file extension (e.g. ``"image/jpeg"``).
        size_bytes: File size in bytes.
    """

    relpath: str
    abspath: Path
    sidecar_path: Path | None
    mime: str
    size_bytes: int


def _numbered_split(stem: str) -> tuple[str, str]:
    """Split a trailing duplicate counter off *stem*: ``"a(1)"`` → ``("a", "(1)")``."""
    match = _COUNTER_RE.fullmatch(stem)
    return (match[1], match[2]) if match else (stem, "")


def _sidecar_names(stem: str, ext: str) -> Iterator[str]:
    """Yield the sidecar names Takeout may use for the image ``stem + ext``."""
    base, counter = _numbered_split(stem)
    variants = [(stem, "")]
    if counter:
        # a(1).jpg → a.jpg.supplemental-metadata(1).json
        variants.append((base, counter))
    for name, number in variants:
        for prefix in (name + ext, name):
            full = prefix + _SIDECAR_LABEL
            yield full + number + ".json"
            if len(full) > _TRUNCATED_LEN >= len(prefix):
                yield full[:_TRUNCATED_LEN] + number + ".json"


def find_sidecar(image_path: Path) -> Path | None:
    """Return the sidecar path for *image_path*, or ``None`` if not found.

    Google Photos Takeout names sidecars in several ways:

    - ``a.jpg`` → ``a.jpg.supplemental-metadata.json`` (the most common form)
      or, occasionally, ``a.supplemental-metadata.json``.
    - ``a(1).jpg`` → ``a.jpg.supplemental-metadata(1).json``: the counter that
      tells apart files of the same name moves to the end of the sidecar name.
    - ``a-edited.jpg`` (localised, e.g. ``a-bearbeitet.jpg``) has no sidecar of
      its own and shares the one of the original, ``a.jpg``.  The original may
      have another extension, e.g. ``a.heic``.
    - Some exports cut the name before ``.json`` to 46 characters.

    A numbered image never falls back to the sidecar of the unnumbered one,
    because that belongs to a different photo.
    """
    stem, ext = image_path.stem, image_path.suffix
    for name in _sidecar_names(stem, ext):
        candidate = image_path.parent / name
        if candidate.exists():
            return candidate

    base, counter = _numbered_split(stem)  # a-edited(1).jpg is the edit of a(1).jpg
    edited = _EDITED_RE.fullmatch(base)
    if edited is None:
        return None
    original = edited[1] + counter
    other_exts = [e for low in sorted(IMAGE_EXTENSIONS) for e in (low, low.upper()) if e != ext]
    for original_ext in (ext, *other_exts):
        for name in _sidecar_names(original, original_ext):
            candidate = image_path.parent / name
            if candidate.exists():
                return candidate
    return None


def scan_photos_tree(
    photos_root: Path,
    on_dir_scanned: Callable[[int, int, str], None] | None = None,
) -> list[AssetFile]:
    """Walk *photos_root* recursively and return all image assets found.

    The scan runs in two phases to enable progress reporting on large libraries:

    **Phase 1 – directory enumeration (no additional per-file ``stat`` calls):**
    :func:`os.walk` is used to collect every ``(directory, image_filenames)``
    pair using the filename metadata provided by the OS directory listing.
    Only filename extensions are checked; no file content is read.

    **Phase 2 – metadata collection (one ``stat`` + sidecar probe per file):**
    Each collected image path is stat'd and its sidecar is located.
    ``on_dir_scanned`` is called once per directory after all its files have
    been processed.

    Args:
        photos_root: The directory to scan.  Typically the ``Takeout/``
            directory itself, or the directory that *contains* ``Takeout/``.
        on_dir_scanned: Optional callback invoked once per directory during
            **phase 2**, after that directory's files have been stat'd.
            Receives ``(dirs_done: int, total_dirs: int, dir_name: str)``.
            Can be used to drive a progress bar during scanning.

    Returns:
        Sorted list of :class:`AssetFile` instances.

    Raises:
        FileNotFoundError: If *photos_root* does not exist.
    """
    if not photos_root.exists():
        raise FileNotFoundError(f"Photos root does not exist: {photos_root}")

    # ------------------------------------------------------------------
    # Phase 1: enumerate directories and image filenames via os.walk.
    # os.walk yields DirEntry metadata from the OS directory listing, so
    # no extra stat() call is needed per file at this stage.
    # ------------------------------------------------------------------
    dir_images: list[tuple[Path, list[str]]] = []
    for dirpath_str, _subdirs, filenames in os.walk(photos_root):
        dp = Path(dirpath_str)
        images = sorted(
            f
            for f in filenames
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS and SIDECAR_SUFFIX not in f
        )
        dir_images.append((dp, images))

    # Sort directories for deterministic ordering.
    dir_images.sort(key=lambda t: str(t[0]))
    total_dirs = len(dir_images)

    # ------------------------------------------------------------------
    # Phase 2: stat each image file, locate sidecars, build AssetFile
    # objects.  Call on_dir_scanned after finishing each directory.
    # ------------------------------------------------------------------
    assets: list[AssetFile] = []
    for i, (dp, image_names) in enumerate(dir_images):
        for fname in image_names:
            abspath = dp / fname
            relpath = abspath.relative_to(photos_root).as_posix()
            mime, _ = mimetypes.guess_type(str(abspath))
            mime = mime or "application/octet-stream"
            sidecar_path = find_sidecar(abspath)
            size_bytes = abspath.stat().st_size
            assets.append(
                AssetFile(
                    relpath=relpath,
                    abspath=abspath,
                    sidecar_path=sidecar_path,
                    mime=mime,
                    size_bytes=size_bytes,
                )
            )
        if on_dir_scanned is not None:
            on_dir_scanned(i + 1, total_dirs, dp.name)

    # Final sort by relpath for deterministic output (existing contract).
    assets.sort(key=lambda a: a.relpath)
    return assets
