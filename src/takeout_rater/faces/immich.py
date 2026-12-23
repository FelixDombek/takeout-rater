"""Import faces and named people from an Immich server.

Immich's REST API exposes people and face boxes but not the embeddings, so the
data comes from a CSV file (optionally gzipped) that :data:`EXPORT_COMMAND`
writes from Immich's Postgres database on the machine Immich runs on.  The
command only reads from the database.

Immich and takeout-rater use the same ``buffalo_l`` model files and the same
face alignment, so the embeddings are interchangeable once normalised (Immich
stores them unnormalised).

Photos are matched by content: Immich stores the SHA-1 of every uploaded file.
takeout-rater only stores SHA-256, so the import hashes local files, but only
those whose size equals that of an exported photo.

The result is one face detection run plus one face clustering run (method
``"immich"``) whose person groups carry Immich's names.  A later import
replaces the earlier one; ``Detect Faces`` leaves it alone.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from typing import TextIO

import numpy as np

from takeout_rater.db.queries import IMMICH_SOURCE, delete_face_detection_run
from takeout_rater.faces.detector import EMBEDDING_DIM
from takeout_rater.indexing.thumbnailer import THUMB_MAX_PX, thumb_path_for_id

logger = logging.getLogger(__name__)

_HASH_WORKERS = 4
_HASH_WINDOW = 32
#: ``face_embeddings.model_id`` when the server has no customised model name.
_DEFAULT_MODEL = "buffalo_l"

_REQUIRED_COLUMNS = (
    "sha1",
    "size_bytes",
    "image_width",
    "image_height",
    "x1",
    "y1",
    "x2",
    "y2",
    "person_id",
    "person_name",
    "person_hidden",
    "model",
    "embedding",
)

# Uploaded photos only: for external libraries Immich hashes the path, not the
# contents.  Photos in Immich's locked folder stay out.
_EXPORT_SQL = """\
COPY (
  SELECT encode(a.checksum, 'hex') AS sha1, e."fileSizeInByte" AS size_bytes,
    f."imageWidth" AS image_width, f."imageHeight" AS image_height,
    f."boundingBoxX1" AS x1, f."boundingBoxY1" AS y1,
    f."boundingBoxX2" AS x2, f."boundingBoxY2" AS y2,
    f."personGroupId" AS person_id, p.name AS person_name,
    COALESCE(p."isHidden", false) AS person_hidden,
    (SELECT value->'machineLearning'->'facialRecognition'->>'modelName'
     FROM system_metadata WHERE key = 'system-config') AS model,
    s.embedding::text AS embedding
  FROM asset_face f
  JOIN asset a ON a.id = f."assetId"
  JOIN face_search s ON s."faceId" = f.id
  LEFT JOIN asset_exif e ON e."assetId" = a.id
  LEFT JOIN person p ON p."personGroupId" = f."personGroupId" AND p."ownerId" = a."ownerId"
  WHERE a.type = 'IMAGE' AND a."deletedAt" IS NULL AND a."libraryId" IS NULL
    AND a.visibility <> 'locked' AND f."deletedAt" IS NULL AND f."isVisible"
  ORDER BY a.id, f.id
) TO STDOUT WITH (FORMAT csv, HEADER);"""

EXPORT_COMMAND = f"""\
docker exec -i immich_postgres sh -c 'psql -X -q -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
<<'SQL' | gzip > immich-faces.csv.gz
{_EXPORT_SQL}
SQL"""


class ImmichImportError(ValueError):
    """The export file cannot be imported; the message is shown to the user."""


class _Cancelled(Exception):
    """Raised while storing, to roll the transaction back."""


@dataclass
class _Face:
    """One exported face; the box is in pixels of an image of *image_size*."""

    box: tuple[float, float, float, float]
    image_size: tuple[int, int]
    person_id: str | None
    embedding: np.ndarray  # float32, L2-normalised


@dataclass
class _Export:
    faces: dict[str, list[_Face]] = field(default_factory=dict)  # by SHA-1 of the photo
    sizes: set[int] = field(default_factory=set)
    has_unknown_size: bool = False
    names: dict[str, str] = field(default_factory=dict)  # visible people, "" when unnamed
    model: str = _DEFAULT_MODEL
    n_faces: int = 0


@dataclass
class ImmichImportResult:
    """Counts for the final status line."""

    photos_in_export: int
    photos_matched: int
    faces_in_export: int
    faces_imported: int
    people: int
    named_people: int
    cancelled: bool = False


def _open_text(path: Path) -> TextIO:
    with path.open("rb") as fh:
        gzipped = fh.read(2) == b"\x1f\x8b"
    if gzipped:
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _parse_embedding(text: str) -> np.ndarray | None:
    values = np.array(text.strip("[]").split(","), dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if values.shape != (EMBEDDING_DIM,) or not np.isfinite(norm) or norm < 1e-9:
        return None
    return values / norm


def read_export(path: Path, should_cancel: Callable[[], bool] = lambda: False) -> _Export:
    """Parse the CSV written by :data:`EXPORT_COMMAND`.

    Raises:
        ImmichImportError: If the file is not such an export, is cut off, or
            holds no faces.
    """
    export = _Export()
    try:
        with _open_text(path) as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in _REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ImmichImportError(
                    "This is not an Immich face export (missing columns: "
                    f"{', '.join(missing)}). An empty file means the export command failed."
                )
            for row in reader:
                if should_cancel():
                    break
                _add_row(export, row)
    except ImmichImportError:
        raise
    except (OSError, EOFError, ValueError, TypeError, AttributeError, csv.Error) as exc:
        raise ImmichImportError(f"The export file is damaged or incomplete: {exc}") from exc
    if not export.n_faces and not should_cancel():
        raise ImmichImportError("The export file contains no faces.")
    return export


def _add_row(export: _Export, row: dict[str, str]) -> None:
    embedding = _parse_embedding(row["embedding"])
    if embedding is None:
        return
    person_id = row["person_id"] or None
    # People hidden in Immich: keep the face, but do not bring the person back.
    if person_id is not None and row["person_hidden"].lower() in ("t", "true"):
        person_id = None
    if person_id is not None:
        export.names[person_id] = row["person_name"].strip()
    if row["model"]:
        export.model = row["model"]
    if row["size_bytes"]:
        export.sizes.add(int(row["size_bytes"]))
    else:
        export.has_unknown_size = True
    face = _Face(
        box=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        image_size=(int(row["image_width"]), int(row["image_height"])),
        person_id=person_id,
        embedding=embedding,
    )
    export.faces.setdefault(row["sha1"].lower(), []).append(face)
    export.n_faces += 1


def _sha1(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            return file_digest(fh, "sha1").hexdigest()
    except OSError:
        logger.warning("Could not read %s", path)
        return None


def _hash_candidates(
    candidates: list[tuple[int, str]],
    photos_root: Path,
    should_cancel: Callable[[], bool],
) -> Iterator[tuple[int, str, str | None]]:
    """Yield ``(asset_id, relpath, sha1)``, reading a few files at a time."""
    remaining = iter(candidates)
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
        while not should_cancel() and (chunk := list(islice(remaining, _HASH_WINDOW))):
            hashes = pool.map(_sha1, [photos_root / relpath for _, relpath in chunk])
            for (asset_id, relpath), digest in zip(chunk, hashes, strict=True):
                yield asset_id, relpath, digest


def _thumb_size(
    thumbs_dir: Path | None, asset_id: int, image_size: tuple[int, int]
) -> tuple[float, float]:
    """Size of the asset's thumbnail, which is what stored face boxes refer to."""
    if thumbs_dir is not None:
        from PIL import Image

        try:
            with Image.open(thumb_path_for_id(thumbs_dir, asset_id)) as thumb:
                return thumb.size
        except OSError:
            pass
    width, height = image_size
    scale = min(1.0, THUMB_MAX_PX / max(width, height, 1))
    return width * scale, height * scale


def import_immich_faces(
    conn: sqlite3.Connection,
    export_path: Path,
    photos_root: Path,
    *,
    thumbs_dir: Path | None = None,
    source_name: str | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> ImmichImportResult:
    """Import an Immich face export, replacing any earlier import.

    A cancelled or failed import leaves the library as it was.

    Args:
        conn: Open library database connection.
        export_path: File written by :data:`EXPORT_COMMAND`.
        photos_root: Folder that asset paths are relative to.
        thumbs_dir: Thumbnail folder, used to scale the face boxes.
        source_name: File name to show with the run.
        on_progress: Optional callback ``(hashed, total, current relpath)``.
        should_cancel: Polled between rows and files.

    Raises:
        ImmichImportError: If the file is unusable or no photo matches.
    """
    export = read_export(export_path, should_cancel)
    result = ImmichImportResult(
        photos_in_export=len(export.faces),
        photos_matched=0,
        faces_in_export=export.n_faces,
        faces_imported=0,
        people=0,
        named_people=0,
    )

    candidates = [
        (row[0], row[1])
        for row in conn.execute("SELECT id, relpath, size_bytes FROM assets ORDER BY id")
        if row[2] is None or export.has_unknown_size or row[2] in export.sizes
    ]
    matched: dict[str, int] = {}
    if on_progress:
        on_progress(0, len(candidates), "")
    hashed = _hash_candidates(candidates, photos_root, should_cancel)
    for done, (asset_id, relpath, digest) in enumerate(hashed, start=1):
        # Two assets with the same contents: the lowest id represents them.
        if digest in export.faces:
            matched.setdefault(digest, asset_id)
        if on_progress:
            on_progress(done, len(candidates), relpath)
    if should_cancel():
        return replace(result, cancelled=True)
    if not matched:
        raise ImmichImportError(
            f"None of the {len(export.faces)} photos in the export has the same contents as a"
            " photo in this library, so nothing was imported."
        )

    stored = replace(result, photos_matched=len(matched))
    try:
        _store(
            conn,
            export,
            matched,
            thumbs_dir,
            source_name or export_path.name,
            stored,
            should_cancel,
        )
    except _Cancelled:
        return replace(result, cancelled=True)
    return stored


def _store(
    conn: sqlite3.Connection,
    export: _Export,
    matched: dict[str, int],
    thumbs_dir: Path | None,
    source_name: str,
    result: ImmichImportResult,
    should_cancel: Callable[[], bool],
) -> None:
    """Replace earlier imports with this one, in a single transaction."""
    now = int(time.time())
    params = json.dumps({"source": IMMICH_SOURCE, "file": source_name}, separators=(",", ":"))
    earlier_runs = [
        row[0]
        for row in conn.execute(
            "SELECT id FROM face_detection_runs WHERE json_extract(params_json, '$.source') = ?",
            (IMMICH_SOURCE,),
        )
    ]
    people: dict[str, list[tuple[int, np.ndarray]]] = {}
    try:
        run_id = conn.execute(
            "INSERT INTO face_detection_runs (model_id, params_json, started_at, finished_at)"
            " VALUES (?, ?, ?, ?) RETURNING id",
            (export.model, params, now, now),
        ).fetchone()[0]
        for sha1, asset_id in matched.items():
            if should_cancel():
                raise _Cancelled
            faces = export.faces[sha1]
            thumb_w, thumb_h = _thumb_size(thumbs_dir, asset_id, faces[0].image_size)
            for index, face in enumerate(faces):
                sx = thumb_w / max(face.image_size[0], 1)
                sy = thumb_h / max(face.image_size[1], 1)
                x1, y1, x2, y2 = face.box
                # Immich does not keep the detection score.
                face_id = conn.execute(
                    "INSERT INTO face_embeddings (asset_id, run_id, face_index, bbox_x1, bbox_y1,"
                    " bbox_x2, bbox_y2, det_score, embedding, computed_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?) RETURNING id",
                    (
                        asset_id,
                        run_id,
                        index,
                        x1 * sx,
                        y1 * sy,
                        x2 * sx,
                        y2 * sy,
                        face.embedding.astype("<f4").tobytes(),
                        now,
                    ),
                ).fetchone()[0]
                result.faces_imported += 1
                if face.person_id is not None:
                    people.setdefault(face.person_id, []).append((face_id, face.embedding))

        cluster_run_id = conn.execute(
            "INSERT INTO face_cluster_runs (method, params_json, detection_run_id, created_at)"
            " VALUES (?, ?, ?, ?) RETURNING id",
            (IMMICH_SOURCE, params, run_id, now),
        ).fetchone()[0]
        for person_id, members in people.items():
            name = export.names[person_id] or None
            _store_person(conn, cluster_run_id, name, members, now)
            result.people += 1
            result.named_people += name is not None
        for earlier in earlier_runs:
            delete_face_detection_run(conn, earlier, commit=False)
        if should_cancel():
            raise _Cancelled
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _store_person(
    conn: sqlite3.Connection,
    cluster_run_id: int,
    name: str | None,
    members: list[tuple[int, np.ndarray]],
    now: int,
) -> None:
    vectors = np.stack([embedding for _, embedding in members])
    centroid = vectors.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
    distances = 1.0 - vectors @ centroid
    representative = int(np.argmin(distances))
    cluster_id = conn.execute(
        "INSERT INTO face_clusters (run_id, label, created_at) VALUES (?, ?, ?) RETURNING id",
        (cluster_run_id, name, now),
    ).fetchone()[0]
    conn.executemany(
        "INSERT INTO face_cluster_members (cluster_id, face_id, distance, is_representative)"
        " VALUES (?, ?, ?, ?)",
        [
            (cluster_id, face_id, float(distances[i]), int(i == representative))
            for i, (face_id, _) in enumerate(members)
        ],
    )
