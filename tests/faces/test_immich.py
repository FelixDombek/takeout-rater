"""Tests for importing faces and people from an Immich export."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    clear_face_detection_data,
    count_faces_for_asset,
    insert_face_detection_run,
    list_face_cluster_runs,
    list_face_clusters_for_run,
    list_face_detection_runs,
)
from takeout_rater.faces.detector import EMBEDDING_DIM
from takeout_rater.faces.immich import ImmichImportError, import_immich_faces
from takeout_rater.indexing.thumbnailer import thumb_path_for_id
from takeout_rater.ui.app import create_app

_COLUMNS = [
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
]


def _face(content: bytes, **overrides: object) -> dict[str, object]:
    # Immich stores embeddings unnormalised.
    vector = np.random.default_rng(len(content)).normal(size=EMBEDDING_DIM) * 5
    return {
        "sha1": hashlib.sha1(content).hexdigest(),
        "size_bytes": len(content),
        "image_width": 1440,
        "image_height": 1080,
        "x1": 144,
        "y1": 108,
        "x2": 288,
        "y2": 216,
        "person_id": "",
        "person_name": "",
        "person_hidden": "f",
        "model": "",
        "embedding": "[" + ",".join(f"{v:.6g}" for v in vector) + "]",
    } | overrides


def _export_bytes(faces: list[dict[str, object]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, _COLUMNS)
    writer.writeheader()
    writer.writerows(faces)
    return gzip.compress(out.getvalue().encode())


def _write_export(tmp_path: Path, faces: list[dict[str, object]]) -> Path:
    path = tmp_path / "immich-faces.csv.gz"
    path.write_bytes(_export_bytes(faces))
    return path


def _add_photo(conn: sqlite3.Connection, root: Path, name: str, content: bytes) -> int:
    (root / name).write_bytes(content)
    cur = conn.execute(
        "INSERT INTO assets (relpath, filename, ext, size_bytes, indexed_at)"
        " VALUES (?, ?, '.jpg', ?, 0)",
        (name, name, len(content)),
    )
    conn.commit()
    return cur.lastrowid


@pytest.fixture()
def conn(tmp_path: Path) -> sqlite3.Connection:
    return open_library_db(tmp_path)


def _people(conn: sqlite3.Connection) -> dict[str | None, int]:
    [run] = list_face_cluster_runs(conn)
    assert run["method"] == "immich"
    return {c["label"]: c["n_faces"] for c in list_face_clusters_for_run(conn, run["run_id"])}


def test_import_creates_named_people(conn: sqlite3.Connection, tmp_path: Path) -> None:
    first = _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    _add_photo(conn, tmp_path, "b.jpg", b"photo bb")
    export = _write_export(
        tmp_path,
        [
            _face(b"photo a", person_id="p1", person_name="Ada"),
            _face(b"photo a", person_id="p2"),
            _face(b"photo a"),
            _face(b"photo bb", person_id="p1", person_name="Ada"),
            _face(b"not in the library", person_id="p3", person_name="Bob"),
        ],
    )

    result = import_immich_faces(conn, export, tmp_path)

    assert (result.photos_in_export, result.photos_matched) == (3, 2)
    assert (result.faces_in_export, result.faces_imported) == (5, 4)
    assert (result.people, result.named_people) == (2, 1)
    assert _people(conn) == {"Ada": 2, None: 1}
    assert count_faces_for_asset(conn, first) == 3
    [run] = list_face_detection_runs(conn)
    assert run["model_id"] == "buffalo_l"
    assert run["finished_at"] is not None


def test_embeddings_are_normalised(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    face = _face(b"photo a")
    import_immich_faces(conn, _write_export(tmp_path, [face]), tmp_path)

    blob = conn.execute("SELECT embedding FROM face_embeddings").fetchone()[0]
    stored = np.frombuffer(blob, dtype=np.float32)
    source = np.array(str(face["embedding"]).strip("[]").split(","), dtype=np.float32)
    assert np.linalg.norm(stored) == pytest.approx(1.0, abs=1e-5)
    assert stored @ source / np.linalg.norm(source) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("with_thumb", [True, False])
def test_boxes_are_scaled_to_the_thumbnail(
    conn: sqlite3.Connection, tmp_path: Path, with_thumb: bool
) -> None:
    asset_id = _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    size = (512, 384)
    if with_thumb:
        size = (360, 270)  # e.g. a photo smaller than a normal thumbnail
        thumb = thumb_path_for_id(tmp_path / "thumbs", asset_id)
        thumb.parent.mkdir(parents=True)
        Image.new("RGB", size).save(thumb)

    export = _write_export(tmp_path, [_face(b"photo a")])
    import_immich_faces(conn, export, tmp_path, thumbs_dir=tmp_path / "thumbs")

    box = conn.execute("SELECT bbox_x1, bbox_y1, bbox_x2, bbox_y2 FROM face_embeddings").fetchone()
    assert tuple(box) == pytest.approx(
        (size[0] * 0.1, size[1] * 0.1, size[0] * 0.2, size[1] * 0.2), abs=0.01
    )


def test_same_size_but_other_contents_does_not_match(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    with pytest.raises(ImmichImportError, match="nothing was imported"):
        import_immich_faces(conn, _write_export(tmp_path, [_face(b"photo z")]), tmp_path)
    assert list_face_detection_runs(conn) == []


def test_only_files_of_a_matching_size_are_read(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    _add_photo(conn, tmp_path, "long.jpg", b"a much longer photo")
    totals = set()
    import_immich_faces(
        conn,
        _write_export(tmp_path, [_face(b"photo a")]),
        tmp_path,
        on_progress=lambda done, total, current: totals.add(total),
    )
    assert totals == {1}


def test_hidden_people_are_not_brought_back(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    face = _face(b"photo a", person_id="p1", person_name="Ada", person_hidden="t")
    result = import_immich_faces(conn, _write_export(tmp_path, [face]), tmp_path)
    assert (result.faces_imported, result.people) == (1, 0)


def test_new_import_replaces_the_earlier_one(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    for name in ("Ada", "Ada L."):
        face = _face(b"photo a", person_id="p1", person_name=name)
        import_immich_faces(conn, _write_export(tmp_path, [face]), tmp_path)
    assert _people(conn) == {"Ada L.": 1}
    assert len(list_face_detection_runs(conn)) == 1


def test_cancelled_import_changes_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    export = _write_export(tmp_path, [_face(b"photo a", person_id="p1", person_name="Ada")])
    import_immich_faces(conn, export, tmp_path)

    result = import_immich_faces(conn, export, tmp_path, should_cancel=lambda: True)

    assert result.cancelled
    assert _people(conn) == {"Ada": 1}


def test_cancel_while_storing_changes_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    for name in ("Ada", "Eve"):
        face = _face(b"photo a", person_id="p1", person_name=name)
        # Cancelled as soon as the new detection run has been inserted.
        result = import_immich_faces(
            conn,
            _write_export(tmp_path, [face]),
            tmp_path,
            should_cancel=lambda name=name: name == "Eve" and conn.in_transaction,
        )
    assert result.cancelled
    assert result.faces_imported == 0
    assert _people(conn) == {"Ada": 1}


def test_failed_replacement_changes_nothing(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    export = _write_export(tmp_path, [_face(b"photo a", person_id="p1", person_name="Ada")])
    import_immich_faces(conn, export, tmp_path)

    def fail(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr("takeout_rater.faces.immich.delete_face_detection_run", fail)
    with pytest.raises(sqlite3.OperationalError):
        import_immich_faces(conn, export, tmp_path)
    assert len(list_face_detection_runs(conn)) == 1
    assert _people(conn) == {"Ada": 1}


def test_detect_faces_keeps_the_import(conn: sqlite3.Connection, tmp_path: Path) -> None:
    asset_id = _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    export = _write_export(tmp_path, [_face(b"photo a", person_id="p1", person_name="Ada")])
    import_immich_faces(conn, export, tmp_path)
    local_run = insert_face_detection_run(conn, "buffalo_l", '{"det_thresh":0.5}')
    conn.execute(
        "INSERT INTO face_embeddings (asset_id, run_id, face_index, bbox_x1, bbox_y1, bbox_x2,"
        " bbox_y2, embedding, computed_at) VALUES (?, ?, 0, 0, 0, 1, 1, x'00', 0)",
        (asset_id, local_run),
    )
    # The same face, found by both runs.
    assert count_faces_for_asset(conn, asset_id) == 1

    clear_face_detection_data(conn)

    assert [r["run_id"] for r in list_face_detection_runs(conn)] == [local_run - 1]
    assert _people(conn) == {"Ada": 1}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "not an Immich face export"),
        (b"a,b\n1,2\n", "not an Immich face export"),
        (_export_bytes([]), "contains no faces"),
        (_export_bytes([_face(b"photo a")])[:-40], "damaged or incomplete"),
    ],
)
def test_unusable_export_is_reported(
    conn: sqlite3.Connection, tmp_path: Path, content: bytes, message: str
) -> None:
    path = tmp_path / "export"
    path.write_bytes(content)
    with pytest.raises(ImmichImportError, match=message):
        import_immich_faces(conn, path, tmp_path)


# ---------------------------------------------------------------------------
# API and page
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(conn: sqlite3.Connection, tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path, conn, db_root=tmp_path))


def _run_import(client: TestClient, content: bytes) -> dict:
    resp = client.post(
        "/api/jobs/import_immich_faces/start", files={"file": ("faces.csv.gz", content)}
    )
    assert resp.status_code == 200
    for _ in range(100):
        status = client.get("/api/jobs/status?job_type=import_immich_faces").json()
        if status["done"]:
            return status
        time.sleep(0.05)
    raise AssertionError("import did not finish")


def test_import_job(client: TestClient, conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_photo(conn, tmp_path, "a.jpg", b"photo a")
    face = _face(b"photo a", person_id="p1", person_name="Ada")

    status = _run_import(client, _export_bytes([face]))

    assert status["error"] is None
    assert "1 people (1 named)" in status["message"]
    [run] = client.get("/api/faces/cluster-runs").json()
    [person] = client.get(f"/api/faces/clusters/{run['run_id']}").json()
    assert person["label"] == "Ada"
    page = client.get(f"/faces/clusters/{person['cluster_id']}").text
    assert "Ada" in page
    assert "confidence=" not in page


def test_import_job_reports_a_wrong_file(client: TestClient) -> None:
    status = _run_import(client, b"hello")
    assert "not an Immich face export" in status["error"]


def test_cancel_without_a_running_import(client: TestClient) -> None:
    assert client.post("/api/jobs/import_immich_faces/cancel").status_code == 404


def test_faces_page_offers_the_import(client: TestClient) -> None:
    page = client.get("/faces").text
    assert "Import from Immich" in page
    assert "docker exec -i immich_postgres" in page
