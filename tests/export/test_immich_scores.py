"""Tests for sending scores to Immich, against a small stand-in for the add-on's API."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import upsert_asset
from takeout_rater.db.schema import CURRENT_SCHEMA_VERSION, migrate
from takeout_rater.export import immich_scores
from takeout_rater.export.immich_scores import (
    ImmichClient,
    ImmichSendError,
    normalize_server_url,
    send_scores,
)
from takeout_rater.scoring.scorers.registry import list_specs
from takeout_rater.ui.app import create_app

API_KEY = "Key123"


class FakeImmich:
    """Records what is sent; ``photos`` are the SHA-1 hashes the server knows."""

    def __init__(self) -> None:
        self.photos: set[str] = set()
        self.metrics: dict[str, dict] = {}
        self.scores: dict[str, dict[str, float]] = {}
        self.requests = 0
        self.status: int | None = None
        self.url = ""

    def handle(self, method: str, path: str, api_key: str | None, body: dict | None) -> tuple:
        self.requests += 1
        if self.status:
            return self.status, {"message": "went wrong"}
        if api_key != API_KEY:
            return 401, {"message": "Invalid API key"}
        if (method, path) == ("GET", "/api/rater/metrics"):
            return 200, {"metrics": list(self.metrics.values())}
        if (method, path) == ("PUT", "/api/rater/metrics"):
            self.metrics.update({metric["key"]: metric for metric in body["metrics"]})
            return 204, None
        if (method, path) == ("PUT", "/api/rater/scores"):
            known = [asset for asset in body["assets"] if asset["checksum"] in self.photos]
            for asset in known:
                values = zip(body["metrics"], asset["values"], strict=True)
                self.scores.setdefault(asset["checksum"], {}).update(
                    {key: value for key, value in values if value is not None}
                )
            return 200, {"matched": len(known)}
        return 404, {"message": "Not found"}


@pytest.fixture()
def immich() -> Iterator[FakeImmich]:
    fake = FakeImmich()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            status, reply = fake.handle(
                self.command, self.path, self.headers.get("x-api-key"), body
            )
            self.send_response(status)
            if 300 <= status < 400:
                self.send_header("Location", "https://elsewhere.test/")
            content = b"" if reply is None else json.dumps(reply).encode()
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        do_GET = do_PUT = _answer

        def log_message(self, *_args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}"
    yield fake
    server.shutdown()
    server.server_close()


@pytest.fixture()
def conn(tmp_path: Path) -> sqlite3.Connection:
    return open_library_db(tmp_path)


def _add_photo(conn: sqlite3.Connection, root: Path, name: str, content: bytes) -> int:
    (root / name).write_bytes(content)
    return upsert_asset(
        conn,
        {
            "relpath": name,
            "filename": name,
            "ext": ".jpg",
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "mime": "image/jpeg",
            "indexed_at": int(time.time()),
        },
    )


def _add_score(conn: sqlite3.Connection, asset_id: int, key: str, value: float) -> None:
    scorer_id, variant_id, metric_key = key.split(":")
    conn.execute(
        "INSERT OR REPLACE INTO asset_scores"
        " (asset_id, scorer_id, variant_id, metric_key, value) VALUES (?, ?, ?, ?, ?)",
        (asset_id, scorer_id, variant_id, metric_key, value),
    )
    conn.commit()


def _sha1(content: bytes) -> str:
    return hashlib.sha1(content).hexdigest()


def _send(conn: sqlite3.Connection, root: Path, immich: FakeImmich, **kwargs: object):
    return send_scores(conn, root, ImmichClient(immich.url, API_KEY), list_specs(), **kwargs)


SHARPNESS = "simple:default:sharpness"
NOISE = "simple:default:noise"


def test_sends_scores_of_photos_that_immich_has(
    conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich
) -> None:
    both = _add_photo(conn, tmp_path, "both.jpg", b"both")
    one = _add_photo(conn, tmp_path, "one.jpg", b"one")
    other = _add_photo(conn, tmp_path, "other.jpg", b"not in immich")
    _add_photo(conn, tmp_path, "unscored.jpg", b"unscored")
    _add_score(conn, both, SHARPNESS, 40.5)
    _add_score(conn, both, NOISE, 3)
    _add_score(conn, one, NOISE, 7)
    _add_score(conn, other, NOISE, 9)
    _add_score(conn, one, "gone:v1:score", 1)
    immich.photos = {_sha1(b"both"), _sha1(b"one"), _sha1(b"unscored")}

    result = _send(conn, tmp_path, immich)

    assert (result.photos, result.processed, result.matched, result.metrics) == (3, 3, 2, 2)
    assert immich.scores == {
        _sha1(b"both"): {SHARPNESS: 40.5, NOISE: 3},
        _sha1(b"one"): {NOISE: 7},
    }
    assert set(immich.metrics) == {SHARPNESS, NOISE}
    assert immich.metrics[NOISE]["name"] == "Simple – Noise Level"
    assert immich.metrics[NOISE]["higherIsBetter"] is False
    assert immich.metrics[NOISE]["description"]


def test_reads_each_file_once_until_it_changes(
    conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich
) -> None:
    asset_id = _add_photo(conn, tmp_path, "a.jpg", b"first")
    _add_score(conn, asset_id, NOISE, 1)
    immich.photos = {_sha1(b"first"), _sha1(b"second")}
    _send(conn, tmp_path, immich)

    (tmp_path / "a.jpg").unlink()
    _add_score(conn, asset_id, NOISE, 2)
    assert _send(conn, tmp_path, immich).matched == 1
    assert immich.scores[_sha1(b"first")] == {NOISE: 2}

    assert _add_photo(conn, tmp_path, "a.jpg", b"second") == asset_id
    _send(conn, tmp_path, immich)
    assert immich.scores[_sha1(b"second")] == {NOISE: 2}


def test_continues_after_unreadable_files_and_batches(
    conn: sqlite3.Connection,
    tmp_path: Path,
    immich: FakeImmich,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(immich_scores, "_BATCH_SIZE", 2)
    for number in range(5):
        content = f"photo {number}".encode()
        asset_id = _add_photo(conn, tmp_path, f"{number}.jpg", content)
        _add_score(conn, asset_id, NOISE, number)
        immich.photos.add(_sha1(content))
    (tmp_path / "2.jpg").unlink()
    seen: list[tuple[int, int, str]] = []

    result = _send(conn, tmp_path, immich, on_progress=lambda *args: seen.append(args))

    assert (result.matched, result.unreadable) == (4, 1)
    assert seen[0] == (0, 5, "")
    assert seen[-1] == (5, 5, "4.jpg")
    assert immich.requests == 2 + 3


def test_cancel_stops_before_the_next_request(
    conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich
) -> None:
    _add_score(conn, _add_photo(conn, tmp_path, "a.jpg", b"a"), NOISE, 1)
    result = _send(conn, tmp_path, immich, should_cancel=lambda: True)
    assert result.cancelled
    assert immich.scores == {}


def test_nothing_to_send(conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich) -> None:
    with pytest.raises(ImmichSendError, match="no scores yet"):
        _send(conn, tmp_path, immich)
    assert immich.requests == 0


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (302, "redirects to https://elsewhere.test/"),
        (401, "did not accept the API key"),
        (403, "asset.update"),
        (404, "does not have the takeout-rater add-on"),
        (500, "went wrong"),
        (200, "did not come from an Immich server"),
    ],
)
def test_explains_errors(
    conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich, status: int, message: str
) -> None:
    _add_score(conn, _add_photo(conn, tmp_path, "a.jpg", b"a"), NOISE, 1)
    immich.status = status
    if status == 200:
        immich.handle = lambda *_args: (200, "text")  # type: ignore[method-assign]
    with pytest.raises(ImmichSendError, match=message):
        _send(conn, tmp_path, immich)


def test_server_that_does_not_answer() -> None:
    with pytest.raises(ImmichSendError, match="Could not reach"):
        ImmichClient("127.0.0.1:1", API_KEY).check()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("nas:2283", "http://nas:2283"),
        (" https://photos.test/photos?at=1 ", "https://photos.test"),
        ("http://192.168.1.2:2283/api", "http://192.168.1.2:2283"),
    ],
)
def test_normalize_server_url(url: str, expected: str) -> None:
    assert normalize_server_url(url) == expected


@pytest.mark.parametrize("url", ["", "ftp://nas", "http://", "http://nas:port"])
def test_unusable_server_url(url: str) -> None:
    with pytest.raises(ImmichSendError, match="address"):
        normalize_server_url(url)


def test_unusable_api_key() -> None:
    with pytest.raises(ImmichSendError, match="API key"):
        ImmichClient("http://nas", "two words")


def test_migration_22_adds_the_hash_cache() -> None:
    conn = sqlite3.connect(":memory:")
    migrate(conn)
    conn.executescript("DROP TABLE asset_sha1; PRAGMA user_version = 21;")
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
    assert conn.execute("SELECT COUNT(*) FROM asset_sha1").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# API and page
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(conn: sqlite3.Connection, tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path, conn, db_root=tmp_path))


def _run_job(client: TestClient, url: str, api_key: str) -> dict:
    body = {"server_url": url, "api_key": api_key}
    assert client.post("/api/jobs/send_immich_scores/start", json=body).status_code == 200
    for _ in range(100):
        status = client.get("/api/jobs/status?job_type=send_immich_scores").json()
        if status["done"]:
            return status
        time.sleep(0.05)
    raise AssertionError("send did not finish")


def test_job(
    client: TestClient, conn: sqlite3.Connection, tmp_path: Path, immich: FakeImmich
) -> None:
    for name in ("a", "b"):
        _add_score(conn, _add_photo(conn, tmp_path, name, name.encode()), NOISE, 1)
    immich.photos = {_sha1(b"a")}

    status = _run_job(client, immich.url, API_KEY)
    assert status["error"] is None
    assert "1 score(s) for 1 photo(s)" in status["message"]
    assert "1 photo(s) are not in Immich" in status["message"]

    assert "did not accept" in _run_job(client, immich.url, "wrong")["error"]


def test_job_rejects_bad_input(client: TestClient) -> None:
    body = {"server_url": "", "api_key": API_KEY}
    assert client.post("/api/jobs/send_immich_scores/start", json=body).status_code == 400
    assert client.post("/api/jobs/send_immich_scores/cancel").status_code == 404


def test_scoring_page_offers_the_send(client: TestClient) -> None:
    assert "Send scores to Immich" in client.get("/scoring").text
