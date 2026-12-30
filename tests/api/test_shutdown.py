"""Tests for stopping the server from the Setup page."""

from __future__ import annotations

from fastapi.testclient import TestClient

from takeout_rater.ui.app import create_app

_HEADERS = {"X-Takeout-Rater": "shutdown"}


def test_shutdown_stops_server_and_shows_button() -> None:
    app = create_app(None, None)
    stopped: list[bool] = []
    app.state.request_shutdown = lambda: stopped.append(True)
    client = TestClient(app)

    assert 'id="btn-quit"' in client.get("/setup").text
    assert client.post("/api/server/shutdown").status_code == 403
    assert not stopped

    response = client.post("/api/server/shutdown", headers=_HEADERS)
    assert response.status_code == 200
    assert stopped == [True]


def test_shutdown_unavailable_without_a_server() -> None:
    client = TestClient(create_app(None, None))

    assert 'id="btn-quit"' not in client.get("/setup").text
    assert client.post("/api/server/shutdown", headers=_HEADERS).status_code == 501
