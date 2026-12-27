"""Static files are linked with a version so browsers never use outdated copies."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.ui import app as app_module


def test_url_changes_with_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    css = tmp_path / "sidebar.css"
    css.write_text("a {}")
    monkeypatch.setattr(app_module, "_STATIC_DIR", tmp_path)
    client = TestClient(app_module.create_app(None, None))

    def link() -> str:
        return re.search(r'href="(/static/sidebar\.css[^"]*)"', client.get("/setup").text)[1]

    first = link()
    assert "?v=" in first
    assert client.get(first).text == "a {}"
    os.utime(css, (1, 1))
    assert link() != first


def test_templates_link_static_files_through_static_url() -> None:
    for template in app_module._TEMPLATES_DIR.glob("*.html"):
        html = template.read_text(encoding="utf-8")
        assert not re.search(r'(href|src)="/static/', html), template.name
        for path in re.findall(r"static_url\('([^']+)'\)", html):
            assert (app_module._STATIC_DIR / path).is_file(), f"{template.name}: {path}"
