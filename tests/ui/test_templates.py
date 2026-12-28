"""Validate that every HTML template parses cleanly with Jinja2."""

from __future__ import annotations

from takeout_rater.ui import app as app_module


def test_all_templates_parse_as_valid_jinja() -> None:
    templates = sorted(app_module._TEMPLATES_DIR.glob("*.html"))
    assert templates, "Expected at least one Jinja2 template"
    env = app_module._make_templates(app_module._TEMPLATES_DIR)._env  # type: ignore[attr-defined]
    for template in templates:
        source = template.read_text(encoding="utf-8")
        env.parse(source, name=template.name)
