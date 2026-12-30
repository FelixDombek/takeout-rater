"""Tests for the CLI entry-point."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from takeout_rater.cli import _EXIT_SCHEMA_MISMATCH, build_parser, main
from takeout_rater.db.schema import SchemaMismatchError


def test_no_command_returns_zero() -> None:
    assert main([]) == 0


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["index", "--db-root", "/tmp/state", "/tmp/fake"],
            {"command": "index", "db_root": "/tmp/state", "photos_root": "/tmp/fake"},
        ),
        (
            ["score", "--db-root", "/tmp/state", "/tmp/fake"],
            {"command": "score", "batch_size": 256},
        ),
        (
            ["export", "--db-root", "/tmp/state", "/tmp/fake"],
            {"command": "export"},
        ),
        (
            ["cluster", "--db-root", "/tmp/state", "/tmp/fake"],
            {"command": "cluster", "db_root": "/tmp/state", "threshold": 10, "window": 200},
        ),
        (
            [
                "cluster",
                "--db-root",
                "/tmp/state",
                "--threshold",
                "5",
                "--window",
                "50",
                "/tmp/fake",
            ],
            {"command": "cluster", "threshold": 5, "window": 50},
        ),
        (
            ["browse", "--db-root", "/tmp/state", "/tmp/fake"],
            {"command": "browse", "port": 8765},
        ),
    ],
)
def test_subcommand_parsing(argv: list[str], expected: dict[str, object]) -> None:
    args = build_parser().parse_args(argv)
    for key, value in expected.items():
        assert getattr(args, key) == value


@pytest.mark.parametrize("subcommand", ["index", "score"])
def test_subcommand_requires_db_root(subcommand: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([subcommand, "/tmp/fake"])


def test_serve_schema_mismatch_exits_without_starting_server(tmp_path: Path) -> None:
    db_path = tmp_path / "takeout-rater" / "library.sqlite"
    db_path.parent.mkdir(parents=True)
    db_path.touch()
    mock_uvicorn = MagicMock()

    with (
        patch("takeout_rater.config.get_photos_root", return_value=tmp_path),
        patch("takeout_rater.config.get_db_root", return_value=tmp_path),
        patch("takeout_rater.db.connection.open_library_db", side_effect=SchemaMismatchError(5)),
        patch.dict("sys.modules", {"uvicorn": mock_uvicorn}),
    ):
        result = main(["serve"])

    assert result == _EXIT_SCHEMA_MISMATCH
    mock_uvicorn.run.assert_not_called()
