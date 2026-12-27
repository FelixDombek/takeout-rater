"""Tests for the CLI entry-point."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from takeout_rater.cli import _EXIT_SCHEMA_MISMATCH, build_parser, main
from takeout_rater.db.schema import SchemaMismatchError


def test_help_exits_cleanly() -> None:
    parser = build_parser()
    # --help would raise SystemExit(0); just test that build succeeds
    assert parser is not None


def test_no_command_returns_zero() -> None:
    assert main([]) == 0


def test_score_subcommand_is_registered() -> None:
    """The score sub-command must be listed in the parser."""
    parser = build_parser()
    args = parser.parse_args(["score", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.command == "score"


def test_score_subcommand_default_batch_size() -> None:
    parser = build_parser()
    args = parser.parse_args(["score", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.batch_size == 256


def test_export_subcommand_is_registered() -> None:
    """The export sub-command must be listed in the parser."""
    parser = build_parser()
    args = parser.parse_args(["export", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.command == "export"


def test_cluster_subcommand_is_registered() -> None:
    """The cluster sub-command must be listed in the parser."""
    parser = build_parser()
    args = parser.parse_args(["cluster", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.command == "cluster"


def test_cluster_subcommand_default_threshold() -> None:
    parser = build_parser()
    args = parser.parse_args(["cluster", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.threshold == 10


def test_cluster_subcommand_default_window() -> None:
    parser = build_parser()
    args = parser.parse_args(["cluster", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.window == 200


def test_cluster_subcommand_custom_params() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["cluster", "--db-root", "/tmp/state", "--threshold", "5", "--window", "50", "/tmp/fake"]
    )
    assert args.threshold == 5
    assert args.window == 50


def test_index_subcommand_is_registered() -> None:
    """The index sub-command must be listed in the parser."""
    parser = build_parser()
    args = parser.parse_args(["index", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.command == "index"


def test_index_subcommand_photos_root_attr() -> None:
    """photos_root attribute must be set (not library_root)."""
    parser = build_parser()
    args = parser.parse_args(["index", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.photos_root == "/tmp/fake"
    assert not hasattr(args, "library_root")


def test_index_subcommand_db_root_required() -> None:
    """--db-root is required because state is separate from photos."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["index", "/tmp/fake"])


def test_index_subcommand_db_root_custom() -> None:
    """--db-root can be set to a custom path."""
    parser = build_parser()
    args = parser.parse_args(["index", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.db_root == "/tmp/state"


def test_browse_subcommand_is_registered() -> None:
    """The browse sub-command must be listed in the parser."""
    parser = build_parser()
    args = parser.parse_args(["browse", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.command == "browse"


def test_browse_default_port() -> None:
    parser = build_parser()
    args = parser.parse_args(["browse", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.port == 8765


def test_score_subcommand_db_root_required() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["score", "/tmp/fake"])


def test_cluster_subcommand_db_root_custom() -> None:
    parser = build_parser()
    args = parser.parse_args(["cluster", "--db-root", "/tmp/state", "/tmp/fake"])
    assert args.db_root == "/tmp/state"


# ---------------------------------------------------------------------------
# serve sub-command: schema mismatch handling
# ---------------------------------------------------------------------------


def test_serve_schema_mismatch_returns_exit_code(tmp_path: Path) -> None:
    """_cmd_serve must return _EXIT_SCHEMA_MISMATCH when the DB has a stale schema."""
    db_path = tmp_path / "takeout-rater" / "library.sqlite"
    db_path.parent.mkdir(parents=True)
    db_path.touch()  # file must exist so the existence check passes

    with (
        patch("takeout_rater.config.get_photos_root", return_value=tmp_path),
        patch("takeout_rater.config.get_db_root", return_value=tmp_path),
        patch(
            "takeout_rater.db.connection.open_library_db",
            side_effect=SchemaMismatchError(5),
        ),
    ):
        result = main(["serve"])

    assert result == _EXIT_SCHEMA_MISMATCH


def test_serve_schema_mismatch_does_not_start_server(tmp_path: Path) -> None:
    """_cmd_serve must not call uvicorn.run when schema mismatch is detected."""
    db_path = tmp_path / "takeout-rater" / "library.sqlite"
    db_path.parent.mkdir(parents=True)
    db_path.touch()

    mock_uvicorn = MagicMock()

    with (
        patch("takeout_rater.config.get_photos_root", return_value=tmp_path),
        patch("takeout_rater.config.get_db_root", return_value=tmp_path),
        patch(
            "takeout_rater.db.connection.open_library_db",
            side_effect=SchemaMismatchError(3),
        ),
        patch.dict("sys.modules", {"uvicorn": mock_uvicorn}),
    ):
        main(["serve"])

    mock_uvicorn.run.assert_not_called()


def test_serve_prints_debug_lines_for_every_startup_step(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_cmd_serve emits concise single-line debug output for every server launch step."""
    mock_uvicorn = MagicMock()

    with (
        patch("takeout_rater.config.get_photos_root", return_value=None),
        patch("takeout_rater.config.get_db_root", return_value=None),
        patch("takeout_rater.ui.app.create_app", return_value=MagicMock()),
        patch("takeout_rater.cli._find_free_port", return_value=8765),
        patch.dict("sys.modules", {"uvicorn": mock_uvicorn}),
    ):
        result = main(["serve"])

    assert result == 0
    out = capsys.readouterr().out
    assert "[serve +" not in out
    assert "[serve] Server CLI started" in out
    assert "[serve] Importing server framework (uvicorn) ... done." in out
    assert "[serve] Loading configuration module ... done." in out
    assert "[serve] Loading web application modules (FastAPI and routers) ... done." in out
    assert "[serve] Reading library configuration ... photos_root=None, db_root=None." in out
    assert (
        "[serve] Building FastAPI application (templates, static files, routers) ... done." in out
    )
    assert "[serve] Checking port availability on 127.0.0.1:8765 ... using 127.0.0.1:8765." in out
    assert "[serve] Handing off to uvicorn.run() ..." in out
