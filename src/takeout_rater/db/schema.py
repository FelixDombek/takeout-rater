"""SQLite schema management: initializing fresh databases and verifying version."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from takeout_rater.db.repairs import apply_repairs

# Directory containing the schema SQL file
_MIGRATIONS_DIR = Path(__file__).parent / "migrations"

# The single schema version this codebase targets.
CURRENT_SCHEMA_VERSION: int = 30


class SchemaMismatchError(RuntimeError):
    """Raised when the on-disk database has an incompatible schema version."""

    def __init__(self, found_version: int) -> None:
        self.found_version = found_version
        super().__init__(
            f"Database schema version {found_version} is incompatible with the current "
            f"application (requires version {CURRENT_SCHEMA_VERSION}). "
            "Please delete the library database and run a full re-scan of your Takeout folder."
        )


def migrate(conn: sqlite3.Connection) -> None:
    """Initialize a fresh database or verify an existing one matches the current schema.

    For a fresh database (``user_version == 0``) the consolidated schema is
    created and ``user_version`` is set to :data:`CURRENT_SCHEMA_VERSION`.

    If the database already exists at :data:`CURRENT_SCHEMA_VERSION` this
    function is a no-op. Any other version raises :class:`SchemaMismatchError`.
    """
    current_version: int = conn.execute("PRAGMA user_version").fetchone()[0]

    if current_version == CURRENT_SCHEMA_VERSION:
        apply_repairs(conn)
        return

    if current_version == 0:
        sql = (_MIGRATIONS_DIR / "0001_initial_schema.sql").read_text(encoding="utf-8")
        conn.executescript(sql)
        conn.commit()
        apply_repairs(conn)
        return

    raise SchemaMismatchError(current_version)
