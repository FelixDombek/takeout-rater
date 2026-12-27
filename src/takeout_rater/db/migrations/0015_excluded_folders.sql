-- Migration: version 20 → 21
-- Folders the user has hidden from the Assets page.  Paths are relative to the
-- photos root with "/" separators (like assets.relpath) and no trailing slash;
-- an entry also covers everything below it.

CREATE TABLE IF NOT EXISTS excluded_folders (
    id          INTEGER PRIMARY KEY,
    relpath     TEXT NOT NULL UNIQUE,
    created_at  INTEGER NOT NULL
);

PRAGMA user_version = 21;
