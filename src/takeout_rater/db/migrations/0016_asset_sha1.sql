-- Migration: version 21 → 22
-- SHA-1 of the photos' contents, which is how Immich identifies them.  Filled
-- the first time scores are sent to Immich.  A row is only valid while its
-- sha256 equals the asset's, so changed files are read again.

CREATE TABLE IF NOT EXISTS asset_sha1 (
    asset_id  INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    sha256    TEXT NOT NULL,
    sha1      TEXT NOT NULL
);

PRAGMA user_version = 22;
