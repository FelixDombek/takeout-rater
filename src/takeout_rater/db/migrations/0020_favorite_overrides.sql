-- Schema v26: track explicit user favorite/unfavorite edits so subsequent
-- indexing or rescanning of Takeout sidecars preserves them.

CREATE TABLE IF NOT EXISTS asset_favorite_overrides (
    asset_id    INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    favorited   INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL
);

PRAGMA user_version = 26;
