-- Deletion candidate queue for batch review and removal (schema v25)
CREATE TABLE IF NOT EXISTS deletion_candidates (
    asset_id    INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    added_at    INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_deletion_candidates_added_at
    ON deletion_candidates (added_at DESC, asset_id DESC);

PRAGMA user_version = 25;
