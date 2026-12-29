-- Schema v30: per-asset multi-label tagger predictions (e.g. WD-EVA02-Large-Tagger-v3)

CREATE TABLE IF NOT EXISTS asset_tags (
    asset_id    INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    model_id    TEXT    NOT NULL,
    tags_json   TEXT    NOT NULL,
    tagged_at   INTEGER NOT NULL,
    PRIMARY KEY (asset_id, model_id)
);

CREATE INDEX IF NOT EXISTS idx_asset_tags_model ON asset_tags (model_id, asset_id);

PRAGMA user_version = 30;
