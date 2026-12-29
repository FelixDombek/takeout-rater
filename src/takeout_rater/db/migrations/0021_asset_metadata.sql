-- Schema v27: store raw sidecar JSON, EXIF JSON, and PNGInfo metadata in the DB
-- alongside a trigram FTS5 index so all photo metadata is searchable and the detail
-- view does not need to re-read original files from disk.

CREATE TABLE IF NOT EXISTS asset_metadata (
    asset_id           INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    sidecar_json       TEXT,
    exif_json          TEXT,
    pnginfo_json       TEXT,
    search_text        TEXT NOT NULL DEFAULT '',
    search_text_folded TEXT NOT NULL DEFAULT '',
    indexed_at         INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS asset_metadata_fts USING fts5(
    search_text_folded,
    content = 'asset_metadata',
    content_rowid = 'asset_id',
    tokenize = 'trigram'
);

CREATE TRIGGER IF NOT EXISTS asset_metadata_ai AFTER INSERT ON asset_metadata BEGIN
    INSERT INTO asset_metadata_fts (rowid, search_text_folded)
    VALUES (new.asset_id, new.search_text_folded);
END;

CREATE TRIGGER IF NOT EXISTS asset_metadata_ad AFTER DELETE ON asset_metadata BEGIN
    INSERT INTO asset_metadata_fts (asset_metadata_fts, rowid, search_text_folded)
    VALUES ('delete', old.asset_id, old.search_text_folded);
END;

CREATE TRIGGER IF NOT EXISTS asset_metadata_au AFTER UPDATE ON asset_metadata BEGIN
    INSERT INTO asset_metadata_fts (asset_metadata_fts, rowid, search_text_folded)
    VALUES ('delete', old.asset_id, old.search_text_folded);
    INSERT INTO asset_metadata_fts (rowid, search_text_folded)
    VALUES (new.asset_id, new.search_text_folded);
END;

PRAGMA user_version = 27;
