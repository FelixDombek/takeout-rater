-- Schema v28: store auto-generated image captions (Florence-2) alongside a
-- trigram FTS5 index for caption search and prompt fallback in AI quality scorers.

CREATE TABLE IF NOT EXISTS asset_captions (
    asset_id       INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    caption        TEXT    NOT NULL DEFAULT '',
    caption_folded TEXT    NOT NULL DEFAULT '',
    task           TEXT    NOT NULL DEFAULT '<CAPTION>',
    model_id       TEXT    NOT NULL,
    computed_at    INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS asset_captions_fts USING fts5(
    caption_folded,
    content = 'asset_captions',
    content_rowid = 'asset_id',
    tokenize = 'trigram'
);

CREATE TRIGGER IF NOT EXISTS asset_captions_ai AFTER INSERT ON asset_captions BEGIN
    INSERT INTO asset_captions_fts (rowid, caption_folded)
    VALUES (new.asset_id, new.caption_folded);
END;

CREATE TRIGGER IF NOT EXISTS asset_captions_ad AFTER DELETE ON asset_captions BEGIN
    INSERT INTO asset_captions_fts (asset_captions_fts, rowid, caption_folded)
    VALUES ('delete', old.asset_id, old.caption_folded);
END;

CREATE TRIGGER IF NOT EXISTS asset_captions_au AFTER UPDATE ON asset_captions BEGIN
    INSERT INTO asset_captions_fts (asset_captions_fts, rowid, caption_folded)
    VALUES ('delete', old.asset_id, old.caption_folded);
    INSERT INTO asset_captions_fts (rowid, caption_folded)
    VALUES (new.asset_id, new.caption_folded);
END;

PRAGMA user_version = 28;
