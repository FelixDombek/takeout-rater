-- Migration: version 22 → 23
-- Per-face quality scores and age/gender estimates, stored per asset and
-- optionally linked to face_embeddings.id so Face Quality and Face Detection
-- can run in any order.

CREATE TABLE IF NOT EXISTS face_attributes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id        INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    face_id         INTEGER REFERENCES face_embeddings(id) ON DELETE SET NULL,
    face_index      INTEGER NOT NULL DEFAULT 0,
    bbox_x1         REAL NOT NULL,
    bbox_y1         REAL NOT NULL,
    bbox_x2         REAL NOT NULL,
    bbox_y2         REAL NOT NULL,
    det_score       REAL,
    age             REAL,
    gender          INTEGER,
    eyes_open       REAL,
    smile           REAL,
    facing_camera   REAL,
    sharpness       REAL,
    visible         REAL,
    quality         REAL,
    computed_at     INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_face_attributes_asset ON face_attributes (asset_id);
CREATE INDEX IF NOT EXISTS idx_face_attributes_face  ON face_attributes (face_id);

PRAGMA user_version = 23;
