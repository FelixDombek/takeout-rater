-- Schema v29: partial index for O(1) geotagged-asset detection on /assets
-- when no place names have been geocoded yet.

CREATE INDEX IF NOT EXISTS idx_assets_geotagged
    ON assets (id)
    WHERE geo_lat != 0 OR geo_lon != 0 OR geo_exif_lat != 0 OR geo_exif_lon != 0;

PRAGMA user_version = 29;
