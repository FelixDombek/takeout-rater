-- Migration: version 23 → 24
-- Merge SimpleScorer's three separate variants ('blur', 'luminosity', 'noise')
-- into a single 'default' variant producing all four metrics in one pass.

UPDATE OR REPLACE asset_scores
SET variant_id = 'default'
WHERE scorer_id = 'simple'
  AND variant_id IN ('blur', 'luminosity', 'noise');

-- Mark partially migrated assets (e.g. only legacy 'blur' was scored, so
-- brightness/contrast/noise are missing) with scorer_version='0' so the next
-- normal scoring run fills in the missing metrics while keeping existing
-- scores visible in the meantime.
UPDATE asset_scores
SET scorer_version = '0'
WHERE scorer_id = 'simple'
  AND variant_id = 'default'
  AND asset_id IN (
      SELECT asset_id
      FROM asset_scores
      WHERE scorer_id = 'simple'
        AND variant_id = 'default'
      GROUP BY asset_id
      HAVING COUNT(DISTINCT metric_key) < 4
  );

UPDATE view_presets
SET sort_by = REPLACE(
    REPLACE(
        REPLACE(sort_by, 'simple:blur:', 'simple:default:'),
        'simple:luminosity:',
        'simple:default:'
    ),
    'simple:noise:',
    'simple:default:'
)
WHERE sort_by LIKE 'simple:blur:%'
   OR sort_by LIKE 'simple:luminosity:%'
   OR sort_by LIKE 'simple:noise:%';

PRAGMA user_version = 24;
