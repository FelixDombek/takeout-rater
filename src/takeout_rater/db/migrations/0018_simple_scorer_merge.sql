-- Migration: version 23 → 24
-- Merge SimpleScorer's three separate variants ('blur', 'luminosity', 'noise')
-- into a single 'default' variant producing all four metrics in one pass.

UPDATE OR REPLACE asset_scores
SET variant_id = 'default'
WHERE scorer_id = 'simple'
  AND variant_id IN ('blur', 'luminosity', 'noise');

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
