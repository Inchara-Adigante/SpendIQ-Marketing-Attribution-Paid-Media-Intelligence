-- =====================================================================
-- 10_attribution_models.sql  |  Rule-based attribution: one row per
-- (model, conversion, touch) with fractional credit that sums to 1.0
--
--   first_touch     100% to the first touch in the lookback window
--   last_touch      100% to the last touch before conversion
--   linear          equal split across all touches
--   time_decay      weight = 0.5 ^ (days_before_conversion / 7-day half-life)
--   position_based  U-shaped: 40% first, 40% last, 20% split across middle
--
-- The data-driven (Markov chain) model is computed in Python and loaded
-- into attribution_credits_markov, then unioned in 11_attribution_union.sql.
-- =====================================================================

CREATE OR REPLACE TABLE attribution_credits AS
WITH decay AS (
    SELECT
        p.*,
        POWER(0.5, p.days_before_conversion / 7.0) AS raw_decay
    FROM int_conversion_paths p
),
decay_norm AS (
    SELECT
        d.*,
        d.raw_decay / SUM(d.raw_decay) OVER (PARTITION BY d.conversion_id) AS decay_weight
    FROM decay d
),
weights AS (
    SELECT
        conversion_id, campaign_id, channel, revenue,
        CASE WHEN touch_seq = 1 THEN 1.0 ELSE 0.0 END                         AS w_first_touch,
        CASE WHEN touch_seq_desc = 1 THEN 1.0 ELSE 0.0 END                    AS w_last_touch,
        1.0 / path_length                                                     AS w_linear,
        decay_weight                                                          AS w_time_decay,
        CASE
            WHEN path_length = 1 THEN 1.0
            WHEN path_length = 2 THEN 0.5
            WHEN touch_seq = 1 OR touch_seq_desc = 1 THEN 0.4
            ELSE 0.2 / (path_length - 2)
        END                                                                   AS w_position_based
    FROM decay_norm
)
SELECT 'first_touch'    AS model, conversion_id, campaign_id, channel, w_first_touch    AS credit, w_first_touch    * revenue AS revenue_credit FROM weights WHERE w_first_touch > 0
UNION ALL
SELECT 'last_touch'     AS model, conversion_id, campaign_id, channel, w_last_touch     AS credit, w_last_touch     * revenue AS revenue_credit FROM weights WHERE w_last_touch > 0
UNION ALL
SELECT 'linear'         AS model, conversion_id, campaign_id, channel, w_linear         AS credit, w_linear         * revenue AS revenue_credit FROM weights
UNION ALL
SELECT 'time_decay'     AS model, conversion_id, campaign_id, channel, w_time_decay     AS credit, w_time_decay     * revenue AS revenue_credit FROM weights
UNION ALL
SELECT 'position_based' AS model, conversion_id, campaign_id, channel, w_position_based AS credit, w_position_based * revenue AS revenue_credit FROM weights;

-- Conversions with no paid touch in the lookback window are "organic / unattributed".
CREATE OR REPLACE TABLE attribution_unattributed AS
SELECT cv.conversion_id, cv.revenue
FROM stg_conversions cv
WHERE NOT EXISTS (SELECT 1 FROM int_conversion_paths p WHERE p.conversion_id = cv.conversion_id);
