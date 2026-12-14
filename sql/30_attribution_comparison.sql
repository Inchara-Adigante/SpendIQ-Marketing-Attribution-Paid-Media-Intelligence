-- =====================================================================
-- 30_attribution_comparison.sql  |  Where do the models disagree?
-- Share of credit per channel by model, and the swing vs. last-touch.
-- =====================================================================

CREATE OR REPLACE TABLE mart_attribution_comparison AS
WITH shares AS (
    SELECT
        model,
        channel,
        attributed_conversions,
        attributed_conversions / SUM(attributed_conversions) OVER (PARTITION BY model) AS credit_share
    FROM mart_channel_attributed
),
lt AS (
    SELECT channel, attributed_conversions AS lt_conversions, credit_share AS lt_share
    FROM shares WHERE model = 'last_touch'
)
SELECT
    s.model,
    s.channel,
    s.attributed_conversions,
    s.credit_share,
    lt.lt_conversions,
    s.credit_share - lt.lt_share                                  AS share_delta_vs_last_touch,
    s.attributed_conversions / NULLIF(lt.lt_conversions, 0) - 1  AS pct_change_vs_last_touch
FROM shares s
JOIN lt ON lt.channel = s.channel;

-- Path diagnostics: how multi-touch is this customer base?
CREATE OR REPLACE TABLE mart_path_diagnostics AS
SELECT
    CASE WHEN path_length >= 6 THEN '6+' ELSE CAST(path_length AS VARCHAR) END AS touches_in_path,
    COUNT(DISTINCT conversion_id)                                               AS conversions,
    AVG(days_before_conversion)                                                 AS avg_days_touch_to_conversion
FROM int_conversion_paths
GROUP BY 1;
