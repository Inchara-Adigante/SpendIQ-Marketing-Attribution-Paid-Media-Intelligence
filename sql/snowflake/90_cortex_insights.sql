-- =====================================================================
-- 90_cortex_insights.sql  |  In-warehouse AI commentary with Snowflake Cortex
-- Snowflake only (Cortex functions do not exist in DuckDB). Run after the pipeline
-- has written mart_reconciliation, mart_channel_weekly and mart_budget_recommendation.
--
-- Model choice: any Cortex LLM enabled in your account/region. Check availability in
-- the Snowflake docs ("Cortex LLM functions: availability") and adjust below.
-- =====================================================================

SET cortex_model = 'claude-sonnet-4-5';

-- 1) One-paragraph analyst note per channel: attribution vs. incrementality
CREATE OR REPLACE TABLE ai_channel_commentary AS
SELECT
    channel,
    SNOWFLAKE.CORTEX.COMPLETE(
        $cortex_model,
        'You are a marketing measurement analyst. In 3 sentences, explain to a media buyer what these '
        || 'numbers mean and what to do. Use only these numbers. '
        || 'Channel: ' || channel
        || '; spend: $' || TO_VARCHAR(ROUND(spend))
        || '; last-touch conversions: ' || TO_VARCHAR(ROUND(conv_last_touch))
        || '; Markov multi-touch conversions: ' || TO_VARCHAR(ROUND(conv_markov))
        || '; experiment-measured incremental conversions: ' || TO_VARCHAR(ROUND(exp_incremental_conversions))
        || ' (95% CI ' || TO_VARCHAR(ROUND(exp_ci_low)) || '-' || TO_VARCHAR(ROUND(exp_ci_high)) || ')'
        || '; experiment p-value: ' || TO_VARCHAR(ROUND(exp_p_value, 3))
        || '; last-touch CAC: $' || TO_VARCHAR(ROUND(cac_last_touch))
        || '; incremental CAC: $' || TO_VARCHAR(ROUND(cac_incremental))
        || '; 180-day iROAS: ' || TO_VARCHAR(ROUND(iroas_180d, 2))
    ) AS commentary
FROM mart_reconciliation;

-- 2) Weekly KPI anomaly explanations: flag weeks where attributed CAC moves > 25% WoW
CREATE OR REPLACE TABLE ai_weekly_anomalies AS
WITH wk AS (
    SELECT
        week_start, channel, spend, conv_linear,
        spend / NULLIF(conv_linear, 0) AS cac,
        LAG(spend / NULLIF(conv_linear, 0)) OVER (PARTITION BY channel ORDER BY week_start) AS prev_cac,
        LAG(spend) OVER (PARTITION BY channel ORDER BY week_start) AS prev_spend
    FROM mart_channel_weekly
)
SELECT
    week_start, channel, cac, prev_cac, spend, prev_spend,
    SNOWFLAKE.CORTEX.COMPLETE(
        $cortex_model,
        'In 2 sentences, give the most likely explanation and one next step for this paid media KPI change. '
        || channel || ' week of ' || TO_VARCHAR(week_start)
        || ': CAC moved from $' || TO_VARCHAR(ROUND(prev_cac)) || ' to $' || TO_VARCHAR(ROUND(cac))
        || ' while weekly spend moved from $' || TO_VARCHAR(ROUND(prev_spend)) || ' to $' || TO_VARCHAR(ROUND(spend)) || '.'
    ) AS explanation
FROM wk
WHERE prev_cac IS NOT NULL AND ABS(cac / prev_cac - 1) > 0.25;

-- 3) Executive summary of the budget recommendation in one call
CREATE OR REPLACE TABLE ai_budget_summary AS
SELECT SNOWFLAKE.CORTEX.COMPLETE(
    $cortex_model,
    'Summarize this weekly budget reallocation for a CMO in 4 bullet points, including risks: '
    || LISTAGG(channel || ': $' || TO_VARCHAR(ROUND(current_weekly_spend)) || ' -> $'
               || TO_VARCHAR(ROUND(recommended_weekly_spend)) || ' (' || TO_VARCHAR(ROUND(spend_change_pct * 100))
               || '%), elasticity ' || TO_VARCHAR(ROUND(elasticity, 2)), '; ')
) AS summary
FROM mart_budget_recommendation;
