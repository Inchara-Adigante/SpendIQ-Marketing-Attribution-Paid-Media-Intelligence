-- =====================================================================
-- 20_channel_performance.sql  |  CAC, ROAS, conversion rate and customer
-- value per channel under every attribution model.
-- Requires: attribution_credits (SQL), attribution_channel_markov (Python)
-- =====================================================================

CREATE OR REPLACE TABLE mart_channel_media AS
SELECT
    c.channel,
    SUM(s.spend)       AS spend,
    SUM(s.impressions) AS impressions,
    SUM(s.clicks)      AS clicks
FROM ad_spend_daily s
JOIN campaigns c ON c.campaign_id = s.campaign_id
GROUP BY 1;

CREATE OR REPLACE TABLE mart_channel_attributed AS
SELECT
    a.model,
    a.channel,
    SUM(a.credit)                              AS attributed_conversions,
    SUM(a.revenue_credit)                      AS attributed_revenue,
    SUM(a.credit * cv.revenue_180d)            AS attributed_revenue_180d,
    SUM(a.credit * cv.gross_profit_180d)       AS attributed_gross_profit_180d
FROM attribution_credits a
JOIN stg_customer_value cv ON cv.conversion_id = a.conversion_id
GROUP BY 1, 2
UNION ALL
SELECT model, channel, attributed_conversions, attributed_revenue,
       attributed_revenue_180d, attributed_gross_profit_180d
FROM attribution_channel_markov;

CREATE OR REPLACE TABLE mart_channel_model_kpis AS
SELECT
    a.model,
    a.channel,
    m.spend,
    m.impressions,
    m.clicks,
    m.clicks * 1.0 / NULLIF(m.impressions, 0)                    AS ctr,
    m.spend * 1000.0 / NULLIF(m.impressions, 0)                  AS cpm,
    a.attributed_conversions,
    a.attributed_conversions / NULLIF(m.clicks, 0)               AS click_conversion_rate,
    a.attributed_conversions * 1000.0 / NULLIF(m.impressions, 0) AS conversions_per_1k_impr,
    m.spend / NULLIF(a.attributed_conversions, 0)                AS cac,
    a.attributed_revenue / NULLIF(m.spend, 0)                    AS roas,
    a.attributed_revenue_180d / NULLIF(m.spend, 0)               AS roas_180d,
    (a.attributed_gross_profit_180d / NULLIF(a.attributed_conversions, 0))
        / NULLIF(m.spend / NULLIF(a.attributed_conversions, 0), 0) AS ltv_to_cac,
    a.attributed_revenue,
    a.attributed_revenue_180d,
    a.attributed_gross_profit_180d
FROM mart_channel_attributed a
JOIN mart_channel_media m ON m.channel = a.channel;

-- Campaign-level view (rule-based models only) for drill-down dashboards
CREATE OR REPLACE TABLE mart_campaign_model_kpis AS
WITH media AS (
    SELECT campaign_id, SUM(spend) AS spend, SUM(impressions) AS impressions, SUM(clicks) AS clicks
    FROM ad_spend_daily GROUP BY 1
)
SELECT
    a.model,
    c.channel,
    c.campaign_id,
    c.campaign_name,
    c.objective,
    m.spend,
    m.impressions,
    m.clicks,
    SUM(a.credit)                                  AS attributed_conversions,
    SUM(a.revenue_credit)                          AS attributed_revenue,
    m.spend / NULLIF(SUM(a.credit), 0)             AS cac,
    SUM(a.revenue_credit) / NULLIF(m.spend, 0)     AS roas
FROM attribution_credits a
JOIN campaigns c ON c.campaign_id = a.campaign_id
JOIN media m     ON m.campaign_id = a.campaign_id
GROUP BY a.model, c.channel, c.campaign_id, c.campaign_name, c.objective, m.spend, m.impressions, m.clicks;

-- Weekly time series: spend vs. attributed outcomes (feeds response curves + Tableau trend views)
CREATE OR REPLACE TABLE mart_channel_weekly AS
WITH spend_w AS (
    SELECT DATE_TRUNC('week', CAST(s.date AS DATE)) AS week_start, c.channel,
           SUM(s.spend) AS spend, SUM(s.impressions) AS impressions, SUM(s.clicks) AS clicks
    FROM ad_spend_daily s JOIN campaigns c ON c.campaign_id = s.campaign_id
    GROUP BY 1, 2
),
conv_w AS (
    SELECT DATE_TRUNC('week', CAST(cv.conversion_ts AS DATE)) AS week_start, a.channel, a.model,
           SUM(a.credit) AS conversions, SUM(a.revenue_credit) AS revenue
    FROM attribution_credits a JOIN stg_conversions cv ON cv.conversion_id = a.conversion_id
    GROUP BY 1, 2, 3
)
SELECT
    s.week_start, s.channel, s.spend, s.impressions, s.clicks,
    SUM(CASE WHEN w.model = 'last_touch'     THEN w.conversions ELSE 0 END) AS conv_last_touch,
    SUM(CASE WHEN w.model = 'first_touch'    THEN w.conversions ELSE 0 END) AS conv_first_touch,
    SUM(CASE WHEN w.model = 'linear'         THEN w.conversions ELSE 0 END) AS conv_linear,
    SUM(CASE WHEN w.model = 'time_decay'     THEN w.conversions ELSE 0 END) AS conv_time_decay,
    SUM(CASE WHEN w.model = 'position_based' THEN w.conversions ELSE 0 END) AS conv_position_based,
    SUM(CASE WHEN w.model = 'linear'         THEN w.revenue     ELSE 0 END) AS revenue_linear
FROM spend_w s
LEFT JOIN conv_w w ON w.week_start = s.week_start AND w.channel = s.channel
GROUP BY s.week_start, s.channel, s.spend, s.impressions, s.clicks;
