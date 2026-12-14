-- =====================================================================
-- 01_staging.sql  |  Clean, typed staging layer + conversion paths
-- Dialect: Snowflake-compatible ANSI SQL (also runs on DuckDB for local dev)
-- =====================================================================

CREATE OR REPLACE TABLE stg_touchpoints AS
SELECT
    t.touch_id,
    t.user_id,
    t.campaign_id,
    c.channel,
    c.campaign_name,
    c.objective,
    CAST(t.touch_ts AS TIMESTAMP) AS touch_ts,
    t.touch_type
FROM touchpoints t
JOIN campaigns c ON c.campaign_id = t.campaign_id;

CREATE OR REPLACE TABLE stg_conversions AS
SELECT
    conversion_id,
    user_id,
    CAST(conversion_ts AS TIMESTAMP) AS conversion_ts,
    CAST(revenue AS DOUBLE)          AS revenue
FROM conversions
WHERE is_new_customer;

-- 180-day customer value per acquired customer (first order + repeats), gross-margin adjusted
CREATE OR REPLACE TABLE stg_customer_value AS
SELECT
    c.conversion_id,
    c.user_id,
    COUNT(o.order_id)                       AS orders_180d,
    SUM(o.revenue)                          AS revenue_180d,
    SUM(o.revenue) * 0.55                   AS gross_profit_180d
FROM stg_conversions c
JOIN orders o
  ON o.user_id = c.user_id
 AND CAST(o.order_ts AS TIMESTAMP) >= c.conversion_ts
 AND CAST(o.order_ts AS TIMESTAMP) <  c.conversion_ts + INTERVAL '180 days'
GROUP BY 1, 2;

-- Every touch that precedes a conversion within the 30-day lookback window.
-- This is the single input for all rule-based attribution models.
CREATE OR REPLACE TABLE int_conversion_paths AS
SELECT
    cv.conversion_id,
    cv.user_id,
    cv.conversion_ts,
    cv.revenue,
    tp.touch_id,
    tp.campaign_id,
    tp.channel,
    tp.touch_type,
    tp.touch_ts,
    DATEDIFF('second', tp.touch_ts, cv.conversion_ts) / 86400.0                       AS days_before_conversion,
    ROW_NUMBER() OVER (PARTITION BY cv.conversion_id ORDER BY tp.touch_ts, tp.touch_id)      AS touch_seq,
    ROW_NUMBER() OVER (PARTITION BY cv.conversion_id ORDER BY tp.touch_ts DESC, tp.touch_id DESC) AS touch_seq_desc,
    COUNT(*)     OVER (PARTITION BY cv.conversion_id)                                  AS path_length
FROM stg_conversions cv
JOIN stg_touchpoints tp
  ON tp.user_id  = cv.user_id
 AND tp.touch_ts <  cv.conversion_ts
 AND tp.touch_ts >= cv.conversion_ts - INTERVAL '30 days';

-- Channel-level journeys for ALL touched users (converters and non-converters),
-- consumed by the data-driven Markov-chain model in Python.
CREATE OR REPLACE TABLE int_user_journeys AS
WITH ordered AS (
    SELECT
        tp.user_id,
        tp.channel,
        tp.touch_ts,
        LAG(tp.channel) OVER (PARTITION BY tp.user_id ORDER BY tp.touch_ts, tp.touch_id) AS prev_channel
    FROM stg_touchpoints tp
    LEFT JOIN stg_conversions cv ON cv.user_id = tp.user_id
    WHERE cv.conversion_ts IS NULL OR tp.touch_ts < cv.conversion_ts
)
SELECT
    o.user_id,
    LISTAGG(o.channel, ' > ') WITHIN GROUP (ORDER BY o.touch_ts) AS path,
    MAX(CASE WHEN cv.conversion_id IS NOT NULL THEN 1 ELSE 0 END) AS converted
FROM ordered o
LEFT JOIN stg_conversions cv ON cv.user_id = o.user_id
WHERE o.prev_channel IS NULL OR o.prev_channel <> o.channel   -- collapse consecutive repeats
GROUP BY o.user_id;
