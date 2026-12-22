-- =====================================================================
-- 40_data_quality.sql  |  Data quality checks on raw + staging tables
-- One row per check: how many rows fail it. Severity:
--   error    the pipeline stops (results would be wrong)
--   warning  reported; expected in real data, handled downstream
-- Runs after 01_staging.sql and before attribution.
-- =====================================================================

CREATE OR REPLACE TABLE dq_results AS
-- ---------- uniqueness ----------
SELECT 'unique_conversion_id' AS check_name, 'conversions' AS table_name, 'error' AS severity,
       COUNT(*) - COUNT(DISTINCT conversion_id) AS failed_rows, COUNT(*) AS total_rows
FROM conversions
UNION ALL
SELECT 'unique_touch_id', 'touchpoints', 'error',
       COUNT(*) - COUNT(DISTINCT touch_id), COUNT(*)
FROM touchpoints
UNION ALL
SELECT 'unique_order_id', 'orders', 'error',
       COUNT(*) - COUNT(DISTINCT order_id), COUNT(*)
FROM orders
UNION ALL
SELECT 'unique_spend_campaign_date', 'ad_spend_daily', 'error',
       COUNT(*) - COUNT(DISTINCT campaign_id || '|' || CAST(date AS VARCHAR)), COUNT(*)
FROM ad_spend_daily
UNION ALL
SELECT 'one_new_customer_conversion_per_user', 'conversions', 'error',
       COUNT(*) - COUNT(DISTINCT user_id), COUNT(*)
FROM conversions WHERE is_new_customer
-- ---------- completeness ----------
UNION ALL
SELECT 'touchpoint_keys_not_null', 'touchpoints', 'error',
       SUM(CASE WHEN touch_id IS NULL OR user_id IS NULL OR campaign_id IS NULL OR touch_ts IS NULL THEN 1 ELSE 0 END),
       COUNT(*)
FROM touchpoints
UNION ALL
SELECT 'conversion_keys_not_null', 'conversions', 'error',
       SUM(CASE WHEN conversion_id IS NULL OR user_id IS NULL OR conversion_ts IS NULL THEN 1 ELSE 0 END),
       COUNT(*)
FROM conversions
UNION ALL
SELECT 'spend_days_complete', 'ad_spend_daily', 'warning',
       (SELECT COUNT(*) FROM campaigns) * (MAX(CAST(date AS DATE)) - MIN(CAST(date AS DATE)) + 1) - COUNT(*),
       COUNT(*)
FROM ad_spend_daily
-- ---------- validity ----------
UNION ALL
SELECT 'conversion_revenue_positive', 'conversions', 'error',
       SUM(CASE WHEN revenue IS NULL OR revenue <= 0 THEN 1 ELSE 0 END), COUNT(*)
FROM conversions
UNION ALL
SELECT 'spend_metrics_non_negative', 'ad_spend_daily', 'error',
       SUM(CASE WHEN spend < 0 OR impressions < 0 OR clicks < 0 THEN 1 ELSE 0 END), COUNT(*)
FROM ad_spend_daily
UNION ALL
SELECT 'clicks_not_above_impressions', 'ad_spend_daily', 'error',
       SUM(CASE WHEN clicks > impressions THEN 1 ELSE 0 END), COUNT(*)
FROM ad_spend_daily
UNION ALL
SELECT 'spend_with_zero_impressions', 'ad_spend_daily', 'warning',
       SUM(CASE WHEN spend > 0 AND impressions = 0 THEN 1 ELSE 0 END), COUNT(*)
FROM ad_spend_daily
UNION ALL
SELECT 'touch_type_valid', 'touchpoints', 'error',
       SUM(CASE WHEN touch_type NOT IN ('click', 'view') THEN 1 ELSE 0 END), COUNT(*)
FROM touchpoints
-- ---------- referential integrity ----------
UNION ALL
SELECT 'touchpoint_campaign_exists', 'touchpoints', 'error',
       SUM(CASE WHEN c.campaign_id IS NULL THEN 1 ELSE 0 END), COUNT(*)
FROM touchpoints t LEFT JOIN campaigns c ON c.campaign_id = t.campaign_id
UNION ALL
SELECT 'spend_campaign_exists', 'ad_spend_daily', 'error',
       SUM(CASE WHEN c.campaign_id IS NULL THEN 1 ELSE 0 END), COUNT(*)
FROM ad_spend_daily s LEFT JOIN campaigns c ON c.campaign_id = s.campaign_id
UNION ALL
SELECT 'conversion_user_exists', 'conversions', 'warning',
       SUM(CASE WHEN u.user_id IS NULL THEN 1 ELSE 0 END), COUNT(*)
FROM conversions cv LEFT JOIN users u ON u.user_id = cv.user_id
-- ---------- business logic ----------
UNION ALL
SELECT 'attribution_paths_precede_conversion', 'int_conversion_paths', 'error',
       SUM(CASE WHEN touch_ts >= conversion_ts OR days_before_conversion > 30 THEN 1 ELSE 0 END), COUNT(*)
FROM int_conversion_paths
UNION ALL
SELECT 'touches_after_conversion', 'touchpoints', 'warning',   -- excluded from attribution by design
       SUM(CASE WHEN tp.touch_ts > cv.conversion_ts THEN 1 ELSE 0 END), COUNT(*)
FROM stg_touchpoints tp JOIN stg_conversions cv ON cv.user_id = tp.user_id
UNION ALL
SELECT 'orders_not_before_first_purchase', 'orders', 'error',
       SUM(CASE WHEN CAST(o.order_ts AS TIMESTAMP) < cv.conversion_ts THEN 1 ELSE 0 END), COUNT(*)
FROM orders o JOIN stg_conversions cv ON cv.user_id = o.user_id
-- ---------- experiment integrity ----------
UNION ALL
SELECT 'lift_user_in_one_arm', 'lift_study_users', 'error',
       COUNT(*) - COUNT(DISTINCT study_id || '|' || user_id), COUNT(*)
FROM lift_study_users
UNION ALL
SELECT 'lift_arm_valid', 'lift_study_users', 'error',
       SUM(CASE WHEN arm NOT IN ('test', 'control') THEN 1 ELSE 0 END), COUNT(*)
FROM lift_study_users
UNION ALL
SELECT 'geo_in_one_group', 'geo_experiment_daily', 'error',
       COUNT(*), (SELECT COUNT(DISTINCT experiment_id || '|' || CAST(geo_id AS VARCHAR)) FROM geo_experiment_daily)
FROM (SELECT experiment_id, geo_id FROM geo_experiment_daily
      GROUP BY 1, 2 HAVING COUNT(DISTINCT "GROUP") > 1) x
UNION ALL
SELECT 'holdout_geos_dark_in_test', 'geo_experiment_daily', 'error',
       SUM(CASE WHEN "GROUP" = 'holdout' AND period = 'test' AND channel_spend > 0 THEN 1 ELSE 0 END), COUNT(*)
FROM geo_experiment_daily
UNION ALL
SELECT 'geo_experiments_disjoint', 'geo_experiment_daily', 'error',
       COUNT(*), (SELECT COUNT(DISTINCT geo_id) FROM geo_experiment_daily)
FROM (SELECT geo_id FROM geo_experiment_daily GROUP BY 1 HAVING COUNT(DISTINCT experiment_id) > 1) y;
