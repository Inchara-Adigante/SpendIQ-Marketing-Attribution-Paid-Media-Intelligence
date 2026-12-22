-- =====================================================================
-- 00_setup.sql  |  One-time Snowflake setup for SpendIQ
-- Run as a role allowed to create warehouses/databases (e.g. SYSADMIN).
-- Raw tables are then loaded by `SPENDIQ_BACKEND=snowflake python -m spendiq.pipeline`
-- (write_pandas), or manually with the stage + COPY INTO pattern at the bottom.
-- =====================================================================

CREATE WAREHOUSE IF NOT EXISTS SPENDIQ_WH
    WAREHOUSE_SIZE = 'XSMALL'
    AUTO_SUSPEND = 60
    AUTO_RESUME = TRUE
    INITIALLY_SUSPENDED = TRUE;

CREATE DATABASE IF NOT EXISTS SPENDIQ;
CREATE SCHEMA IF NOT EXISTS SPENDIQ.ANALYTICS;
USE SCHEMA SPENDIQ.ANALYTICS;

-- ---------------------------------------------------------------------
-- Raw table DDL (mirrors data/raw/*.csv)
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE campaigns (
    campaign_id VARCHAR, channel VARCHAR, campaign_name VARCHAR, objective VARCHAR, platform_cpm_target FLOAT
);
CREATE OR REPLACE TABLE ad_spend_daily (
    date DATE, campaign_id VARCHAR, spend FLOAT, impressions NUMBER, clicks NUMBER
);
CREATE OR REPLACE TABLE users (
    user_id VARCHAR, geo_id NUMBER, first_seen_date DATE
);
CREATE OR REPLACE TABLE touchpoints (
    touch_id NUMBER, user_id VARCHAR, campaign_id VARCHAR, touch_ts TIMESTAMP_NTZ, touch_type VARCHAR
);
CREATE OR REPLACE TABLE conversions (
    conversion_id VARCHAR, user_id VARCHAR, conversion_ts TIMESTAMP_NTZ, revenue FLOAT, is_new_customer BOOLEAN
);
CREATE OR REPLACE TABLE orders (
    order_id VARCHAR, user_id VARCHAR, order_ts TIMESTAMP_NTZ, revenue FLOAT, order_number NUMBER
);
CREATE OR REPLACE TABLE lift_study_users (
    study_id VARCHAR, channel VARCHAR, user_id VARCHAR, arm VARCHAR, converted NUMBER, revenue FLOAT,
    pre_period_sessions NUMBER   -- CUPED covariate (sessions in the 90 days before the study)
);
CREATE OR REPLACE TABLE geo_experiment_daily (
    experiment_id VARCHAR, channel VARCHAR, geo_id NUMBER, date DATE, "GROUP" VARCHAR, period VARCHAR,
    conversions NUMBER, revenue FLOAT, channel_spend FLOAT
);
CREATE OR REPLACE TABLE ground_truth_incrementality (
    channel VARCHAR, true_incremental_conversions FLOAT, true_incremental_revenue FLOAT
);

-- ---------------------------------------------------------------------
-- Optional manual load: PUT the CSVs to an internal stage, then COPY INTO
--   snowsql -q "PUT file://data/raw/*.csv @spendiq_raw AUTO_COMPRESS=TRUE"
-- ---------------------------------------------------------------------
CREATE OR REPLACE FILE FORMAT spendiq_csv
    TYPE = CSV SKIP_HEADER = 1 FIELD_OPTIONALLY_ENCLOSED_BY = '"' NULL_IF = ('');
CREATE OR REPLACE STAGE spendiq_raw FILE_FORMAT = spendiq_csv;

-- Example (repeat per table):
-- COPY INTO touchpoints FROM @spendiq_raw/touchpoints.csv.gz;
