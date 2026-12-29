-- Phase 1: Raw schema ingestion into DuckDB
-- NOTE: All data loaded here is SYNTHETIC for portfolio demonstration.

CREATE OR REPLACE TABLE raw_events AS
SELECT
    event_id,
    user_id,
    CAST(timestamp AS TIMESTAMP) AS timestamp,
    CAST(experiment_day AS INTEGER) AS experiment_day,
    variant,
    user_type,
    device,
    country,
    channel,
    CAST(page_load_ms AS DOUBLE) AS page_load_ms,
    CAST(payment_error AS INTEGER) AS payment_error,
    CAST(converted AS INTEGER) AS converted,
    CAST(order_value_usd AS DOUBLE) AS order_value_usd,
    CAST(refunded AS INTEGER) AS refunded,
    CAST(support_ticket AS INTEGER) AS support_ticket,
    CAST(is_internal AS INTEGER) AS is_internal,
    CAST(is_bot AS INTEGER) AS is_bot
FROM read_parquet('{{PRIMARY_PARQUET}}');

CREATE OR REPLACE TABLE srm_case_study_raw AS
SELECT
    event_id,
    user_id,
    CAST(experiment_day AS INTEGER) AS experiment_day,
    variant,
    device,
    country,
    CAST(converted AS INTEGER) AS converted
FROM read_parquet('{{SRM_PARQUET}}');

CREATE OR REPLACE TABLE experiment_metadata AS
SELECT
    'exp_checkout_express_v1' AS experiment_id,
    '1-Page Express Checkout vs. 3-Step Legacy Checkout' AS experiment_name,
    TRUE AS is_synthetic,
    'MIT' AS license,
    42 AS generation_seed,
    DATE '2026-10-01' AS start_date,
    DATE '2026-10-21' AS end_date;
