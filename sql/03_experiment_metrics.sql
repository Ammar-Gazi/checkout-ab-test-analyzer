-- Phase 4 & 5: Cleaned user-level experimentation mart in DuckDB
-- Demonstrates CTEs, deduplication, cross-variant exclusion, data cleaning,
-- and user-level aggregation to prevent pseudoreplication.

CREATE OR REPLACE TABLE clean_users AS
WITH deduped AS (
    SELECT * EXCLUDE (rn)
    FROM (
        SELECT
            *,
            ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY timestamp ASC) AS rn
        FROM raw_events
    )
    WHERE rn = 1
),
flicker_users AS (
    SELECT user_id
    FROM deduped
    GROUP BY user_id
    HAVING COUNT(DISTINCT variant) > 1
),
filtered AS (
    SELECT
        d.event_id,
        d.user_id,
        d.timestamp,
        d.experiment_day,
        CAST(d.timestamp AS DATE) AS event_date,
        d.variant,
        d.user_type,
        d.device,
        COALESCE(d.country, 'UNKNOWN') AS country,
        d.channel,
        CASE WHEN d.page_load_ms >= 0 THEN d.page_load_ms ELSE NULL END AS page_load_ms,
        d.payment_error,
        d.converted,
        CASE
            WHEN d.converted = 0 THEN 0.0
            WHEN d.order_value_usd >= 0 THEN d.order_value_usd
            ELSE NULL
        END AS order_value_usd,
        d.refunded,
        d.support_ticket
    FROM deduped d
    LEFT JOIN flicker_users f ON d.user_id = f.user_id
    WHERE f.user_id IS NULL
      AND d.is_internal = 0
      AND d.is_bot = 0
)
SELECT
    user_id,
    MIN(timestamp) AS first_exposure_ts,
    MIN(event_date) AS event_date,
    MIN(experiment_day) AS experiment_day,
    ANY_VALUE(variant) AS variant,
    ANY_VALUE(user_type) AS user_type,
    ANY_VALUE(device) AS device,
    ANY_VALUE(country) AS country,
    ANY_VALUE(channel) AS channel,
    AVG(page_load_ms) AS page_load_ms,
    MAX(payment_error) AS payment_error,
    MAX(converted) AS converted,
    CASE
        WHEN MAX(converted) = 0 THEN 0.0
        ELSE MAX(order_value_usd)
    END AS revenue_per_user,
    MAX(refunded) AS refunded,
    MAX(support_ticket) AS support_ticket
FROM filtered
GROUP BY user_id;

CREATE OR REPLACE VIEW daily_variant_summary AS
SELECT
    experiment_day,
    event_date,
    variant,
    COUNT(*) AS users,
    SUM(converted) AS conversions,
    AVG(converted) AS conversion_rate,
    AVG(revenue_per_user) AS rpu,
    AVG(page_load_ms) AS avg_page_load_ms,
    AVG(payment_error) AS payment_error_rate,
    SUM(refunded) AS refunds,
    AVG(support_ticket) AS support_ticket_rate
FROM clean_users
GROUP BY experiment_day, event_date, variant
ORDER BY experiment_day, variant;

CREATE OR REPLACE VIEW cohort_daily_summary AS
SELECT
    experiment_day,
    event_date,
    user_type,
    variant,
    COUNT(*) AS users,
    SUM(converted) AS conversions,
    AVG(converted) AS conversion_rate
FROM clean_users
GROUP BY experiment_day, event_date, user_type, variant
ORDER BY experiment_day, user_type, variant;
