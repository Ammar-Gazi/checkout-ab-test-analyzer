-- Phase 4: SQL-based Data Quality Audit on raw_events
-- Returns one row per quality check with affected record/user counts.

WITH duplicate_check AS (
    SELECT COUNT(*) - COUNT(DISTINCT event_id) AS affected_count
    FROM raw_events
),
flicker_users AS (
    SELECT user_id
    FROM raw_events
    GROUP BY user_id
    HAVING COUNT(DISTINCT variant) > 1
),
internal_users AS (
    SELECT COUNT(DISTINCT user_id) AS affected_count
    FROM raw_events
    WHERE is_internal = 1
),
bot_users AS (
    SELECT COUNT(DISTINCT user_id) AS affected_count
    FROM raw_events
    WHERE is_bot = 1
),
null_latency AS (
    SELECT COUNT(*) AS affected_count
    FROM raw_events
    WHERE page_load_ms IS NULL
),
null_country AS (
    SELECT COUNT(*) AS affected_count
    FROM raw_events
    WHERE country IS NULL
),
negative_latency AS (
    SELECT COUNT(*) AS affected_count
    FROM raw_events
    WHERE page_load_ms < 0
),
negative_order_value AS (
    SELECT COUNT(*) AS affected_count
    FROM raw_events
    WHERE order_value_usd < 0
)
SELECT 'exact_duplicate_event_rows' AS check_name, 'row' AS granularity, affected_count, 'Deduplicate by event_id (keep earliest timestamp)' AS remediation FROM duplicate_check
UNION ALL
SELECT 'cross_variant_flicker_users', 'user', COUNT(*), 'Exclude users exposed to both variants' FROM flicker_users
UNION ALL
SELECT 'internal_qa_users', 'user', affected_count, 'Exclude internal/QA employee accounts' FROM internal_users
UNION ALL
SELECT 'bot_traffic_users', 'user', affected_count, 'Exclude flagged automated bot traffic' FROM bot_users
UNION ALL
SELECT 'null_page_load_ms_rows', 'row', affected_count, 'Keep user for conversion; exclude NULL from latency mean' FROM null_latency
UNION ALL
SELECT 'null_country_rows', 'row', affected_count, 'Impute as UNKNOWN for segment reporting' FROM null_country
UNION ALL
SELECT 'negative_page_load_ms_rows', 'row', affected_count, 'Set corrupted negative latency to NULL (keep user for conversion)' FROM negative_latency
UNION ALL
SELECT 'negative_order_value_rows', 'row', affected_count, 'Set corrupted negative order value to NULL (exclude from AOV/RPU)' FROM negative_order_value;
