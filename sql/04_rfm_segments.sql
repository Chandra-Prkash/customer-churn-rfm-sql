-- 04_rfm_segments.sql
-- RFM scoring as of a cutoff date (read from the one-row table `params`).
--   R = days since last order       (NTILE, 5 = most recent)
--   F = number of orders            (fixed bins, because most customers have
--                                    exactly 1 order and NTILE would split ties
--                                    at random)
--   M = total spend                 (NTILE, 5 = highest)

DROP TABLE IF EXISTS rfm;

CREATE TABLE rfm AS
WITH base AS (
    SELECT
        o.customer_id,
        CAST(julianday(p.cutoff_date) - julianday(MAX(o.order_date)) AS INTEGER) AS recency_days,
        COUNT(*)                     AS frequency,
        ROUND(SUM(o.amount), 2)      AS monetary
    FROM orders o
    CROSS JOIN params p
    WHERE o.order_date <= p.cutoff_date
    GROUP BY o.customer_id
),
scored AS (
    SELECT
        *,
        6 - NTILE(5) OVER (ORDER BY recency_days)   AS r_score,
        CASE
            WHEN frequency >= 8 THEN 5
            WHEN frequency >= 5 THEN 4
            WHEN frequency >= 3 THEN 3
            WHEN frequency  = 2 THEN 2
            ELSE 1
        END                                        AS f_score,
        NTILE(5) OVER (ORDER BY monetary)          AS m_score
    FROM base
)
SELECT
    *,
    r_score || f_score || m_score AS rfm_code,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
        WHEN r_score >= 4 AND f_score  = 2 THEN 'Potential loyalists'
        WHEN r_score <= 2 AND f_score >= 3 THEN 'At risk'
        WHEN r_score <= 2 AND f_score <= 2 AND m_score >= 4 THEN 'Hibernating high value'
        WHEN r_score <= 2 AND f_score <= 2 THEN 'Lost'
        ELSE 'Need attention'
    END AS segment
FROM scored;

-- Segment summary (returned to the caller)
SELECT
    segment,
    COUNT(*)                                       AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_customers,
    ROUND(AVG(recency_days), 0)                    AS avg_recency_days,
    ROUND(AVG(frequency), 2)                       AS avg_orders,
    ROUND(AVG(monetary), 2)                        AS avg_spend,
    ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1) AS pct_revenue
FROM rfm
GROUP BY segment
ORDER BY pct_revenue DESC;
