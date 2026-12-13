-- 05_churn_features.sql
-- One row per customer: behaviour features known at `cutoff_date`
-- and the label = did the customer buy again in (cutoff_date, horizon_end]?
-- Nothing after the cutoff is used for features (no leakage).

WITH hist AS (
    SELECT o.*
    FROM orders o CROSS JOIN params p
    WHERE o.order_date <= p.cutoff_date
),
ordered AS (
    SELECT
        customer_id, order_date, amount, n_items,
        julianday(order_date)
          - julianday(LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date))
              AS gap_days,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date) AS order_no
    FROM hist
),
feat AS (
    SELECT
        customer_id,
        CAST(julianday((SELECT cutoff_date FROM params)) - julianday(MAX(order_date)) AS INTEGER) AS recency_days,
        CAST(julianday((SELECT cutoff_date FROM params)) - julianday(MIN(order_date)) AS INTEGER) AS tenure_days,
        COUNT(*)                                            AS frequency,
        ROUND(SUM(amount), 2)                               AS monetary,
        ROUND(AVG(amount), 2)                               AS avg_order_value,
        ROUND(MAX(amount), 2)                               AS max_order_value,
        SUM(n_items)                                        AS total_items,
        ROUND(AVG(gap_days), 1)                             AS avg_gap_days,       -- NULL for 1-order customers
        MAX(CASE WHEN order_no = 1 THEN amount END)         AS first_order_value,
        SUM(CASE WHEN julianday((SELECT cutoff_date FROM params)) - julianday(order_date) < 90
                 THEN 1 ELSE 0 END)                         AS orders_last_90d,
        ROUND(SUM(CASE WHEN julianday((SELECT cutoff_date FROM params)) - julianday(order_date) < 90
                 THEN amount ELSE 0 END), 2)                AS spend_last_90d
    FROM ordered
    GROUP BY customer_id
),
future AS (
    SELECT DISTINCT o.customer_id
    FROM orders o CROSS JOIN params p
    WHERE o.order_date >  p.cutoff_date
      AND o.order_date <= p.horizon_end
)
SELECT
    f.*,
    CASE WHEN fu.customer_id IS NULL THEN 1 ELSE 0 END AS churned
FROM feat f
LEFT JOIN future fu USING (customer_id)
ORDER BY f.customer_id;
