-- 03_cohort_retention.sql
-- Monthly cohort retention: of the customers who first bought in month X,
-- what share bought again N months later?

WITH first_order AS (
    SELECT customer_id,
           strftime('%Y-%m', MIN(order_date)) AS cohort_month,
           MIN(order_date)                    AS first_date
    FROM orders
    GROUP BY customer_id
),
activity AS (
    SELECT DISTINCT
        o.customer_id,
        f.cohort_month,
        -- whole months between the first order month and this order month
        (CAST(strftime('%Y', o.order_date) AS INTEGER) * 12 + CAST(strftime('%m', o.order_date) AS INTEGER))
      - (CAST(strftime('%Y', f.first_date) AS INTEGER) * 12 + CAST(strftime('%m', f.first_date) AS INTEGER))
            AS month_number
    FROM orders o
    JOIN first_order f USING (customer_id)
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS customers
    FROM first_order
    GROUP BY cohort_month
)
SELECT
    a.cohort_month,
    a.month_number,
    c.customers                                         AS cohort_customers,
    COUNT(DISTINCT a.customer_id)                       AS active_customers,
    ROUND(100.0 * COUNT(DISTINCT a.customer_id) / c.customers, 1) AS retention_pct
FROM activity a
JOIN cohort_size c USING (cohort_month)
GROUP BY a.cohort_month, a.month_number
ORDER BY a.cohort_month, a.month_number;
