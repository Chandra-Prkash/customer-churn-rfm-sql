-- 02_monthly_kpis.sql
-- Business health by month: revenue, orders, active customers, AOV,
-- and how much revenue came from repeat (not first) orders.

WITH first_order AS (
    SELECT customer_id, MIN(order_date) AS first_date
    FROM orders
    GROUP BY customer_id
),
tagged AS (
    SELECT
        o.*,
        strftime('%Y-%m', o.order_date) AS month,
        CASE WHEN o.order_date = f.first_date THEN 1 ELSE 0 END AS is_first_order
    FROM orders o
    JOIN first_order f USING (customer_id)
)
SELECT
    month,
    COUNT(*)                                              AS orders,
    COUNT(DISTINCT customer_id)                           AS active_customers,
    ROUND(SUM(amount), 0)                                 AS revenue,
    ROUND(AVG(amount), 2)                                 AS avg_order_value,
    SUM(is_first_order)                                   AS new_customers,
    ROUND(100.0 * SUM(CASE WHEN is_first_order = 0 THEN amount END)
          / SUM(amount), 1)                               AS repeat_revenue_pct
FROM tagged
GROUP BY month
ORDER BY month;
