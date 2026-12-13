-- 01_clean_orders.sql
-- Turn raw transaction lines into one row per customer order.
-- The raw file has several lines for the same customer on the same day,
-- so a "order" here = all lines for one customer on one calendar day.

DROP TABLE IF EXISTS orders;

CREATE TABLE orders AS
SELECT
    customer_id,
    order_date,                                  -- 'YYYY-MM-DD'
    SUM(n_items)                AS n_items,
    ROUND(SUM(amount), 2)       AS amount
FROM raw_transactions
WHERE amount > 0                                 -- drop zero-value lines
GROUP BY customer_id, order_date;

CREATE INDEX idx_orders_customer ON orders (customer_id, order_date);

-- Quick data-quality view: what did the cleaning remove?
DROP VIEW IF EXISTS v_data_quality;
CREATE VIEW v_data_quality AS
SELECT 'raw lines'            AS metric, COUNT(*) AS value FROM raw_transactions
UNION ALL
SELECT 'zero-amount lines',  COUNT(*) FROM raw_transactions WHERE amount <= 0
UNION ALL
SELECT 'orders (cleaned)',   COUNT(*) FROM orders
UNION ALL
SELECT 'customers',          COUNT(DISTINCT customer_id) FROM orders;
