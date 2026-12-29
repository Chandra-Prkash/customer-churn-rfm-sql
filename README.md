# Customer Churn Prediction & RFM Segmentation (SQL + Python)

[![CI](https://github.com/Chandra-Prkash/customer-churn-rfm-sql/actions/workflows/ci.yml/badge.svg)](https://github.com/Chandra-Prkash/customer-churn-rfm-sql/actions/workflows/ci.yml)

**[▶ Try the live app](https://chandra-prkash-customer-churn-rfm-sql-app-d7p56c.streamlit.app/)**

**Which customers of an online retailer will stop buying in the next 6 months, and who should a retention team contact first?**

This project takes 69,659 raw transactions from **CDNOW**, an online music retailer, and answers that question end to end:
SQL for data cleaning, KPIs, cohort retention, RFM segmentation and feature engineering; Python (scikit-learn) for an out-of-time churn model; and a Streamlit app that turns the scores into a ranked call list.

![RFM segments](reports/figures/03_rfm_segments.png)

## Key results

| | |
|---|---|
| Customers / orders | 23,502 customers, 67,511 cleaned orders (Jan 1997 to Jun 1998) |
| 6-month churn rate | 77% of customers made no purchase in Jan to Jun 1998 |
| Best model | Logistic regression, **ROC-AUC 0.805** on a later period the model never saw |
| Simple baseline | "Days since last order" alone: ROC-AUC 0.795 |
| Risk spread | Riskiest 10% of customers: **93% churned**. Safest 10%: only 26% churned (74% bought again) |
| Revenue concentration | "Champions" are 11% of customers but **44% of revenue** |

### What the analysis shows

1. **Revenue is a one-time spike followed by a long tail.** All customers in this dataset joined in Q1 1997. After March, monthly revenue fell by about two-thirds and every later order came from repeat buyers.
2. **Retention drops fast and then levels off.** Only about 15% of each sign-up cohort bought again in the next month, and about 6 to 8% were still buying each month a year later. The three monthly cohorts behave almost the same.
3. **Recency is the main signal.** A rule based only on "days since last order" gets most of the predictive power (AUC 0.795). Logistic regression with order gaps, frequency and spend reaches 0.805, a small gain. Gradient boosting scores 0.794, no better than the rule. In practice, a recency rule is a strong, cheap first version.
4. **Who to call first:** the app ranks customers by *value at risk* = churn probability × spend to date. "Champions" and "Loyal" customers with a high churn score are the first people to contact. "Lost" one-time buyers (33% of customers, 9% of revenue) are not worth an expensive contact.

## Approach

```
raw transactions (txt)
   └─ pandas → SQLite: raw_transactions
        ├─ 01_clean_orders.sql       one row per customer per day, drop zero-value lines, data-quality view
        ├─ 02_monthly_kpis.sql       revenue, orders, active customers, AOV, repeat-revenue %
        ├─ 03_cohort_retention.sql   first-purchase cohorts × months since first order
        ├─ 04_rfm_segments.sql       NTILE scores for R and M, fixed bins for F, named segments
        └─ 05_churn_features.sql     11 behaviour features at a cutoff date + 6-month churn label
                └─ src/pipeline.py   models, evaluation, figures, scored customer list
                        └─ app.py    Streamlit dashboard and call list
```

**How churn is defined.** A customer has churned if they make *no purchase in the 6 months after a cutoff date*. Features use only orders on or before the cutoff, and a unit test checks this.

**Out-of-time validation.** The model is trained on customers as of **30 Jun 1997** (label: Jul to Dec 1997) and tested on the same customers as of **31 Dec 1997** (label: Jan to Jun 1998). This tests whether a model built on the past still works on a later period, which a random train/test split would not show.

**A mistake I fixed.** My first version trained on the label period Oct 1997 to Mar 1998, which overlaps the test period by three months for the same customers. The model had already seen part of the answer. With the overlap, gradient boosting looked best (0.807). Without it, gradient boosting falls to 0.794, just below the recency rule, and logistic regression barely moves (0.806 to 0.805). A test now fails if the two periods overlap.

**Why fixed bins for Frequency in RFM?** About 50% of customers have exactly one order. `NTILE(5)` would split those identical customers into different scores at random, so F uses business-readable bins (1, 2, 3–4, 5–7, 8+) instead.

### Example SQL: churn features with window functions

```sql
WITH hist AS (
    SELECT o.* FROM orders o CROSS JOIN params p
    WHERE o.order_date <= p.cutoff_date                  -- only the past
),
ordered AS (
    SELECT customer_id, order_date, amount,
           julianday(order_date)
             - julianday(LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date)) AS gap_days,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date)                    AS order_no
    FROM hist
)
SELECT customer_id,
       COUNT(*)                                     AS frequency,
       ROUND(AVG(gap_days), 1)                      AS avg_gap_days,
       MAX(CASE WHEN order_no = 1 THEN amount END)  AS first_order_value
       -- ... recency, tenure, spend, last-90-day activity (see sql/05_churn_features.sql)
FROM ordered
GROUP BY customer_id;
```

## Model results (test set, cutoff 31 Dec 1997)

| Model | ROC-AUC | PR-AUC | Brier score |
|---|---|---|---|
| Baseline: recency only | 0.795 | 0.909 | – |
| **Logistic regression** (log + scaled features) | **0.805** | **0.911** | 0.129 |
| Gradient boosting (HistGradientBoosting) | 0.794 | 0.905 | 0.134 |

<p float="left">
  <img src="reports/figures/04_roc_curves.png" width="40%" />
  <img src="reports/figures/05_lift_by_decile.png" width="55%" />
</p>

More charts: [monthly revenue](reports/figures/01_monthly_revenue.png) · [cohort retention](reports/figures/02_cohort_retention.png) · [feature importance](reports/figures/06_feature_importance.png). All numbers are in [`reports/metrics.json`](reports/metrics.json) and [`data/processed/`](data/processed/).

## Run it yourself

```bash
git clone https://github.com/Chandra-Prkash/customer-churn-rfm-sql.git
cd customer-churn-rfm-sql
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline      # builds data/cdnow.db, runs all SQL, trains models, writes outputs (~30 s)
pytest -q                   # 5 data and leakage checks
streamlit run app.py        # dashboard + churn call list
```

The app reads only the files in `data/processed/` and `reports/`, so it runs without retraining. You can also open `data/cdnow.db` in any SQLite tool (DB Browser for SQLite, DBeaver) and run the `.sql` files directly.

## Project structure

```
├── app.py                     Streamlit dashboard
├── data/
│   ├── raw/CDNOW_master.txt   original transactions (customer, date, items, amount)
│   └── processed/             KPI, cohort, RFM and churn-score tables (CSV)
├── reports/
│   ├── figures/               charts used in this README
│   └── metrics.json           model metrics
├── sql/                       all SQL logic, numbered in run order
├── src/
│   ├── db.py                  load raw data, run .sql files
│   └── pipeline.py            modelling, evaluation, figures
└── tests/test_sql.py          data quality and leakage tests
```

## Limitations and next steps

- The best model was chosen by its score on the test set, so 0.805 is slightly optimistic.
- In the feature importance chart, spend, frequency and average order value are strongly correlated, so their individual bars are not reliable.
- All customers joined in the same quarter, so there are no new customers after March 1997. A live business would need the model retrained as new cohorts arrive.
- Prices are from the 1990s and there are no product, channel or marketing data. Adding those would let the model explain *why* customers leave, not only *who*.
- Next steps: probability calibration, a BG/NBD or survival model for customer lifetime value, and an A/B test design to measure whether contacting high-risk customers actually changes their behaviour.

## Data

CDNOW transaction log (Fader & Hardie), a standard public dataset for customer-base analysis: the full set of purchases from the 23,570 customers who first bought at CDNOW in Q1 1997, through June 1998. Original source: [brucehardie.com/datasets](https://www.brucehardie.com/datasets/). The copy used here comes from the open-source [`lifetimes`](https://github.com/CamDavidsonPilon/lifetimes) Python package.

## Tools

SQL (SQLite: CTEs, window functions `LAG`, `ROW_NUMBER`, `NTILE`, `SUM() OVER`), Python, pandas, scikit-learn, matplotlib, Plotly, Streamlit, pytest.

---
Author: **Chandra Prakash** · [GitHub](https://github.com/Chandra-Prkash)
