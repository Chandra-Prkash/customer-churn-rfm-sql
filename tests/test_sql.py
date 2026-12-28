"""Sanity checks on the SQL layer. Run: pytest -q"""
import pandas as pd
import pytest

from src.db import build_database, run_sql_file, set_params


@pytest.fixture(scope="module")
def con():
    c = build_database()
    yield c
    c.close()


def test_orders_are_unique_per_customer_day(con):
    dupes = pd.read_sql_query(
        "SELECT customer_id, order_date, COUNT(*) n FROM orders GROUP BY 1, 2 HAVING n > 1", con)
    assert dupes.empty


def test_revenue_is_preserved_by_cleaning(con):
    raw = pd.read_sql_query("SELECT SUM(amount) s FROM raw_transactions WHERE amount > 0", con).s[0]
    clean = pd.read_sql_query("SELECT SUM(amount) s FROM orders", con).s[0]
    assert abs(raw - clean) < 1


def test_rfm_covers_every_customer_once(con):
    set_params(con, "1997-12-31")
    summary = run_sql_file(con, "04_rfm_segments.sql")
    n = pd.read_sql_query("SELECT COUNT(DISTINCT customer_id) n FROM orders WHERE order_date <= '1997-12-31'", con).n[0]
    assert summary.customers.sum() == n
    assert abs(summary.pct_revenue.sum() - 100) < 0.5


def test_training_outcome_ends_before_the_test_outcome_starts():
    from src.pipeline import TEST_CUTOFF, TRAIN_CUTOFF, TRAIN_HORIZON
    assert TRAIN_CUTOFF < TRAIN_HORIZON <= TEST_CUTOFF


def test_churn_features_have_no_future_leakage(con):
    set_params(con, "1997-09-30", "1998-03-31")
    f = run_sql_file(con, "05_churn_features.sql")
    assert (f.recency_days >= 0).all()
    assert f.customer_id.is_unique
    assert set(f.churned.unique()) <= {0, 1}
    # a customer who ordered after the cutoff must not have recency < 0 or be counted in frequency
    last = pd.read_sql_query(
        "SELECT customer_id, COUNT(*) n FROM orders WHERE order_date <= '1997-09-30' GROUP BY 1", con)
    merged = f.merge(last, on="customer_id")
    assert (merged.frequency == merged.n).all()
