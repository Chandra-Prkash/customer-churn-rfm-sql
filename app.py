"""Streamlit demo: explore RFM segments and the churn-risk call list.

Run:  streamlit run app.py
Reads only the CSV/JSON files produced by `python -m src.pipeline`,
so the app itself needs no scikit-learn.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"

st.set_page_config(page_title="Customer churn & RFM", layout="wide")


@st.cache_data
def load():
    return (
        pd.read_csv(DATA / "monthly_kpis.csv"),
        pd.read_csv(DATA / "cohort_retention.csv"),
        pd.read_csv(DATA / "rfm_segment_summary.csv"),
        pd.read_csv(DATA / "customer_churn_scores.csv"),
        pd.read_csv(DATA / "churn_lift_by_decile.csv"),
        json.loads((ROOT / "reports" / "metrics.json").read_text()),
    )


kpis, cohorts, seg, scores, deciles, metrics = load()

st.title("Customer churn prediction & RFM segmentation")
st.caption("CDNOW online retailer · 23.5K customers · 67.5K orders · Jan 1997 to Jun 1998 · SQL (SQLite) + scikit-learn")

c1, c2, c3, c4 = st.columns(4)
best = metrics["best_model"]
c1.metric("Customers", f"{metrics['test_customers']:,}")
c2.metric("6-month churn rate", f"{metrics['test_churn_rate']:.0%}")
c3.metric(f"ROC-AUC ({best})", f"{metrics['models'][best]['roc_auc']:.3f}")
c4.metric("Recency-only baseline AUC", f"{metrics['models']['Baseline: recency only']['roc_auc']:.3f}")

tab1, tab2, tab3 = st.tabs(["Business overview", "RFM segments", "Churn call list"])

with tab1:
    st.plotly_chart(px.line(kpis, x="month", y="revenue", markers=True, title="Monthly revenue ($)"),
                    width="stretch")
    ret = cohorts[cohorts.month_number > 0]
    st.plotly_chart(px.line(ret, x="month_number", y="retention_pct", color="cohort_month",
                            title="Cohort retention (% of cohort buying in month N)",
                            labels={"month_number": "Months since first order", "retention_pct": "Active %"}),
                    width="stretch")

with tab2:
    long = seg.melt(id_vars="segment", value_vars=["pct_customers", "pct_revenue"],
                    var_name="measure", value_name="percent")
    st.plotly_chart(px.bar(long, x="percent", y="segment", color="measure", barmode="group",
                           orientation="h", title="Share of customers vs share of revenue (as of 31 Dec 1997)"),
                    width="stretch")
    st.dataframe(seg, width="stretch", hide_index=True)

with tab3:
    st.write("Customers ranked by **value at risk** = churn probability × spend to date. "
             "A retention team would call from the top.")
    segs = st.multiselect("Segments", sorted(scores.segment.dropna().unique()),
                          default=["Champions", "Loyal", "At risk", "Hibernating high value"])
    min_p = st.slider("Minimum churn probability", 0.0, 1.0, 0.5, 0.05)
    view = scores[scores.segment.isin(segs) & (scores.churn_probability >= min_p)]
    st.write(f"{len(view):,} customers · ${view.value_at_risk.sum():,.0f} value at risk")
    st.dataframe(view.head(500), width="stretch", hide_index=True)
    st.download_button("Download list (CSV)", view.to_csv(index=False), "churn_call_list.csv")
    st.plotly_chart(px.bar(deciles, x="decile", y="churn_rate",
                           title="Actual churn rate by predicted-risk decile (1 = riskiest)"),
                    width="stretch")
