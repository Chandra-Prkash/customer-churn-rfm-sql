"""
End-to-end pipeline:
  1. Load raw CDNOW transactions into SQLite and clean them (SQL)
  2. Business KPIs, cohort retention and RFM segments (SQL)
  3. Churn features + labels at two cutoff dates (SQL)
  4. Train churn models on the earlier cutoff, test on the later one (out-of-time)
  5. Save tables, figures and metrics used by the README and the Streamlit app

Run:  python -m src.pipeline
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.db import ROOT, build_database, run_sql_file, set_params

OUT = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

# Train: behaviour up to 30 Jun 1997 -> did they buy in the next 6 months?
# Test : behaviour up to 31 Dec 1997 -> did they buy in the next 6 months?
# The training outcome must end by the test cutoff. Otherwise the model learns from purchases that
# are also part of the test outcome.
TRAIN_CUTOFF, TRAIN_HORIZON = "1997-06-30", "1997-12-31"
TEST_CUTOFF, TEST_HORIZON = "1997-12-31", "1998-06-30"

FEATURES = [
    "recency_days", "tenure_days", "frequency", "monetary", "avg_order_value",
    "max_order_value", "total_items", "avg_gap_days", "first_order_value",
    "orders_last_90d", "spend_last_90d",
]
RANDOM_STATE = 42

# Colours (validated reference palette, light mode)
BLUE, ORANGE, GRAY, TEXT = "#257de0", "#f47230", "#9c9c9c", "#191919"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#eeeeee",
        "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.titlelocation": "left", "text.color": TEXT, "axes.labelcolor": "#666666",
        "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10,
        "lines.linewidth": 2,
    })


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    # 1-order customers have no gap between orders: use their tenure instead
    X["avg_gap_days"] = X["avg_gap_days"].fillna(X["tenure_days"])
    return X


def build_models() -> dict[str, Pipeline]:
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    logreg = Pipeline([
        ("prep", ColumnTransformer([("num", Pipeline([("log", log), ("scale", StandardScaler())]), FEATURES)])),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    gbm = Pipeline([
        ("clf", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=1.0, random_state=RANDOM_STATE)),
    ])
    return {"Logistic regression": logreg, "Gradient boosting": gbm}


def decile_table(y: pd.Series, p: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y.values, "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), churn_rate=("y", "mean"),
                                               avg_score=("p", "mean"))
    t["lift"] = t["churn_rate"] / d["y"].mean()
    return t.reset_index()


def main() -> None:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    con = build_database(ROOT / "data" / "cdnow.db")
    dq = pd.read_sql_query("SELECT * FROM v_data_quality", con)
    kpis = run_sql_file(con, "02_monthly_kpis.sql")
    cohorts = run_sql_file(con, "03_cohort_retention.sql")

    set_params(con, TEST_CUTOFF)
    rfm_summary = run_sql_file(con, "04_rfm_segments.sql")
    rfm = pd.read_sql_query("SELECT * FROM rfm", con)

    set_params(con, TRAIN_CUTOFF, TRAIN_HORIZON)
    train = run_sql_file(con, "05_churn_features.sql")
    set_params(con, TEST_CUTOFF, TEST_HORIZON)
    test = run_sql_file(con, "05_churn_features.sql")
    con.close()

    for name, df in {"data_quality": dq, "monthly_kpis": kpis, "cohort_retention": cohorts,
                     "rfm_segment_summary": rfm_summary}.items():
        df.to_csv(OUT / f"{name}.csv", index=False)

    # ---------------- Modelling ----------------
    X_tr, y_tr = prepare(train), train["churned"]
    X_te, y_te = prepare(test), test["churned"]

    results, scores = {}, {}
    # Baseline: a simple business rule -> score = recency (older = more likely to churn)
    base_p = X_te["recency_days"] / X_te["recency_days"].max()
    results["Baseline: recency only"] = {
        "roc_auc": roc_auc_score(y_te, base_p),
        "pr_auc": average_precision_score(y_te, base_p),
        "brier": None,
    }
    scores["Baseline: recency only"] = base_p.values

    fitted = {}
    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        fitted[name], scores[name] = model, p
        results[name] = {
            "roc_auc": roc_auc_score(y_te, p),
            "pr_auc": average_precision_score(y_te, p),
            "brier": brier_score_loss(y_te, p),
        }

    # Pick by ROC-AUC. Read the permutation importances of logistic regression with care:
    # monetary, frequency and avg order value are collinear, which inflates them.
    best_name = max(fitted, key=lambda n: results[n]["roc_auc"])
    best, p_best = fitted[best_name], scores[best_name]
    deciles = decile_table(y_te, p_best)
    deciles.to_csv(OUT / "churn_lift_by_decile.csv", index=False)

    # Returning-customer view: who should a retention team call first?
    # Value at risk = churn probability x what the customer spent in the last 12 months.
    scored = test[["customer_id", "recency_days", "frequency", "monetary", "churned"]].copy()
    scored["churn_probability"] = p_best.round(4)
    scored = scored.merge(rfm[["customer_id", "segment", "rfm_code"]], on="customer_id", how="left")
    scored["value_at_risk"] = (scored["churn_probability"] * scored["monetary"]).round(2)
    scored = scored.rename(columns={"churned": "actually_churned_next_6m"})
    scored.sort_values("value_at_risk", ascending=False).to_csv(OUT / "customer_churn_scores.csv", index=False)

    # Top-1,000 call list vs. a recency-only call list: how much at-risk revenue do they cover?
    top_n = 1000
    churners = scored[scored["actually_churned_next_6m"] == 1]
    by_model = scored.nlargest(top_n, "value_at_risk")
    scored["_rule_score"] = scored["recency_days"] / scored["recency_days"].max() * scored["monetary"]
    by_rule = scored.nlargest(top_n, "_rule_score")
    coverage = {
        "model_list_churner_spend_share": float(by_model.loc[by_model.actually_churned_next_6m == 1, "monetary"].sum() / churners["monetary"].sum()),
        "rule_list_churner_spend_share": float(by_rule.loc[by_rule.actually_churned_next_6m == 1, "monetary"].sum() / churners["monetary"].sum()),
    }

    perm = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=5,
                                  random_state=RANDOM_STATE)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean})
                  .sort_values("importance", ascending=False))
    importance.to_csv(OUT / "feature_importance.csv", index=False)

    metrics = {
        "train_cutoff": TRAIN_CUTOFF, "train_horizon_end": TRAIN_HORIZON,
        "test_cutoff": TEST_CUTOFF, "test_horizon_end": TEST_HORIZON,
        "train_customers": int(len(train)), "test_customers": int(len(test)),
        "train_churn_rate": float(y_tr.mean()), "test_churn_rate": float(y_te.mean()),
        "models": results, "best_model": best_name,
        "top_decile_return_rate": float(1 - deciles.loc[9, "churn_rate"]),
        "top_decile_lift": float(deciles.loc[0, "lift"]),
        "top_decile_churn_rate": float(deciles.loc[0, "churn_rate"]),
        "bottom_decile_churn_rate": float(deciles.loc[9, "churn_rate"]),
        f"top_{top_n}_list": coverage,
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------------- Figures ----------------
    # 1. Monthly revenue
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(kpis["month"], kpis["revenue"] / 1000, color=BLUE, marker="o", markersize=4)
    ax.set_title("Monthly revenue ($K): spike from the Q1-1997 sign-up wave, then a long tail")
    ax.set_ylabel("Revenue ($K)")
    ax.tick_params(axis="x", rotation=45)
    fig.savefig(FIG / "01_monthly_revenue.png"); plt.close(fig)

    # 2. Cohort retention curves
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cols = {"1997-01": BLUE, "1997-02": ORANGE, "1997-03": "#00b894"}
    for c, g in cohorts[cohorts.month_number > 0].groupby("cohort_month"):
        if c in cols:
            ax.plot(g["month_number"], g["retention_pct"], color=cols[c], label=f"{c} cohort")
    ax.set_title("Share of each sign-up cohort that buys again, by months since first order")
    ax.set_xlabel("Months since first order"); ax.set_ylabel("Active customers (%)")
    ax.legend(frameon=False)
    fig.savefig(FIG / "02_cohort_retention.png"); plt.close(fig)

    # 3. RFM segments: share of customers vs share of revenue
    s = rfm_summary[rfm_summary.customers >= 50].sort_values("pct_revenue")
    y = np.arange(len(s)); h = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(y + h / 2, s["pct_customers"], height=h - 0.02, color=GRAY, label="% of customers")
    ax.barh(y - h / 2, s["pct_revenue"], height=h - 0.02, color=BLUE, label="% of revenue")
    for yi, v in zip(y - h / 2, s["pct_revenue"]):
        ax.text(v + 0.5, yi, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, s["segment"]); ax.set_xlabel("%")
    ax.set_title("RFM segments (as of 31 Dec 1997): 11% of customers drive 44% of revenue")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "03_rfm_segments.png"); plt.close(fig)

    # 4. ROC curves
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for (name, p), col in zip(scores.items(), [GRAY, ORANGE, BLUE]):
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, color=col, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#dddddd", lw=1, ls="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Out-of-time test (cutoff 31 Dec 1997)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / "04_roc_curves.png"); plt.close(fig)

    # 5. Lift by decile
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(deciles["decile"].astype(int), deciles["churn_rate"] * 100, color=BLUE, width=0.7)
    ax.axhline(y_te.mean() * 100, color=GRAY, lw=1.5, ls="--")
    ax.text(10.4, y_te.mean() * 100, f"avg {y_te.mean():.0%}", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(range(1, 11)); ax.set_xlabel("Risk decile (1 = highest predicted churn)")
    ax.set_ylabel("Actual churn (%)")
    ax.set_title("Actual churn rate by predicted-risk decile")
    fig.savefig(FIG / "05_lift_by_decile.png"); plt.close(fig)

    # 6. Feature importance
    imp = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(imp["feature"], imp["importance"], color=BLUE, height=0.6)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"What drives the churn score ({best_name})")
    fig.savefig(FIG / "06_feature_importance.png"); plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(rfm_summary.to_string(index=False))
    print(deciles.to_string(index=False))
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
