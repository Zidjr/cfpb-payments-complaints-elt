"""Payments & Support Operations Hub + Restitution Risk Scorer (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.explain import build_tree_explainer, compute_local_drivers  # noqa: E402

DB_PATH = ROOT / "data" / "warehouse" / "cfpb.duckdb"
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(
    page_title="CFPB Payments & Support Operations Hub",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
      }
      .triage-card {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 1rem;
        border-left: 5px solid;
      }
      .triage-high { background: #fef2f2; border-color: #dc2626; color: #7f1d1d; }
      .triage-mod  { background: #eff6ff; border-color: #1d4ed8; color: #1e3a8a; }
      .triage-low  { background: #f0fdf4; border-color: #16a34a; color: #14532d; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle() -> dict | None:
    return joblib.load(BUNDLE_PATH) if BUNDLE_PATH.exists() else None


@st.cache_resource
def load_explainer(_pipeline):
    return build_tree_explainer(_pipeline)


@st.cache_data
def load_metrics() -> dict | None:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None


STATE_ZIP_PREFIX: dict[str, str] = {
    "CA": "902",
    "NY": "100",
    "TX": "750",
    "FL": "331",
    "IL": "606",
    "GA": "303",
    "NJ": "070",
    "PA": "191",
    "OH": "432",
    "NC": "282",
}


def _safe_rate(val: object, fallback: float) -> float:
    return fallback if (val is None or pd.isna(val)) else float(val)


@st.cache_data
def load_warehouse_tables() -> dict[str, pd.DataFrame]:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return {
            "sla_monthly": con.execute(
                "SELECT * FROM gold.mart_payments_sla_monthly ORDER BY year_month"
            ).df(),
            "company_bench": con.execute(
                "SELECT * FROM gold.mart_company_relief_benchmark ORDER BY total_complaints DESC"
            ).df(),
            "taxonomy": con.execute(
                """
                SELECT DISTINCT product, sub_product, issue, sub_issue
                FROM gold.dim_product_issue
                ORDER BY product, sub_product, issue, sub_issue
                """
            ).df(),
            "company_priors": con.execute(
                """
                SELECT
                    company,
                    company_prior_complaints,
                    company_prior_relief_rate,
                    company_prior_90d_complaints,
                    company_prior_90d_relief_rate
                FROM gold.mart_ml_complaint_features
                QUALIFY row_number() OVER (
                    PARTITION BY company
                    ORDER BY date_received DESC, complaint_id DESC
                ) = 1
                """
            ).df(),
            "product_issue_priors": con.execute(
                """
                SELECT
                    product,
                    issue,
                    product_issue_prior_complaints,
                    product_issue_prior_relief_rate
                FROM gold.mart_ml_complaint_features
                QUALIFY row_number() OVER (
                    PARTITION BY product, issue
                    ORDER BY date_received DESC, complaint_id DESC
                ) = 1
                """
            ).df(),
        }


@st.cache_data
def load_filtered_ops(selected_products: tuple[str, ...]) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Query exact complaint-level KPIs and product-scoped institution benchmarks."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        if selected_products:
            placeholders = ", ".join(["?"] * len(selected_products))
            where_sql = f"WHERE p.product IN ({placeholders})"
            params = list(selected_products)
        else:
            where_sql = ""
            params = []

        kpi_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_complaints,
                AVG(CASE WHEN f.is_timely THEN 1.0 ELSE 0.0 END) AS timely_rate,
                COALESCE(
                    SUM(CASE WHEN f.is_monetary_relief THEN 1.0 ELSE 0.0 END)
                    / NULLIF(SUM(CASE WHEN f.is_resolved THEN 1.0 ELSE 0.0 END), 0.0),
                    0.0
                ) AS relief_rate,
                QUANTILE_CONT(f.routing_delay_hours, 0.5) AS median_delay
            FROM gold.fct_complaints AS f
            INNER JOIN gold.dim_product_issue AS p
                ON f.product_issue_key = p.product_issue_key
            {where_sql}
            """,
            params,
        ).fetchone()

        bench = con.execute(
            f"""
            WITH scoped AS (
                SELECT
                    c.company,
                    p.issue,
                    f.is_resolved,
                    f.is_timely,
                    f.is_monetary_relief,
                    f.is_non_monetary_relief
                FROM gold.fct_complaints AS f
                INNER JOIN gold.dim_company AS c
                    ON f.company_key = c.company_key
                INNER JOIN gold.dim_product_issue AS p
                    ON f.product_issue_key = p.product_issue_key
                {where_sql}
            ),
            stats AS (
                SELECT
                    company,
                    COUNT(*) AS total_complaints,
                    AVG(CASE WHEN is_timely THEN 1.0 ELSE 0.0 END) AS timely_response_rate,
                    COALESCE(
                        SUM(CASE WHEN is_monetary_relief THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN is_resolved THEN 1.0 ELSE 0.0 END), 0.0),
                        0.0
                    ) AS monetary_relief_rate,
                    COALESCE(
                        SUM(CASE WHEN is_non_monetary_relief THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN is_resolved THEN 1.0 ELSE 0.0 END), 0.0),
                        0.0
                    ) AS non_monetary_relief_rate
                FROM scoped
                GROUP BY company
            ),
            top_iss AS (
                SELECT
                    company,
                    issue AS top_issue,
                    ROW_NUMBER() OVER (PARTITION BY company ORDER BY COUNT(*) DESC, issue ASC) AS rn
                FROM scoped
                GROUP BY company, issue
            )
            SELECT
                s.company,
                s.total_complaints,
                s.timely_response_rate,
                s.monetary_relief_rate,
                s.non_monetary_relief_rate,
                t.top_issue
            FROM stats AS s
            LEFT JOIN top_iss AS t
                ON s.company = t.company AND t.rn = 1
            ORDER BY s.total_complaints DESC, s.company ASC
            """,
            params,
        ).df()

    kpis = {
        "total_complaints": int(kpi_row[0] or 0),
        "timely_rate": float(kpi_row[1] or 0.0),
        "relief_rate": float(kpi_row[2] or 0.0),
        "median_delay": float(kpi_row[3] or 0.0),
    }
    return kpis, bench


st.title("Payments & Support Complaints: Live-API ELT & Restitution Risk Hub")
st.caption(
    "US CFPB Consumer Complaints REST API · Medallion dbt-duckdb Star Schema · Temporal-Split Monetary Relief & Escalation Queue ML"
)

if not DB_PATH.exists() or not BUNDLE_PATH.exists():
    st.error("Warehouse or model artifact missing. Run `make backfill && make dbt && make train` first.")
    st.stop()

tables = load_warehouse_tables()
bundle = load_bundle()
metrics = load_metrics()

sla_df = tables["sla_monthly"]
bench_df = tables["company_bench"]
taxonomy_df = tables["taxonomy"]
company_priors_df = tables["company_priors"].set_index("company")
pi_priors_df = tables["product_issue_priors"].set_index(["product", "issue"])

with st.sidebar:
    st.header("Product Scope Filter")
    all_products = sorted(sla_df["product"].unique().tolist())
    selected_products = st.multiselect("Products", all_products, default=all_products)
    min_vol = st.slider("Min Company Volume (Leaderboard)", min_value=50, max_value=1000, value=250, step=50)
    if metrics:
        champ = metrics["champion_model"]
        test_m = metrics["held_out_future_test"][champ]
        st.divider()
        st.caption(f"**Champion Model:** `{champ}`")
        st.metric("Future Test PR-AUC", f"{test_m['pr_auc']:.3f}", delta=f"Base: {test_m['base_rate']:.3f}")
        st.metric("Top-10% Queue Capture", f"{test_m['capture_at_10pct']:.1%}", delta=f"{test_m['lift_at_10pct']:.2f}x lift")

active_products = tuple(selected_products) if selected_products else tuple(all_products)
filtered_sla = sla_df[sla_df["product"].isin(active_products)]
filtered_kpis, filtered_bench_df = load_filtered_ops(active_products)

tab_ops, tab_scorer = st.tabs(["Payments & Support Operations", "Escalation & Restitution Risk Scorer"])

with tab_ops:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Complaints in Warehouse", f"{filtered_kpis['total_complaints']:,}")
    k2.metric("Timely Response SLA", f"{filtered_kpis['timely_rate']:.1%}")
    k3.metric("Monetary Relief Rate", f"{filtered_kpis['relief_rate']:.1%}")
    k4.metric("Median Routing Delay", f"{filtered_kpis['median_delay']:.1f} hrs")

    monthly_agg = (
        filtered_sla.groupby(["year_month", "product"], as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "complaints": int(g["total_complaints"].sum()),
                    "monetary_relief_pct": float(
                        (g["monetary_relief_rate"] * g["resolved_complaints"]).sum()
                        / max(g["resolved_complaints"].sum(), 1)
                        * 100.0
                    ),
                }
            ),
            include_groups=False,
        )
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        fig_vol = px.area(
            monthly_agg,
            x="year_month",
            y="complaints",
            color="product",
            title="Monthly Payments & Banking Complaint Volume",
            color_discrete_sequence=["#1d4ed8", "#0f766e", "#d97706"],
        )
        fig_vol.update_layout(
            margin=dict(l=10, r=10, t=42, b=10),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=-0.38, title=""),
            xaxis_title="",
            yaxis_title="Complaints",
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    with c_right:
        fig_rel = px.line(
            monthly_agg,
            x="year_month",
            y="monetary_relief_pct",
            color="product",
            markers=True,
            title="Monthly Monetary Restitution Rate (%) by Product",
            color_discrete_sequence=["#1d4ed8", "#0f766e", "#d97706"],
        )
        fig_rel.update_layout(
            margin=dict(l=10, r=10, t=42, b=10),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=-0.38, title=""),
            xaxis_title="",
            yaxis_title="Monetary Relief (%)",
        )
        st.plotly_chart(fig_rel, use_container_width=True)

    st.subheader(f"Institution Restitution Benchmark (≥ {min_vol} Complaints)")
    top_co = filtered_bench_df[filtered_bench_df["total_complaints"] >= min_vol].head(12).copy()
    top_co_display = pd.DataFrame(
        {
            "Institution": top_co["company"],
            "Complaints": top_co["total_complaints"],
            "Timely SLA": (top_co["timely_response_rate"] * 100).map(lambda x: f"{x:.1f}%"),
            "Monetary Relief": (top_co["monetary_relief_rate"] * 100).map(lambda x: f"{x:.1f}%"),
            "Non-Monetary Relief": (top_co["non_monetary_relief_rate"] * 100).map(lambda x: f"{x:.1f}%"),
            "Top Payment/Support Issue": top_co["top_issue"],
        }
    )
    st.dataframe(
        top_co_display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Complaints": st.column_config.NumberColumn("Complaints", format="localized"),
        },
    )

with tab_scorer:
    col_in, col_out = st.columns([1.05, 1.25], gap="large")

    with col_in:
        st.subheader("Incoming Complaint Ticket")
        product_opts = sorted(taxonomy_df["product"].dropna().unique().tolist())
        default_prod_idx = product_opts.index("Credit card") if "Credit card" in product_opts else 0
        product = st.selectbox("Product Line", product_opts, index=default_prod_idx)
        prod_sub = taxonomy_df[taxonomy_df["product"] == product]

        sub_prod_opts = sorted(prod_sub["sub_product"].dropna().unique().tolist())
        default_sp_idx = (
            sub_prod_opts.index("General-purpose credit card or charge card")
            if "General-purpose credit card or charge card" in sub_prod_opts
            else 0
        )
        sub_product = st.selectbox("Sub-Product", sub_prod_opts, index=default_sp_idx)

        issue_opts = sorted(prod_sub["issue"].dropna().unique().tolist())
        default_issue_idx = (
            issue_opts.index("Problem with a purchase shown on your statement")
            if "Problem with a purchase shown on your statement" in issue_opts
            else 0
        )
        issue = st.selectbox("Primary Issue", issue_opts, index=default_issue_idx)
        issue_sub = prod_sub[prod_sub["issue"] == issue]
        sub_issue_opts = sorted(issue_sub["sub_issue"].dropna().unique().tolist())
        sub_issue = st.selectbox("Sub-Issue", sub_issue_opts, index=0)

        top_companies = bench_df.head(40)["company"].tolist()
        default_co_idx = top_companies.index("CITIBANK, N.A.") if "CITIBANK, N.A." in top_companies else 0
        company = st.selectbox("Financial Institution", top_companies, index=default_co_idx)

        r1, r2, r3 = st.columns(3)
        channel = r1.selectbox("Submitted Via", ["Web", "Phone", "Referral", "Postal mail", "Fax"])
        state = r2.selectbox("Consumer State", list(STATE_ZIP_PREFIX.keys()))
        tags = r3.selectbox("Consumer Tag", ["None", "Older American", "Servicemember", "Older American, Servicemember"])

        r4, r5, r6 = st.columns(3)
        delay_hrs = r4.number_input("Routing Delay (hours)", min_value=0, max_value=240, value=6)
        zip_masked = r5.selectbox(
            "ZIP Masked?", [(0, "No (5-digit)"), (1, "Yes (Masked)")], format_func=lambda x: x[1]
        )[0]
        received_month = r6.selectbox("Received Month", list(range(1, 13)), index=10)

    # Pull latest mature (>= 16d lagged) priors per company and product-issue with NaN guards
    base_rate = float(bundle["train_base_rate"])
    if company in company_priors_df.index:
        co_row = company_priors_df.loc[company]
        co_prior_cnt = int(co_row["company_prior_complaints"])
        co_prior_rate = _safe_rate(co_row["company_prior_relief_rate"], base_rate)
        co_90d_cnt = int(co_row["company_prior_90d_complaints"])
        co_90d_rate = _safe_rate(co_row["company_prior_90d_relief_rate"], base_rate)
    else:
        co_prior_cnt, co_prior_rate, co_90d_cnt, co_90d_rate = 0, base_rate, 0, base_rate

    if (product, issue) in pi_priors_df.index:
        pi_row = pi_priors_df.loc[(product, issue)]
        pi_prior_cnt = int(pi_row["product_issue_prior_complaints"])
        pi_prior_rate = _safe_rate(pi_row["product_issue_prior_relief_rate"], base_rate)
    else:
        pi_prior_cnt, pi_prior_rate = 0, base_rate

    row_payload = pd.DataFrame(
        [
            {
                "product": product,
                "sub_product": sub_product,
                "issue": issue,
                "sub_issue": sub_issue,
                "company": company,
                "submitted_via": channel,
                "state": state,
                "zip_prefix": None if zip_masked == 1 else STATE_ZIP_PREFIX.get(state, "100"),
                "tags": tags,
                "is_zip_masked": int(zip_masked),
                "routing_delay_hours": int(delay_hrs),
                "received_month": int(received_month),
                "received_dow": 2,
                "received_hour": 14,
                "is_weekend": 0,
                "complaint_what_happened": None,
                "company_prior_complaints": co_prior_cnt,
                "company_prior_relief_rate": co_prior_rate,
                "company_prior_90d_complaints": co_90d_cnt,
                "company_prior_90d_relief_rate": co_90d_rate,
                "product_issue_prior_complaints": pi_prior_cnt,
                "product_issue_prior_relief_rate": pi_prior_rate,
            }
        ]
    )

    prob = float(bundle["pipeline"].predict_proba(row_payload)[0, 1])
    top10_cut = float(bundle["top10_cutoff"])
    top25_cut = float(bundle["top25_cutoff"])

    with col_out:
        st.subheader("Escalation Queue Assessment")
        if prob >= top10_cut:
            tier, cls, msg = (
                "TOP-10% PRIORITY ESCALATION",
                "triage-high",
                "Route directly to senior dispute / restitution specialist queue for proactive resolution.",
            )
        elif prob >= top25_cut:
            tier, cls, msg = (
                "ELEVATED REVIEW QUEUE",
                "triage-mod",
                "Assign to Tier-2 payments support review with transaction-ledger verification.",
            )
        else:
            tier, cls, msg = (
                "STANDARD SUPPORT WORKFLOW",
                "triage-low",
                "Handle via standard SLA response queue with structured written explanation.",
            )
        st.markdown(f'<div class="triage-card {cls}"><strong>{tier}</strong><br/>{msg}</div>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Restitution Risk Score", f"{prob:.1%}", delta=f"Top-10% cutoff: {top10_cut:.1%}")
        m2.metric("Company Prior Relief Rate", f"{float(row_payload['company_prior_relief_rate'].iloc[0]):.1%}")
        m3, m4 = st.columns(2)
        m3.metric("Issue Prior Relief Rate", f"{float(row_payload['product_issue_prior_relief_rate'].iloc[0]):.1%}")
        m4.metric("Company 90d Prior Volume", f"{int(row_payload['company_prior_90d_complaints'].iloc[0]):,}")

        drivers = compute_local_drivers(
            bundle["pipeline"],
            row_payload,
            top_k=8,
            explainer=load_explainer(bundle["pipeline"]),
        )
        st.markdown("#### Top Local Risk Drivers")
        drv_df = pd.DataFrame(drivers).iloc[::-1]
        fig_d, ax = plt.subplots(figsize=(7.2, 3.8), dpi=140)
        colors = ["#1d4ed8" if v >= 0 else "#64748b" for v in drv_df["shap_value"]]
        ax.barh(drv_df["feature"], drv_df["shap_value"], color=colors)
        ax.axvline(0.0, color="#94a3b8", linewidth=1.0)
        ax.set_xlabel("SHAP Contribution (Blue = Higher Restitution Likelihood, Slate = Lower)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        fig_d.tight_layout()
        st.pyplot(fig_d, use_container_width=True)
        plt.close(fig_d)
