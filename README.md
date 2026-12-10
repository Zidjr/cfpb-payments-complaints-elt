# CFPB Payments & Support Complaints: Live-API ELT & Restitution Risk Engine

A data engineering, analytics engineering, and machine learning pipeline built on the public **US Consumer Financial Protection Bureau (CFPB) Consumer Complaints REST API** (no auth required). It pulls **385,653** real payments and digital banking complaints (`2024-01-01` through `2025-11-30`), models them into a tested **Bronze, Silver, and Gold** star schema in **DuckDB + dbt**, trains a chronological escalation queue predicting monetary restitution, and serves an interactive **Streamlit** operations and risk scoring app.

## Why This Matters for Payments & Support Operations

In digital wallets, card issuing, and retail banking, **10.2%** of regulatory complaints end in **monetary relief** (refunds, fee reversals, or chargeback restitution), while the rest close with written explanations or non-monetary actions. Sending high-restitution cases straight to specialist queues instead of first-in-first-out triage cuts resolution latency and repeat escalations.

On a strict future holdout (`Oct to Nov 2025`, `n = 33,455` unseen complaints) using **16-day mature historical priors** (lagged past CFPB's 15-calendar-day response SLA), the unweighted **LightGBM** escalation model reaches **`0.367` PR-AUC** (`+34.9%` relative lift over a historical-rate heuristic) and captures **`36.1%` of all monetary relief cases inside the top 10% priority queue (`3.61×` lift, `41.3%` precision)**.

## Architecture

```mermaid
flowchart LR
    API["CFPB Public REST API<br/>(ccdb5-api · Zero Auth)"] -->|"Adaptive Window Split<br/>CSV Export + search_after Cursor<br/>Tenacity Backoff"| RAW["Hive-Partitioned JSONL<br/>data/raw/product=*/year_month=*/<br/>+ Atomic Watermarks"]
    RAW -->|"DuckDB read_json<br/>hive_partitioning = false"| BRONZE["Bronze View<br/>bronze.bronze_complaints<br/>(385,653 rows)"]
    BRONZE -->|"Deduplicate by complaint_id<br/>Clean masked ZIPs & delays"| SILVER["Silver Table<br/>silver.silver_complaints<br/>(385,653 rows)"]
    SILVER --> GOLD["Gold Star Schema & Marts<br/>dim_date · dim_company · dim_product_issue<br/>fct_complaints · mart_payments_sla_monthly<br/>mart_company_relief_benchmark"]
    SILVER -->|"16-Day Lagged Mature<br/>Windows (Zero Leakage)"| MLMART["Gold ML Feature Mart<br/>mart_ml_complaint_features<br/>(385,650 resolved rows)"]
    MLMART -->|"Chronological Split<br/>Train → Val → Future Test"| ML["ML + TF-IDF Pipeline<br/>LightGBM · XGBoost · Logistic<br/>SHAP Local & Global Drivers"]
    GOLD --> APP["Streamlit Operations Hub<br/>& Live Escalation Scorer"]
    ML --> APP
```

## Application Screenshots & Interactive Lineage

### Payments & Support Operations Hub
Tracks `385,653` warehouse complaints across all three payment and banking product lines, showing real volume surges (such as the Q4 2024 to Jan 2025 peer-to-peer wallet spike), monthly monetary restitution trends, and institution SLA leaderboards.

![Payments & Support Operations Hub](docs/screenshots/streamlit_ops_hub.png)

### Interactive Escalation & Restitution Risk Scorer
Scores incoming complaint tickets against validation-tuned escalation cutoffs (`Top-10%` at `32.3%`, `Top-25%` at `16.5%`), looks up mature (`>= 16-day` lagged) company and product-issue priors from DuckDB, and plots local **SHAP** feature contributions in real time.

![Escalation & Restitution Risk Scorer](docs/screenshots/streamlit_risk_scorer.png)

### Static dbt Docs & Lineage Catalog
A self-contained static `dbt docs` bundle is exported at [`docs/dbt-docs/index.html`](docs/dbt-docs/index.html) so the full model catalog, column descriptions, and Bronze/Silver/Gold lineage DAG can be explored in any browser or hosted directly on GitHub Pages with no backend server.

## Warehouse & Data Quality Metrics

Checked with **two consecutive `dbt build` runs** (`PASS=46 WARN=0 ERROR=0`: 9 models and 37 schema and singular tests) producing identical row counts across runs:

| Layer & Relation | Materialization | Row Count | Grain / Purpose |
| :--- | :--- | ---: | :--- |
| `bronze.bronze_complaints` | View | 385,653 | Raw newline-delimited JSON with `hive_partitioning = false` |
| `silver.silver_complaints` | Table | 385,653 | Deduplicated by trimmed `complaint_id`, cleaned ZIPs (`16.8%` masked), elapsed routing delays |
| `gold.dim_date` | Table | 700 | Calendar dimension (`2024-01-01` .. `2025-11-30`) |
| `gold.dim_company` | Table | 1,057 | Normalized financial institutions |
| `gold.dim_product_issue` | Table | 315 | Product / sub-product / issue / sub-issue taxonomy |
| `gold.fct_complaints` | Table | 385,653 | Fact table with surrogate keys & outcome flags |
| `gold.mart_payments_sla_monthly` | Table | 276 | Monthly × product × submission-channel SLA & resolved relief rates |
| `gold.mart_company_relief_benchmark` | Table | 1,057 | Institution volume, timely SLA (`99.3%` overall), resolved relief benchmarks & top issue |
| `gold.mart_ml_complaint_features` | Table | 385,650 | Resolved complaints (`In progress` excluded) with `>= 16-day` lagged priors |

**Product Breakdown (`silver.silver_complaints`):**
- **Credit card:** `158,108` complaints
- **Checking or savings account:** `129,324` complaints
- **Money transfer, virtual currency, or money service:** `98,221` complaints

## Temporal-Split ML Benchmark (Zero Future Leakage)

All models train strictly on past complaints and evaluate on unseen future months with **no overlap** and **no post-outcome columns** (`company_response`, `company_public_response`, and `timely` are blocked at both the SQL and Python layers):

- **Train:** `2024-01-01` .. `2025-06-30` (`300,414` rows, `9.92%` monetary relief rate)
- **Validation:** `2025-07-01` .. `2025-09-30` (`51,781` rows, `10.92%` monetary relief rate), used for champion selection and escalation cutoffs
- **Held-Out Future Test:** `2025-10-01` .. `2025-11-30` (`33,455` rows, `11.44%` monetary relief rate)

### Held-Out Future Test Results (`Oct to Nov 2025`, `n = 33,455`)

| Model | PR-AUC | ROC-AUC | Brier Score | Precision @ Top 10% | Capture @ Top 10% | Lift @ Top 10% | Capture @ Top 20% | F1 (Val-Tuned) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM (Champion)** | **0.3674** | **0.8256** | **0.0851** | **41.3%** | **36.1%** | **3.61×** | **57.7%** | **0.4217** |
| XGBoost | 0.3664 | 0.8247 | 0.0852 | 40.9% | 35.7% | 3.57× | 57.4% | 0.4178 |
| Logistic Regression + TF-IDF | 0.3486 | 0.8164 | 0.2124 | 38.7% | 33.8% | 3.38× | 56.0% | 0.4057 |
| Historical Rate Baseline | 0.2723 | 0.7726 | 0.0909 | 31.4% | 27.5% | 2.75× | 51.7% | 0.3754 |

> **Note on CFPB Text Signal:** Upstream CFPB API updates (PR #256) removed consumer narrative fields (`complaint_what_happened`) from public unauthenticated downloads. `ComplaintTextExtractor` checks narrative availability (`>= 5%` non-empty) and falls back to normalized issue and sub-issue taxonomy TF-IDF bigrams with contraction expansion (`didn't` to `did not`) and negation-preserving stop words (`not`, `no`, `cannot`, `never` kept).

### Model Evaluation & Explainability Figures

![Validation PR Curves & Future Test Escalation Gain](reports/figures/pr_and_escalation_gain.png)

![Global SHAP Beeswarm Drivers](reports/figures/shap_beeswarm.png)

![Top Restitution Issue Phrases (TF-IDF Logistic Weights)](reports/figures/top_phrases_restitution.png)

## Quickstart

Requires Python `3.11` and [`uv`](https://docs.astral.sh/uv/). On macOS Apple Silicon, install OpenMP once (`brew install libomp`) for LightGBM and XGBoost.

```bash
# 1. Install locked dependencies
make setup

# 2. Run linters (Ruff + SQLFluff) and full pytest suite (21 tests)
make ci

# 3. Backfill live CFPB complaints (zero auth; resumes safely via watermarks)
make backfill

# 4. Build & test the DuckDB medallion star schema (9 models + 37 dbt tests)
make dbt

# 5. Train temporal-split models, generate SHAP/PR figures & export bundle
make train

# 6. Launch the Streamlit Operations Hub & Risk Scorer
make app
```

## Repository Structure

```text
cfpb-payments-complaints-elt/
├── src/
│   ├── ingest/
│   │   ├── cfpb_client.py        # Adaptive window splitting, CSV export + search_after cursor, tenacity retries
│   │   └── backfill.py           # Atomic write-then-rename Hive JSONL writer + watermarks
│   └── ml/
│       ├── features.py           # Leakage guard, contraction-normalized text extractor, categorical normalizer
│       ├── train.py              # Chronological split, LightGBM/XGBoost/Logistic training & artifact export
│       ├── evaluate.py           # PR-AUC, Brier, Precision/Capture/Lift@Top-K, cumulative gain plots
│       └── explain.py            # SHAP global beeswarm, cached local drivers & TF-IDF phrase weights
├── dbt_project/
│   ├── models/bronze/            # bronze_complaints.sql (hive_partitioning = false)
│   ├── models/silver/            # silver_complaints.sql (dedup, ZIP & delay hygiene)
│   ├── models/gold/              # dim_*, fct_complaints, SLA/benchmark marts & lagged ML feature mart
│   └── tests/                    # Singular tests: no masked ZIPs, non-negative delays, bounded rates, resolved-only ML mart
├── app/streamlit_app.py          # Operations Hub + live SHAP Restitution Risk Scorer
├── tests/                        # Mocked API (respx), real dbt-duckdb fixture idempotency, temporal ML safety
├── reports/
│   ├── metrics.json              # Full validation & future-test metrics snapshot
│   └── figures/                  # PR/gain curves, SHAP beeswarm, TF-IDF phrase chart
├── docs/
│   ├── dbt-docs/index.html       # Self-contained interactive dbt lineage catalog (GitHub Pages ready)
│   └── screenshots/              # Live headless-Chrome captures of both Streamlit tabs
├── DECISIONS.md                  # Engineering trade-offs & walkthrough notes
└── Makefile
```

## Attribution & Data License

- **Dataset:** Public domain (**CC0-1.0**) Consumer Complaint Database served by the [US Consumer Financial Protection Bureau](https://www.consumerfinance.gov/data-research/consumer-complaints/) (`cfpb/ccdb5-api`).
- **Warehouse Architecture Patterns:** Informed by open-source [`dbt-duckdb`](https://github.com/duckdb/dbt-duckdb) (Apache-2.0) and [`edwinweber/dbt_duckdb_demo_public`](https://github.com/edwinweber/dbt_duckdb_demo_public) (MIT) medallion conventions.
- **Repository License:** [MIT](LICENSE).
