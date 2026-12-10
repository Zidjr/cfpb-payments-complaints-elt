# Architecture & Engineering Decisions (`cfpb-payments-complaints-elt`)

Design notes covering why key choices were made, bugs caught during live runs, and how each layer is verified.

## 1. Ingestion: Working With Real CFPB API Limits (`src/ingest/cfpb_client.py`)

- **Why adaptive window splitting with both `format=csv` and `search_after` JSON?**
  Checking `cfpb/ccdb5-api` and live responses exposed two hard server limits:
  1. JSON `search` caps deep pagination at **10,000 hits** unless using Elasticsearch `search_after` cursors, with a 20 req/min rate limit.
  2. Bulk `format=csv` export streams up to **100,000 rows per request** (2 req/min), whereas `format=json` bulk exports and public consumer narratives were removed upstream in CFPB PR #256.
  The client handles both paths:
  - `fetch_window_search` checks `hits.total` (including `relation == "gte"` so single-day pagination never truncates early) and splits windows over `9,500` hits in half.
  - `fetch_window_export` streams CSV exports (stripping any leading UTF-8 BOM), reactively splits windows on HTTP 400 `"exceeds the export limit"`, and pauses between splits (`export_split_delay_s`).
  - Both paths respect HTTP `Retry-After` headers on `429` alongside exponential backoff via `tenacity`, validate `product_slug` and `YYYY-MM` partition names against path traversal, and write partitions atomically (`.tmp` replaced via `os.replace`) alongside `data/state/watermarks.json`.

## 2. Bronze Layer: Disabling DuckDB `hive_partitioning` Overwrite

- **Bug caught during visual inspection:**
  Raw files sit in Hive-style folders (`data/raw/product=money_transfer/year_month=2025-05/complaints.jsonl`). By default, DuckDB's `read_json()` assumes `hive_partitioning = true` and silently overwrites the JSON `product` field (`"Money transfer, virtual currency, or money service"`) with the folder slug (`"money_transfer"`).
- **Fix and regression test:**
  Setting `hive_partitioning = false` explicitly in `dbt_project/models/bronze/bronze_complaints.sql` keeps CFPB's canonical product names intact, checked by an explicit test in `tests/test_dbt_warehouse.py`.

## 3. Warehouse Grain & Zero-Leakage SQL Features (`gold.mart_ml_complaint_features`)

- **Deduplication grain:** Overlapping backfills or month-boundary retries can leave duplicate `complaint_id` rows (or whitespace-padded IDs) across JSONL files. `silver_complaints.sql` normalizes `nullif(trim(complaint_id), '')` before `row_number()` and breaks ties deterministically using `date_sent_to_company_raw desc nulls last, date_received_raw desc nulls last, _ingested_file desc`.
- **Unresolved records (`In progress`):** Kept in `silver.silver_complaints` and `gold.fct_complaints` for accurate SLA volume counts (with BI mart relief rates dividing by `nullif(resolved_complaints, 0)` to avoid right-censoring bias), and filtered out of `gold.mart_ml_complaint_features` (`where is_resolved`) so pending tickets are never treated as negative (`0`) outcomes.
- **16-day label-maturity buffer past CFPB's 15-day response SLA:** CFPB gives institutions 15 calendar days to respond and does not publish `date_resolved`. Instead of a 1-day lag (which would pull outcomes from `T-1..T-15` that are still unresolved at real-time scoring), `mart_ml_complaint_features.sql` rolls up to daily grain and computes cumulative (`range between unbounded preceding and 16 preceding`) and 90-day rolling (`range between 105 preceding and 16 preceding`) priors over integer day offsets. Verified by both the dbt fixture test (checking Day 10 immature exclusion, Day 20 mature inclusion, and Day 120 90-day roll-off) and an independent Python reference test.

## 4. Temporal ML Design & Calibration Choices (`src/ml/`)

- **Why a chronological split instead of random K-Fold?**
  Payment complaint volumes shift sharply over time (for example, the Jan 2025 P2P wallet surge visible in the Operations Hub). Random splits leak regime spikes and institution trends across folds. Training uses `2024-01..2025-06` (`300,414` rows), validation tunes model choice and queue cutoffs on `2025-07..2025-09` (`51,781` rows), and final metrics run once on untouched `2025-10..2025-11` (`33,455` rows).
- **Why unweighted log-loss on GBDTs instead of `scale_pos_weight`?**
  With `300k+` training rows and a ~10% positive rate, adding `scale_pos_weight ≈ 9` distorted probability calibration heavily (Brier score worsened from `0.085` to `0.185`) and reduced Top-10% precision. Training LightGBM and XGBoost on unweighted log-loss keeps probabilities well calibrated (`Brier = 0.0851`) while maximizing PR-AUC (`0.3674`) and Top-10% queue capture (`36.1%`).
- **Text cleaning and negation handling:** `ComplaintTextExtractor` drops placeholders (`"Not specified"`, `"None"`) and expands English contractions (`didn't` to `did not`), while `TfidfVectorizer` keeps negation words (`not`, `no`, `cannot`, `never`) and strips auxiliary `did` and `does` so phrases like `"Account didn't receive terms advertised"` do not collapse into `"account did"`.

## 5. Verification

Every change goes through four checks:
1. **Static analysis:** `ruff check .` (Python) and `sqlfluff lint` (DuckDB dbt SQL).
2. **Unit and contract tests (`pytest`, 21 tests):** Mocked HTTP error, `Retry-After`, `relation=="gte"`, BOM, and path-traversal suites (`respx`), isolated `dbt-duckdb` double-run idempotency plus 16-day maturity leakage tests in `tmp_path`, and temporal split, negation, and SHAP tests.
3. **Warehouse data quality:** `37` dbt schema and singular tests run twice in a row (`PASS=46 WARN=0 ERROR=0`) to verify idempotency.
4. **Live UI and figure audit:** Headless Chrome CDP captures of both Streamlit tabs plus inspection of every generated Matplotlib and SHAP chart before committing.
