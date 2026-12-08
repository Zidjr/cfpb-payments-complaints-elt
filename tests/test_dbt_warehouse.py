from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[1]
DBT_DIR = REPO_ROOT / "dbt_project"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _run_dbt_build(db_path: Path, raw_glob: str, work_dir: Path) -> subprocess.CompletedProcess[str]:
    dbt_bin = Path(sys.executable).parent / "dbt"
    env = os.environ.copy()
    env["CFPB_DUCKDB_PATH"] = str(db_path)
    env["DBT_SEND_ANONYMOUS_USAGE_STATS"] = "false"
    vars_json = json.dumps({"raw_data_glob": raw_glob})
    return subprocess.run(
        [
            str(dbt_bin),
            "build",
            "--profiles-dir",
            str(DBT_DIR),
            "--project-dir",
            str(DBT_DIR),
            "--target-path",
            str(work_dir / "target"),
            "--log-path",
            str(work_dir / "logs"),
            "--vars",
            vars_json,
        ],
        cwd=str(DBT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_dbt_medallion_dedup_cleaning_leakage_and_double_run_idempotency(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    db_path = tmp_path / "warehouse" / "test_cfpb.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    may_rows = [
        # Day 1: valid 5-digit ZIP, monetary relief
        {
            "complaint_id": "101",
            "date_received": "2025-05-01T10:00:00.000Z",
            "date_sent_to_company": "2025-05-01T14:00:00.000Z",
            "product": "Money transfer, virtual currency, or money service",
            "sub_product": "Mobile or digital wallet",
            "issue": "Fraud or scam",
            "sub_issue": None,
            "company": "PAYPAL HOLDINGS, INC",
            "company_public_response": None,
            "company_response": "Closed with monetary relief",
            "timely": "Yes",
            "submitted_via": "Web",
            "state": "CA",
            "zip_code": "91101",
            "tags": None,
        },
        # Day 1 same company: fully masked XXXXX ZIP, explanation only, negative routing timestamp edge case
        {
            "complaint_id": "102",
            "date_received": "2025-05-01T15:00:00.000Z",
            "date_sent_to_company": "2025-05-01T12:00:00.000Z",
            "product": "Money transfer, virtual currency, or money service",
            "sub_product": "Mobile or digital wallet",
            "issue": "Fraud or scam",
            "sub_issue": None,
            "company": "PAYPAL HOLDINGS, INC",
            "company_public_response": None,
            "company_response": "Closed with explanation",
            "timely": "Yes",
            "submitted_via": "Web",
            "state": None,
            "zip_code": "XXXXX",
            "tags": "Older American",
        },
        # Day 10 (inside 15-day label maturity window): lowercase 750xx masked ZIP, monetary relief
        {
            "complaint_id": "103",
            "date_received": "2025-05-10T09:00:00.000Z",
            "date_sent_to_company": "2025-05-11T09:00:00.000Z",
            "product": "Money transfer, virtual currency, or money service",
            "sub_product": "Domestic (US) money transfer",
            "issue": "Fraud or scam",
            "sub_issue": None,
            "company": "PAYPAL HOLDINGS, INC",
            "company_public_response": None,
            "company_response": "Closed with monetary relief",
            "timely": "Yes",
            "submitted_via": "Phone",
            "state": "TX",
            "zip_code": "750xx",
            "tags": None,
        },
        # Day 20: past Day 1's 15-day maturity, while Day 10 is still immature, so only Day 1 counts
        {
            "complaint_id": "106",
            "date_received": "2025-05-20T09:50:00.000Z",
            "date_sent_to_company": "2025-05-20T10:10:00.000Z",
            "product": "Money transfer, virtual currency, or money service",
            "sub_product": "Domestic (US) money transfer",
            "issue": "Fraud or scam",
            "sub_issue": None,
            "company": "PAYPAL HOLDINGS, INC",
            "company_public_response": None,
            "company_response": "Closed with explanation",
            "timely": "Yes",
            "submitted_via": "Web",
            "state": "TX",
            "zip_code": "75001",
            "tags": None,
        },
        # Day 120: past Day 1's 90d window, so Day 1 drops out while Day 10 and Day 20 remain
        {
            "complaint_id": "107",
            "date_received": "2025-08-30T09:00:00.000Z",
            "date_sent_to_company": "2025-08-30T11:00:00.000Z",
            "product": "Money transfer, virtual currency, or money service",
            "sub_product": "Domestic (US) money transfer",
            "issue": "Fraud or scam",
            "sub_issue": None,
            "company": "PAYPAL HOLDINGS, INC",
            "company_public_response": None,
            "company_response": "Closed with explanation",
            "timely": "Yes",
            "submitted_via": "Web",
            "state": "TX",
            "zip_code": "75001",
            "tags": None,
        },
        # Unresolved In progress complaint stays in Silver/Fact but stays out of the ML mart
        {
            "complaint_id": "104",
            "date_received": "2025-05-03T09:00:00.000Z",
            "date_sent_to_company": "2025-05-03T10:00:00.000Z",
            "product": "Credit card",
            "sub_product": "General-purpose credit card or charge card",
            "issue": "Fees or interest",
            "sub_issue": None,
            "company": "CITIBANK, N.A.",
            "company_public_response": None,
            "company_response": "In progress",
            "timely": "Yes",
            "submitted_via": "Web",
            "state": "NY",
            "zip_code": "10001",
            "tags": None,
        },
    ]

    # Whitespace-padded duplicate complaint_id " 101 " in a later partition simulating backfill overlap
    june_rows = [
        dict(may_rows[0], complaint_id=" 101 ", date_sent_to_company="2025-05-01T14:00:00.000Z"),
        {
            "complaint_id": "105",
            "date_received": "2025-06-05T11:00:00.000Z",
            "date_sent_to_company": "2025-06-05T13:00:00.000Z",
            "product": "Checking or savings account",
            "sub_product": "Checking account",
            "issue": "Managing an account",
            "sub_issue": "Deposits and withdrawals",
            "company": "JPMORGAN CHASE & CO.",
            "company_public_response": None,
            "company_response": "Closed with non-monetary relief",
            "timely": "Yes",
            "submitted_via": "Referral",
            "state": "FL",
            "zip_code": "33101",
            "tags": "Servicemember",
        },
    ]

    _write_jsonl(
        raw_root / "product=money_transfer" / "year_month=2025-05" / "complaints.jsonl",
        may_rows,
    )
    _write_jsonl(
        raw_root / "product=checking_savings" / "year_month=2025-06" / "complaints.jsonl",
        june_rows,
    )
    raw_glob = str(raw_root / "product=*" / "year_month=*" / "complaints.jsonl")

    run1 = _run_dbt_build(db_path, raw_glob, tmp_path)
    assert run1.returncode == 0, f"dbt build #1 failed:\n{run1.stdout}\n{run1.stderr}"

    def _snapshot_counts() -> dict[str, int]:
        with duckdb.connect(str(db_path), read_only=True) as con:
            tables = [
                "silver.silver_complaints",
                "gold.dim_date",
                "gold.dim_company",
                "gold.dim_product_issue",
                "gold.fct_complaints",
                "gold.mart_payments_sla_monthly",
                "gold.mart_company_relief_benchmark",
                "gold.mart_ml_complaint_features",
            ]
            return {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}

    counts_run1 = _snapshot_counts()

    run2 = _run_dbt_build(db_path, raw_glob, tmp_path)
    assert run2.returncode == 0, f"dbt build #2 failed:\n{run2.stdout}\n{run2.stderr}"
    counts_run2 = _snapshot_counts()

    # Double-run idempotency
    assert counts_run1 == counts_run2
    # 8 raw rows (including whitespace-padded " 101 ") deduplicate down to 7 complaints
    assert counts_run1["silver.silver_complaints"] == 7
    assert counts_run1["gold.fct_complaints"] == 7
    # Excludes 1 "In progress" row -> 6 resolved ML rows
    assert counts_run1["gold.mart_ml_complaint_features"] == 6

    with duckdb.connect(str(db_path), read_only=True) as con:
        # JSON `product` column must not be overwritten by Hive directory slugs
        products = {
            r[0]: r[1]
            for r in con.execute("SELECT complaint_id, product FROM silver.silver_complaints").fetchall()
        }
        assert products["101"] == "Money transfer, virtual currency, or money service"
        assert products["104"] == "Credit card"
        assert products["105"] == "Checking or savings account"

        # Masked ZIP cleaning (case-insensitive 750xx) and true elapsed routing delay (20 min = 0 hrs)
        rows = con.execute(
            """
            SELECT complaint_id, zip_code, zip_prefix, is_zip_masked, routing_delay_hours
            FROM silver.silver_complaints
            ORDER BY complaint_id
            """
        ).fetchall()
        by_id = {r[0]: r for r in rows}
        assert by_id["101"][1:5] == ("91101", "911", False, 4)
        assert by_id["102"][1:5] == (None, None, True, 0)
        assert by_id["103"][1:5] == (None, "750", True, 24)
        assert by_id["106"][1:5] == ("75001", "750", False, 0)

        # Strictly mature (>=16d lag past CFPB 15d SLA) lagged company & 90d rolling rates
        ml_rows = con.execute(
            """
            SELECT
                complaint_id,
                company_prior_complaints,
                company_prior_relief_rate,
                company_prior_90d_complaints,
                company_prior_90d_relief_rate,
                product_issue_prior_complaints
            FROM gold.mart_ml_complaint_features
            WHERE complaint_id IN ('101', '102', '103', '106', '107')
            ORDER BY complaint_id
            """
        ).fetchall()
        ml_by_id = {r[0]: r[1:] for r in ml_rows}
        # Day 1 and Day 10 (only 9 days after Day 1) have 0 mature prior complaints
        assert ml_by_id["101"][:2] == (0, None)
        assert ml_by_id["102"][:2] == (0, None)
        assert ml_by_id["103"][:2] == (0, None)
        # Day 20 sees only Day 1's 2 complaints (19d prior; Day 10 is only 10d prior and still immature)
        assert ml_by_id["106"][0] == 2
        assert abs(ml_by_id["106"][1] - 0.5) < 1e-9
        assert ml_by_id["106"][2] == 2
        assert ml_by_id["106"][4] == 2
        # Day 120 (Aug 30): cumulative sees Day 1 (2) + Day 10 (1) + Day 20 (1) = 4 (2 relief = 0.5);
        # 90d mature window [105..16 preceding] = May 17..Aug 14 sees only Day 20 (1 complaint, 0 relief)
        assert ml_by_id["107"][0] == 4
        assert abs(ml_by_id["107"][1] - 0.5) < 1e-9
        assert ml_by_id["107"][2] == 1
        assert abs(ml_by_id["107"][3] - 0.0) < 1e-9
