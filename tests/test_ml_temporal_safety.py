from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.evaluate import capture_rate_at_top_k, precision_at_top_k
from src.ml.train import (
    LEAKAGE_COLUMNS,
    build_logistic_pipeline,
    chronological_split,
    compute_backward_looking_rates,
    select_text_source,
    validate_no_leakage_columns,
)


def _synthetic_feature_frame(include_narratives: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-15", "2025-11-15", periods=240)
    products = rng.choice(
        [
            "Money transfer, virtual currency, or money service",
            "Credit card",
            "Checking or savings account",
        ],
        size=len(dates),
    )
    issues = rng.choice(
        [
            "Fraud or scam",
            "Unauthorized transactions or other transaction problem",
            "Problem with a purchase shown on your statement",
            "Managing an account",
        ],
        size=len(dates),
    )
    sub_issues = rng.choice(["Deposits and withdrawals", "Card disputed", "Unknown"], size=len(dates))
    sub_products = rng.choice(
        ["Mobile or digital wallet", "General-purpose credit card", "Checking account"],
        size=len(dates),
    )
    companies = rng.choice(["BANK A", "WALLET B", "CARD C"], size=len(dates))
    channels = rng.choice(["Web", "Phone", "Referral"], size=len(dates))
    states = rng.choice(["CA", "NY", "TX", "FL"], size=len(dates))
    zip_prefixes = rng.choice(["902", "100", "750", "331"], size=len(dates))
    y = (
        (issues == "Problem with a purchase shown on your statement").astype(int)
        | (rng.random(len(dates)) < 0.15)
    ).astype(int)

    narratives = None
    if include_narratives:
        narratives = np.where(
            y == 1,
            "Unauthorized duplicate charge on statement requesting refund",
            "General inquiry about monthly statement timing and policy",
        )

    df = pd.DataFrame(
        {
            "complaint_id": [str(10000 + i) for i in range(len(dates))],
            "date_received": dates,
            "product": products,
            "sub_product": sub_products,
            "issue": issues,
            "sub_issue": sub_issues,
            "company": companies,
            "submitted_via": channels,
            "state": states,
            "zip_prefix": zip_prefixes,
            "tags": rng.choice(["None", "Older American", "Servicemember"], size=len(dates)),
            "is_zip_masked": rng.choice([0, 1], size=len(dates)),
            "routing_delay_hours": rng.integers(0, 96, size=len(dates)),
            "received_month": dates.month,
            "received_dow": dates.dayofweek,
            "received_hour": dates.hour,
            "is_weekend": (dates.dayofweek >= 5).astype(int),
            "complaint_what_happened": narratives if include_narratives else [None] * len(dates),
            "company_prior_complaints": rng.integers(0, 500, size=len(dates)),
            "company_prior_relief_rate": rng.uniform(0.05, 0.35, size=len(dates)),
            "company_prior_90d_complaints": rng.integers(0, 120, size=len(dates)),
            "company_prior_90d_relief_rate": rng.uniform(0.05, 0.35, size=len(dates)),
            "product_issue_prior_complaints": rng.integers(0, 800, size=len(dates)),
            "product_issue_prior_relief_rate": rng.uniform(0.05, 0.40, size=len(dates)),
            "is_monetary_relief": y,
        }
    )
    return df


def test_chronological_split_enforces_strict_non_overlapping_order() -> None:
    df = _synthetic_feature_frame()
    train_df, val_df, test_df = chronological_split(
        df,
        train_end="2025-06-30",
        val_end="2025-09-30",
    )

    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    assert train_df["date_received"].max() < val_df["date_received"].min()
    assert val_df["date_received"].max() < test_df["date_received"].min()
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_chronological_split_rejects_inverted_or_empty_boundaries() -> None:
    df = _synthetic_feature_frame()
    with pytest.raises(ValueError, match="train_end"):
        chronological_split(df, train_end="2025-10-01", val_end="2025-09-01")

    with pytest.raises(ValueError, match="empty"):
        chronological_split(df, train_end="2026-01-01", val_end="2026-06-01")


def test_validate_no_leakage_columns_blocks_post_outcome_fields() -> None:
    for forbidden in ("company_response", "company_public_response", "timely", "is_monetary_relief"):
        assert forbidden in LEAKAGE_COLUMNS
        with pytest.raises(ValueError, match="leakage"):
            validate_no_leakage_columns(["product", "issue", forbidden])

    validate_no_leakage_columns(["product", "issue", "routing_delay_hours", "company_prior_relief_rate"])


def test_backward_looking_rates_never_leak_future_or_same_day_outcomes() -> None:
    base = pd.DataFrame(
        {
            "complaint_id": ["1", "2", "3", "4"],
            "company": ["ACME", "ACME", "ACME", "ACME"],
            "date_received": pd.to_datetime(
                ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"]
            ),
            "is_monetary_relief": [1, 0, 1, 0],
        }
    )
    future_flipped = base.copy()
    future_flipped.loc[future_flipped["date_received"] == "2025-01-03", "is_monetary_relief"] = 1
    future_flipped.loc[future_flipped["complaint_id"] == "2", "is_monetary_relief"] = 1

    r1 = compute_backward_looking_rates(base, group_col="company")
    r2 = compute_backward_looking_rates(future_flipped, group_col="company")

    # Day 1 has no prior history (NaN rate, 0 prior complaints) even with another row on Day 1
    assert r1.loc[0, "prior_complaints"] == 0
    assert pd.isna(r1.loc[0, "prior_relief_rate"])
    assert r1.loc[1, "prior_complaints"] == 0
    assert pd.isna(r1.loc[1, "prior_relief_rate"])

    # Day 2 sees only Day 1 (2 rows, 1 relief = 0.5) and stays unaffected when Day 3 flips
    assert r1.loc[2, "prior_complaints"] == 2
    assert r1.loc[2, "prior_relief_rate"] == pytest.approx(0.5)

    # Flipping Day 3 alone must leave Day 1 and Day 2 unchanged
    only_day3_flipped = base.copy()
    only_day3_flipped.loc[3, "is_monetary_relief"] = 1
    r3 = compute_backward_looking_rates(only_day3_flipped, group_col="company")
    pd.testing.assert_series_equal(r1.loc[:2, "prior_relief_rate"], r3.loc[:2, "prior_relief_rate"])
    assert r2.loc[2, "prior_relief_rate"] == pytest.approx(1.0)


def test_precision_and_capture_at_top_k_exact_math() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    # Top 10% = 2 rows; place the highest probabilities on indices 0 and 1 (both positives)
    y_prob = np.linspace(0.01, 0.99, num=20)
    y_prob[0] = 0.995
    y_prob[1] = 0.994

    assert precision_at_top_k(y_true, y_prob, top_frac=0.10) == pytest.approx(1.0)
    assert capture_rate_at_top_k(y_true, y_prob, top_frac=0.10) == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize("with_narratives", [False, True])
def test_logistic_pipeline_handles_structured_and_narrative_modes(with_narratives: bool) -> None:
    df = _synthetic_feature_frame(include_narratives=with_narratives)
    train_df, val_df, _ = chronological_split(df, train_end="2025-06-30", val_end="2025-09-30")

    text_source = select_text_source(train_df)
    if with_narratives:
        assert text_source == "complaint_what_happened"
    else:
        assert text_source == "structured_issue_taxonomy"

    pipe = build_logistic_pipeline(text_source=text_source)
    pipe.fit(train_df, train_df["is_monetary_relief"])
    probs = pipe.predict_proba(val_df)[:, 1]
    feature_names = pipe.named_steps["prep"].get_feature_names_out()

    assert len(feature_names) > 0
    assert probs.shape == (len(val_df),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_complaint_text_extractor_expands_contractions_cleanly() -> None:
    from src.ml.features import ComplaintTextExtractor

    frame = pd.DataFrame(
        {
            "issue": ["Closing an account", "Problem with a credit card"],
            "sub_issue": ["Account didn't receive terms advertised", "Can't contact company"],
        }
    )
    extractor = ComplaintTextExtractor(text_source="structured_issue_taxonomy")
    texts = extractor.transform(frame)
    assert "didn't" not in texts[0].lower()
    assert "didn" not in texts[0].lower()
    assert "did not" in texts[0].lower()
    assert "cannot" in texts[1].lower()


def test_tfidf_preserves_negation_bigrams_and_explain_returns_drivers() -> None:
    from src.ml.explain import compute_local_drivers, extract_top_phrases

    df = _synthetic_feature_frame(include_narratives=False)
    df.loc[:40, "sub_issue"] = "Account didn't receive terms advertised"
    df.loc[:40, "is_monetary_relief"] = 1
    train_df, val_df, _ = chronological_split(df, train_end="2025-06-30", val_end="2025-09-30")

    pipe = build_logistic_pipeline(text_source="structured_issue_taxonomy")
    pipe.fit(train_df, train_df["is_monetary_relief"])
    vocab = set(pipe.named_steps["prep"].named_transformers_["txt"].named_steps["tfidf"].get_feature_names_out())

    assert "not receive" in vocab
    assert "account did" not in vocab

    phrases = extract_top_phrases(pipe, top_n=5)
    assert all(p["weight"] > 0 for p in phrases["increases_relief"])
    assert all(p["weight"] < 0 for p in phrases["decreases_relief"])

    drivers = compute_local_drivers(pipe, val_df.iloc[[0]], top_k=5)
    assert len(drivers) == 5
    assert all("feature" in d and "shap_value" in d for d in drivers)
