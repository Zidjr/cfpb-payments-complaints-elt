"""Reusable, picklable feature transformers for CFPB complaint outcome modeling."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdidn['’]t\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bdoesn['’]t\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdon['’]t\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bcan['’]t\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bcouldn['’]t\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bwouldn['’]t\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bwon['’]t\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bwasn['’]t\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren['’]t\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bisn['’]t\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren['’]t\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bhaven['’]t\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.IGNORECASE), "has not"),
)


def _normalize_contractions(text: str) -> str:
    cleaned = text
    for pattern, replacement in _CONTRACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned

LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "company_response",
        "company_public_response",
        "timely",
        "is_timely",
        "is_monetary_relief",
        "is_non_monetary_relief",
        "is_resolved",
    }
)

NUMERIC_FEATURES: list[str] = [
    "is_zip_masked",
    "routing_delay_hours",
    "received_month",
    "received_dow",
    "received_hour",
    "is_weekend",
    "company_prior_complaints",
    "company_prior_relief_rate",
    "company_prior_90d_complaints",
    "company_prior_90d_relief_rate",
    "product_issue_prior_complaints",
    "product_issue_prior_relief_rate",
]

CATEGORICAL_FEATURES: list[str] = [
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "company",
    "submitted_via",
    "state",
    "zip_prefix",
    "tags",
]


def validate_no_leakage_columns(columns: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError if any post-outcome leakage column appears in the feature list."""
    found = sorted(LEAKAGE_COLUMNS.intersection(columns))
    if found:
        raise ValueError(f"Post-outcome leakage columns forbidden in features: {found}")


def select_text_source(df: pd.DataFrame, min_non_null_ratio: float = 0.05) -> str:
    """Use consumer narratives when available, else structured product/issue taxonomy text."""
    if "complaint_what_happened" in df.columns:
        non_empty = df["complaint_what_happened"].dropna().astype(str).str.strip()
        non_empty = non_empty[non_empty != ""]
        if len(df) > 0 and (len(non_empty) / len(df)) >= min_non_null_ratio:
            return "complaint_what_happened"
    return "structured_issue_taxonomy"


class ComplaintTextExtractor(BaseEstimator, TransformerMixin):
    """Extract a 1D text array for TfidfVectorizer from narratives or taxonomy fields."""

    def __init__(self, text_source: str = "structured_issue_taxonomy") -> None:
        self.text_source = text_source

    def fit(self, X: pd.DataFrame, y: object = None) -> ComplaintTextExtractor:
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.text_source == "complaint_what_happened" and "complaint_what_happened" in X.columns:
            series = X["complaint_what_happened"].fillna("").astype(str)
            return np.array([_normalize_contractions(t) for t in series], dtype=object)
        cols = [c for c in ("issue", "sub_issue") if c in X.columns]
        if not cols:
            return np.full(len(X), "", dtype=object)

        def _clean_text(s: pd.Series) -> pd.Series:
            return s.fillna("").astype(str).replace({"Not specified": "", "None": ""})

        joined = _clean_text(X[cols[0]])
        for col in cols[1:]:
            joined = joined + " " + _clean_text(X[col])
        return np.array([_normalize_contractions(t) for t in joined.str.strip()], dtype=object)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(["text"], dtype=object)


class CategoricalStringNormalizer(BaseEstimator, TransformerMixin):
    """Ensure nominal string features have explicit 'Missing' fills without pandas/numpy skew."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> CategoricalStringNormalizer:
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(X)
        return df.map(lambda v: "Missing" if (v is None or pd.isna(v) or str(v).strip() == "") else str(v).strip())

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        if input_features is None:
            return np.array([], dtype=object)
        return np.asarray(input_features, dtype=object)
