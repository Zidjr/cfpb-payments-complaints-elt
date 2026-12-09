"""Strict chronological training pipeline predicting monetary relief on CFPB complaints."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.ml.evaluate import (
    compute_escalation_metrics,
    find_f1_optimal_threshold,
    plot_pr_and_escalation_gain,
)
from src.ml.explain import generate_explainability_figures
from src.ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    CategoricalStringNormalizer,
    ComplaintTextExtractor,
    select_text_source,
    validate_no_leakage_columns,
)
from src.ml.features import (
    LEAKAGE_COLUMNS as LEAKAGE_COLUMNS,
)

logger = logging.getLogger(__name__)

_TFIDF_STOP_WORDS: list[str] = sorted(
    (set(ENGLISH_STOP_WORDS) | {"did", "does"}) - {"not", "no", "cannot", "never"}
)


def chronological_split(
    df: pd.DataFrame,
    train_end: str = "2025-06-30",
    val_end: str = "2025-09-30",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split complaint dataframe strictly by received date with zero temporal overlap."""
    train_cutoff = pd.Timestamp(train_end)
    val_cutoff = pd.Timestamp(val_end)
    if train_cutoff >= val_cutoff:
        raise ValueError(f"train_end ({train_end}) must be strictly earlier than val_end ({val_end}).")

    work = df.copy()
    dt = pd.to_datetime(work["date_received"], utc=False)
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(None)
    work["date_received"] = dt

    train_end_exclusive = train_cutoff + pd.Timedelta(days=1)
    val_end_exclusive = val_cutoff + pd.Timedelta(days=1)

    train_df = work.loc[work["date_received"] < train_end_exclusive].reset_index(drop=True)
    val_df = work.loc[
        (work["date_received"] >= train_end_exclusive) & (work["date_received"] < val_end_exclusive)
    ].reset_index(drop=True)
    test_df = work.loc[work["date_received"] >= val_end_exclusive].reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Chronological split produced an empty partition: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}."
        )
    if not (train_df["date_received"].max() < val_df["date_received"].min()):
        raise RuntimeError("Temporal overlap detected between train and validation splits.")
    if not (val_df["date_received"].max() < test_df["date_received"].min()):
        raise RuntimeError("Temporal overlap detected between validation and test splits.")

    return train_df, val_df, test_df


def compute_backward_looking_rates(
    df: pd.DataFrame,
    group_col: str = "company",
    target_col: str = "is_monetary_relief",
) -> pd.DataFrame:
    """Reference Python implementation of strictly prior-day lagged historical relief rates."""
    work = df.copy()
    work["_day"] = pd.to_datetime(work["date_received"]).dt.normalize()
    daily = (
        work.groupby([group_col, "_day"], as_index=False)[target_col]
        .agg(day_cnt="count", day_pos="sum")
        .sort_values([group_col, "_day"])
    )
    daily["prior_complaints"] = (
        daily.groupby(group_col)["day_cnt"].cumsum() - daily["day_cnt"]
    ).astype(int)
    daily["prior_pos"] = (daily.groupby(group_col)["day_pos"].cumsum() - daily["day_pos"]).astype(float)
    daily["prior_relief_rate"] = np.where(
        daily["prior_complaints"] > 0,
        daily["prior_pos"] / daily["prior_complaints"],
        np.nan,
    )
    merged = work[[group_col, "_day"]].merge(
        daily[[group_col, "_day", "prior_complaints", "prior_relief_rate"]],
        on=[group_col, "_day"],
        how="left",
    )
    return merged[["prior_complaints", "prior_relief_rate"]]


def build_logistic_pipeline(text_source: str = "structured_issue_taxonomy") -> Pipeline:
    """Build leakage-safe LogisticRegression pipeline combining tabular + TF-IDF bigram signals."""
    validate_no_leakage_columns(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("norm", CategoricalStringNormalizer()),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
        ]
    )
    txt_pipe = Pipeline(
        [
            ("extract", ComplaintTextExtractor(text_source=text_source)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=3000,
                    sublinear_tf=True,
                    stop_words=_TFIDF_STOP_WORDS,
                ),
            ),
        ]
    )

    text_input_cols = ["complaint_what_happened"] if text_source == "complaint_what_happened" else [
        "issue",
        "sub_issue",
    ]

    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("txt", txt_pipe, text_input_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("prep", prep),
            ("clf", LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, random_state=42)),
        ]
    )


def _build_tree_preprocessor(text_source: str, svd_components: int = 20) -> ColumnTransformer:
    validate_no_leakage_columns(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline(
        [
            ("norm", CategoricalStringNormalizer()),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=25)),
        ]
    )
    txt_pipe = Pipeline(
        [
            ("extract", ComplaintTextExtractor(text_source=text_source)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_features=2000,
                    sublinear_tf=True,
                    stop_words=_TFIDF_STOP_WORDS,
                ),
            ),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=42)),
        ]
    )
    text_input_cols = ["complaint_what_happened"] if text_source == "complaint_what_happened" else [
        "issue",
        "sub_issue",
    ]
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("txt", txt_pipe, text_input_cols),
        ],
        remainder="drop",
    )


def _predict_historical_baseline(df: pd.DataFrame, fallback_rate: float) -> np.ndarray:
    """Heuristic fallback: lagged company relief rate, then product-issue rate, then train base rate."""
    comp_rate = pd.to_numeric(df["company_prior_relief_rate"], errors="coerce")
    pi_rate = pd.to_numeric(df["product_issue_prior_relief_rate"], errors="coerce")
    preds = comp_rate.fillna(pi_rate).fillna(fallback_rate).to_numpy(dtype=float)
    return np.clip(preds, 1e-4, 1.0 - 1e-4)


def run_training(
    db_path: Path = Path("data/warehouse/cfpb.duckdb"),
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    train_end: str = "2025-06-30",
    val_end: str = "2025-09-30",
) -> dict[str, object]:
    """Train, benchmark, explain, and export restitution models from the gold ML mart."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute("SELECT * FROM gold.mart_ml_complaint_features").df()

    logger.info("Loaded %d resolved complaints from %s", len(df), db_path)
    train_df, val_df, test_df = chronological_split(df, train_end=train_end, val_end=val_end)
    text_source = select_text_source(train_df)
    logger.info(
        "Temporal split: train=%d (%s..%s), val=%d (%s..%s), test=%d (%s..%s) | text_source=%s",
        len(train_df),
        train_df["date_received"].min().date(),
        train_df["date_received"].max().date(),
        len(val_df),
        val_df["date_received"].min().date(),
        val_df["date_received"].max().date(),
        len(test_df),
        test_df["date_received"].min().date(),
        test_df["date_received"].max().date(),
        text_source,
    )

    y_train = train_df["is_monetary_relief"].to_numpy(dtype=int)
    y_val = val_df["is_monetary_relief"].to_numpy(dtype=int)
    y_test = test_df["is_monetary_relief"].to_numpy(dtype=int)
    train_base_rate = float(y_train.mean())

    # Build candidate models (keep GBDT log-loss naturally calibrated on 300k+ rows)
    logistic_pipe = build_logistic_pipeline(text_source=text_source)
    lgbm_pipe = Pipeline(
        [
            ("prep", _build_tree_preprocessor(text_source=text_source, svd_components=20)),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=320,
                    learning_rate=0.04,
                    num_leaves=31,
                    min_child_samples=40,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=-1,
                ),
            ),
        ]
    )
    xgb_pipe = Pipeline(
        [
            ("prep", _build_tree_preprocessor(text_source=text_source, svd_components=20)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.04,
                    max_depth=5,
                    min_child_weight=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    models = {
        "logistic_tfidf": logistic_pipe,
        "lightgbm": lgbm_pipe,
        "xgboost": xgb_pipe,
    }

    val_probs: dict[str, np.ndarray] = {
        "historical_rate_baseline": _predict_historical_baseline(val_df, train_base_rate)
    }
    test_probs: dict[str, np.ndarray] = {
        "historical_rate_baseline": _predict_historical_baseline(test_df, train_base_rate)
    }
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        logger.info("Fitting %s on chronological training window...", name)
        pipe.fit(train_df, y_train)
        fitted_models[name] = pipe
        val_probs[name] = pipe.predict_proba(val_df)[:, 1]
        test_probs[name] = pipe.predict_proba(test_df)[:, 1]

    val_comparison: list[dict[str, object]] = []
    thresholds: dict[str, float] = {}
    for name, vp in val_probs.items():
        t_opt, _ = find_f1_optimal_threshold(y_val, vp)
        thresholds[name] = t_opt
        m = compute_escalation_metrics(y_val, vp, threshold=t_opt)
        val_comparison.append({"model": name, "val_f1_threshold": t_opt, **m})

    val_comparison.sort(key=lambda r: float(r["pr_auc"]), reverse=True)
    champion_name = next(r["model"] for r in val_comparison if r["model"] != "historical_rate_baseline")
    logger.info("Champion selected on validation PR-AUC: %s", champion_name)

    test_results = {
        name: compute_escalation_metrics(y_test, tp, threshold=thresholds[name])
        for name, tp in test_probs.items()
    }

    # Plots & SHAP explainability
    pr_gain_path = plot_pr_and_escalation_gain(
        y_val=y_val,
        val_probs=val_probs,
        y_test=y_test,
        test_probs=test_probs,
        output_path=figures_dir / "pr_and_escalation_gain.png",
    )
    tree_for_shap = fitted_models["lightgbm"] if champion_name == "logistic_tfidf" else fitted_models[str(champion_name)]
    explain_out = generate_explainability_figures(
        tree_pipeline=tree_for_shap,
        logistic_pipeline=fitted_models["logistic_tfidf"],
        X_test=test_df,
        output_dir=figures_dir,
    )

    # Compute top-10% score cutoff on validation for operational escalation tiering
    champ_val_probs = val_probs[str(champion_name)]
    top10_cutoff = float(np.quantile(champ_val_probs, 0.90))
    top25_cutoff = float(np.quantile(champ_val_probs, 0.75))

    bundle = {
        "champion_model": champion_name,
        "pipeline": fitted_models[str(champion_name)],
        "logistic_pipeline": fitted_models["logistic_tfidf"],
        "text_source": text_source,
        "train_base_rate": train_base_rate,
        "f1_threshold": thresholds[str(champion_name)],
        "top10_cutoff": top10_cutoff,
        "top25_cutoff": top25_cutoff,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    bundle_path = artifacts_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    metrics_payload = {
        "split": {
            "total_resolved_complaints": int(len(df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_range": [str(train_df["date_received"].min().date()), str(train_df["date_received"].max().date())],
            "val_range": [str(val_df["date_received"].min().date()), str(val_df["date_received"].max().date())],
            "test_range": [str(test_df["date_received"].min().date()), str(test_df["date_received"].max().date())],
            "train_base_rate": train_base_rate,
            "val_base_rate": float(y_val.mean()),
            "test_base_rate": float(y_test.mean()),
            "text_source": text_source,
        },
        "champion_model": champion_name,
        "escalation_cutoffs_val": {
            "f1_optimal": thresholds[str(champion_name)],
            "top10_queue_cutoff": top10_cutoff,
            "top25_queue_cutoff": top25_cutoff,
        },
        "validation_comparison": val_comparison,
        "held_out_future_test": test_results,
        "top_phrases": explain_out["top_phrases"],
        "figures": {
            "pr_and_escalation_gain": str(pr_gain_path),
            "shap_beeswarm": explain_out["shap_beeswarm"],
            "top_phrases_plot": explain_out["top_phrases_plot"],
        },
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved model bundle to %s and metrics to %s", bundle_path, reports_dir / "metrics.json")
    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_training()
    print(json.dumps(out["held_out_future_test"], indent=2))
