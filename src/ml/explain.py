"""SHAP global/local explainability and top TF-IDF restitution phrase analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse


def _clean_name(raw: str) -> str:
    for prefix in ("num__", "cat__", "txt__"):
        if raw.startswith(prefix):
            return raw[len(prefix) :]
    return raw


def _positive_shap(shap_values, expected_value) -> tuple[np.ndarray, float]:
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[-1], dtype=float)
    else:
        vals = np.asarray(shap_values, dtype=float)
        if vals.ndim == 3:
            vals = vals[:, :, -1]
    if isinstance(expected_value, list | tuple | np.ndarray):
        base = float(np.asarray(expected_value, dtype=float).ravel()[-1])
    else:
        base = float(expected_value)
    return vals, base


def extract_top_phrases(logistic_pipeline, top_n: int = 12) -> dict[str, list[dict[str, float | str]]]:
    """Extract top TF-IDF unigrams/bigrams positively and negatively associated with monetary relief."""
    prep = logistic_pipeline.named_steps["prep"]
    clf = logistic_pipeline.named_steps["clf"]
    feature_names = prep.get_feature_names_out()
    coefs = np.asarray(clf.coef_, dtype=float).ravel()

    text_terms = [
        (name[len("txt__") :], float(coef))
        for name, coef in zip(feature_names, coefs, strict=True)
        if str(name).startswith("txt__")
    ]
    positive_terms = sorted((t for t in text_terms if t[1] > 0.0), key=lambda pair: pair[1], reverse=True)
    negative_terms = sorted((t for t in text_terms if t[1] < 0.0), key=lambda pair: pair[1])
    positive = [{"phrase": p, "weight": round(w, 4)} for p, w in positive_terms[:top_n]]
    negative = [{"phrase": p, "weight": round(w, 4)} for p, w in negative_terms[:top_n]]
    return {"increases_relief": positive, "decreases_relief": negative}


def build_tree_explainer(pipeline):
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return None
    return shap.TreeExplainer(clf)


def compute_local_drivers(
    pipeline,
    row_df: pd.DataFrame,
    top_k: int = 6,
    explainer=None,
) -> list[dict[str, float | str]]:
    """Calculate top-k local SHAP or linear feature contributions for one complaint."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    Xt = prep.transform(row_df.iloc[[0]])
    if sparse.issparse(Xt):
        Xt = Xt.toarray()
    Xt_arr = np.asarray(Xt, dtype=float)
    names = [_clean_name(str(n)) for n in prep.get_feature_names_out()]

    if hasattr(clf, "coef_"):
        vals = Xt_arr[0] * np.asarray(clf.coef_, dtype=float).ravel()
    else:
        active = explainer if explainer is not None else shap.TreeExplainer(clf)
        sv = active.shap_values(Xt_arr)
        sv_2d, _ = _positive_shap(sv, active.expected_value)
        vals = sv_2d[0]

    order = np.argsort(np.abs(vals))[::-1][:top_k]
    return [
        {
            "feature": names[int(i)],
            "shap_value": round(float(vals[int(i)]), 5),
            "direction": "increases_relief" if vals[int(i)] >= 0 else "decreases_relief",
        }
        for i in order
    ]


def generate_explainability_figures(
    tree_pipeline,
    logistic_pipeline,
    X_test: pd.DataFrame,
    output_dir: Path,
    max_rows: int = 2000,
    random_state: int = 42,
) -> dict[str, object]:
    """Generate global SHAP beeswarm and top TF-IDF restitution phrase figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(X_test) > max_rows:
        rng = np.random.default_rng(random_state)
        X_use = X_test.iloc[rng.choice(len(X_test), size=max_rows, replace=False)].reset_index(drop=True)
    else:
        X_use = X_test.reset_index(drop=True)

    prep = tree_pipeline.named_steps["prep"]
    clf = tree_pipeline.named_steps["clf"]
    Xt = prep.transform(X_use)
    if sparse.issparse(Xt):
        Xt = Xt.toarray()
    Xt_arr = np.asarray(Xt, dtype=float)
    names = [_clean_name(str(n)) for n in prep.get_feature_names_out()]

    explainer = shap.TreeExplainer(clf)
    sv_2d, base_val = _positive_shap(explainer.shap_values(Xt_arr), explainer.expected_value)
    explanation = shap.Explanation(
        values=sv_2d,
        base_values=np.full(len(Xt_arr), base_val),
        data=Xt_arr,
        feature_names=names,
    )

    beeswarm_path = output_dir / "shap_beeswarm.png"
    plt.figure(figsize=(10.5, 6.2), dpi=160)
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("Global Restitution Risk Drivers (SHAP Beeswarm, Future Test Set)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(beeswarm_path, bbox_inches="tight", facecolor="white")
    plt.close()

    phrases = extract_top_phrases(logistic_pipeline, top_n=10)
    phrases_path = output_dir / "top_phrases_restitution.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    pos_df = pd.DataFrame(phrases["increases_relief"]).iloc[::-1]
    neg_df = pd.DataFrame(phrases["decreases_relief"]).iloc[::-1]

    axes[0].barh(pos_df["phrase"], pos_df["weight"], color="#1d4ed8")
    axes[0].set_title("Top Phrases Predicting Monetary Relief (+)", fontweight="bold")
    axes[0].set_xlabel("Logistic Regression TF-IDF Coefficient")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(neg_df["phrase"], neg_df["weight"], color="#64748b")
    axes[1].set_title("Top Phrases Predicting Explanation-Only Closure (-)", fontweight="bold")
    axes[1].set_xlabel("Logistic Regression TF-IDF Coefficient")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(phrases_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "shap_beeswarm": str(beeswarm_path),
        "top_phrases_plot": str(phrases_path),
        "top_phrases": phrases,
    }
