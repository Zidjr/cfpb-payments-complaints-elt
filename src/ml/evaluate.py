"""Evaluation metrics and escalation-queue plots for CFPB restitution modeling."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def precision_at_top_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    top_frac: float = 0.10,
) -> float:
    """Precision within the top-ranked `top_frac` slice of complaints (support escalation queue)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size == 0 or not (0.0 < top_frac <= 1.0):
        raise ValueError("y_true must be non-empty and top_frac in (0, 1].")
    k = max(1, int(np.floor(len(yt) * top_frac)))
    top_idx = np.argsort(-yp, kind="mergesort")[:k]
    return float(yt[top_idx].mean())


def capture_rate_at_top_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    top_frac: float = 0.10,
) -> float:
    """Share of all monetary-relief cases caught inside the top `top_frac` priority queue."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    total_pos = int(yt.sum())
    if total_pos == 0:
        return 0.0
    k = max(1, int(np.floor(len(yt) * top_frac)))
    top_idx = np.argsort(-yp, kind="mergesort")[:k]
    return float(yt[top_idx].sum() / total_pos)


def find_f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1s = 2.0 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


def compute_escalation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute ranking, calibration, and Top-10% / Top-20% support-queue escalation metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    base_rate = float(yt.mean())
    p10 = precision_at_top_k(yt, yp, top_frac=0.10)
    c10 = capture_rate_at_top_k(yt, yp, top_frac=0.10)
    p20 = precision_at_top_k(yt, yp, top_frac=0.20)
    c20 = capture_rate_at_top_k(yt, yp, top_frac=0.20)
    preds = (yp >= threshold).astype(int)
    return {
        "base_rate": base_rate,
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "brier_score": float(brier_score_loss(yt, yp)),
        "precision_at_10pct": p10,
        "capture_at_10pct": c10,
        "lift_at_10pct": float(p10 / base_rate) if base_rate > 0 else 0.0,
        "precision_at_20pct": p20,
        "capture_at_20pct": c20,
        "f1": float(f1_score(yt, preds, zero_division=0)),
    }


MODEL_LABELS: dict[str, str] = {
    "historical_rate_baseline": "Historical Rate Baseline",
    "logistic_tfidf": "Logistic Regression + TF-IDF",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
}


def plot_pr_and_escalation_gain(
    y_val: np.ndarray,
    val_probs: dict[str, np.ndarray],
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save side-by-side Precision-Recall (Validation) and Cumulative Gain / Queue Capture (Future Test) plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    palette = {
        "historical_rate_baseline": "#64748b",
        "logistic_tfidf": "#0f766e",
        "lightgbm": "#1d4ed8",
        "xgboost": "#d97706",
    }

    val_prev = float(np.mean(y_val))
    for name, probs in val_probs.items():
        prec, rec, _ = precision_recall_curve(y_val, probs)
        ap = average_precision_score(y_val, probs)
        ls = "--" if name == "historical_rate_baseline" else "-"
        axes[0].plot(rec, prec, color=palette.get(name, "#334155"), linewidth=2.2, linestyle=ls, label=f"{MODEL_LABELS.get(name, name)} (AP={ap:.3f})")

    axes[0].axhline(val_prev, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"Base Rate ({val_prev:.3f})")
    axes[0].set_title("Validation Precision-Recall Curves (Temporal Holdout)", fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 0.85)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.6, frameon=True)

    # Panel 2: Cumulative gain (Escalation Queue Capture on future test set)
    fracs = np.linspace(0.02, 1.0, 50)
    for name, probs in test_probs.items():
        captures = [capture_rate_at_top_k(y_test, probs, top_frac=float(f)) * 100.0 for f in fracs]
        c10 = capture_rate_at_top_k(y_test, probs, top_frac=0.10) * 100.0
        ls = "--" if name == "historical_rate_baseline" else "-"
        axes[1].plot(
            fracs * 100.0,
            captures,
            color=palette.get(name, "#334155"),
            linewidth=2.2,
            linestyle=ls,
            label=f"{MODEL_LABELS.get(name, name)} (Top-10%: {c10:.1f}%)",
        )

    axes[1].plot([0, 100], [0, 100], color="#94a3b8", linestyle=":", linewidth=1.2, label="Random Triage")
    axes[1].axvline(10.0, color="#dc2626", linestyle="-.", linewidth=1.3, alpha=0.8, label="Top-10% Queue Cutoff")
    axes[1].set_title("Future Test Escalation Queue Capture (Cumulative Gain)", fontweight="bold")
    axes[1].set_xlabel("Top-Ranked Complaints Reviewed (%)")
    axes[1].set_ylabel("Monetary Relief Cases Captured (%)")
    axes[1].set_xlim(0.0, 100.0)
    axes[1].set_ylim(0.0, 100.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
