"""Metrics, threshold policies, and reproducible evaluation figures."""

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES, FN_COST
from src.data import observed_by

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

NAVY = "#173552"
TEAL = "#287c76"
SLATE = "#586981"
THRESHOLDS = tuple(round(step / 100, 2) for step in range(5, 100, 5))


def make_architecture_figure() -> None:
    """Draw the actual offline training and local serving flows."""
    fig, ax = plt.subplots(figsize=(11, 3.63))
    ax.set(position=[0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    nodes = {
        "data": (
            0,
            0,
            "Pinned IBM CSV",
            "Verify checksum and schema\nInspect fit-only distributions",
        ),
        "split": (
            1,
            0,
            "Stratified split",
            "Fit / calibration / policy / test\nFixed seed and disjoint IDs",
        ),
        "fit": (2, 0, "Fit and compare", "Fold-local preprocessing\nFive-fold AP selects model"),
        "freeze": (
            3,
            0,
            "Freeze policy",
            "Separate validation subsets\nPick score method and cutoff",
        ),
        "deliver": (
            0,
            1,
            "Submission",
            "Evaluation figures and tables\nPDF report and editable slides",
        ),
        "evaluate": (
            1,
            1,
            "Held-out evaluation",
            "Ranking, Brier and cutoff errors\nPermutation importance",
        ),
        "bundle": (
            3,
            1,
            "Versioned joblib bundle",
            "Fitted pipeline + score method\nThreshold and model metadata",
        ),
        "views": (
            1,
            2,
            "Streamlit analytics",
            "Historical labels and cohort risk\nFrozen evaluation views",
        ),
        "interfaces": (
            2,
            2,
            "FastAPI and Streamlit",
            "Single and batch scoring\nJSON or dashboard / CSV",
        ),
        "score": (
            3,
            2,
            "Shared inference",
            "Validate and score features\nProbability plus review flag",
        ),
    }

    def center(column, row):
        return 0.127 + 0.248 * column, 0.825 - 0.325 * row

    half_w, half_h = 0.109, 0.115
    for column, row, title, details in nodes.values():
        x, y = center(column, row)
        ax.add_patch(
            FancyBboxPatch(
                (x - half_w, y - half_h),
                2 * half_w,
                2 * half_h,
                boxstyle="round,pad=0.003,rounding_size=0.01",
                facecolor="#f1f5f9" if row < 2 else "#eaf4f2",
                edgecolor="#b8c6d5",
                linewidth=0.9,
            )
        )
        ax.text(
            x,
            y + 0.046,
            title,
            ha="center",
            va="center",
            color=NAVY,
            fontsize=12.5,
            fontweight="bold",
        )
        ax.text(x, y - 0.035, details, ha="center", va="center", color=SLATE, fontsize=9.5)

    for src, dst in (
        ("data", "split"),
        ("split", "fit"),
        ("fit", "freeze"),
        ("freeze", "bundle"),
        ("split", "evaluate"),
        ("bundle", "evaluate"),
        ("evaluate", "deliver"),
        ("bundle", "score"),
        ("score", "interfaces"),
        ("evaluate", "views"),
        ("interfaces", "views"),
    ):
        a, b = (center(*nodes[key][:2]) for key in (src, dst))
        if a[0] == b[0]:
            start, end = (a[0], a[1] - half_h), (b[0], b[1] + half_h)
        else:
            direction = 1 if a[0] < b[0] else -1
            start, end = (a[0] + direction * half_w, a[1]), (b[0] - direction * half_w, b[1])
        ax.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.3}
        )
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "architecture.png", dpi=180, facecolor="white")
    plt.close(fig)


def decision_metrics(y: pd.Series | np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Count policy outcomes using the same tie convention as inference."""
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    return {
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "flagged_share": (tp + fp) / len(y),
        "illustrative_cost": FN_COST * fn + fp,
    }


def choose_threshold(y: pd.Series | np.ndarray, scores: np.ndarray) -> tuple[dict, list[dict]]:
    """Minimize an illustrative FN:FP cost on validation; prefer fewer flags on ties."""
    grid = [decision_metrics(y, scores, t) for t in THRESHOLDS]
    return min(grid, key=lambda row: (row["illustrative_cost"], -row["threshold"])), grid


def score_metrics(y: pd.Series, scores: np.ndarray) -> dict:
    """Measure ranking and probability quality independently of a decision cutoff."""
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
    }


def reliability(y: pd.Series, scores: np.ndarray) -> list[dict]:
    """Return nonempty equal-width reliability bins with their support."""
    actual, predicted = calibration_curve(y, scores, n_bins=10, strategy="uniform")
    indices = np.searchsorted(np.linspace(0, 1, 11)[1:-1], scores)
    counts = np.bincount(indices, minlength=10)
    return [
        {"mean_probability": float(p), "observed_rate": float(a), "n": int(n)}
        for p, a, n in zip(predicted, actual, counts[counts > 0], strict=True)
    ]


def discrimination_curves(y: pd.Series, scores: np.ndarray) -> dict:
    """Get chart coordinates without storing row-level holdout predictions."""
    precision, recall, _ = precision_recall_curve(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    return {
        "pr": {"recall": recall.tolist(), "precision": precision.tolist()},
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def make_figures(frame: pd.DataFrame, metrics: dict) -> None:
    """Generate figures for reports from observed data and frozen evaluations."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
        }
    )

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(FIGURES / f"{filename}.png", dpi=165, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1))
    segment = observed_by(frame, "Contract")
    axes[0].bar(segment["Contract"], segment["churn_rate"], color=NAVY)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(ylabel="Observed churn", title="Contract type")
    axes[1].hist(
        [frame.loc[frame["Churn"].eq(label), "tenure"] for label in ("No", "Yes")],
        bins=np.arange(0, 79, 6),
        density=True,
        histtype="step",
        color=[SLATE, TEAL],
        linewidth=2,
        label=["Did not churn", "Churned"],
    )
    axes[1].set(xlabel="Tenure (months)", ylabel="Density within label", title="Tenure by label")
    axes[1].legend(frameon=False)
    save(fig, "eda")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35))
    curve = metrics["test"]["curves"]["pr"]
    axes[0].plot(curve["recall"], curve["precision"], color=NAVY, label="Selected model")
    axes[0].axhline(
        metrics["test"]["baseline"]["average_precision"],
        color=SLATE,
        ls="--",
        label="Prevalence baseline",
    )
    axes[0].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Held-out precision–recall",
        xlim=(0, 1),
        ylim=(0, 1.04),
    )
    axes[0].legend(frameon=False)
    axes[1].plot([0, 1], [0, 1], "--", color=SLATE, label="Ideal reference")
    for key, color, label in [("raw", NAVY, "Raw"), ("sigmoid", TEAL, "Sigmoid")]:
        rows = pd.DataFrame(metrics["test"]["reliability"][key])
        axes[1].plot(
            rows["mean_probability"],
            rows["observed_rate"],
            "o-",
            color=color,
            label=label,
            markersize=4,
        )
    axes[1].set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        title="Held-out reliability",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[1].legend(frameon=False)
    save(fig, "evaluation")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35))
    grid = pd.DataFrame(metrics["policy"]["grid"])
    axes[0].plot(grid["threshold"], grid["fp"], color=NAVY, label="False positives")
    axes[0].plot(grid["threshold"], grid["fn"], color=TEAL, label="False negatives")
    axes[0].axvline(metrics["policy"]["selected"]["threshold"], ls="--", color=SLATE)
    axes[0].set(xlabel="Decision threshold", ylabel="Customers", title="Policy validation")
    axes[0].legend(frameon=False)
    rows = pd.DataFrame(metrics["test"]["importance"][:8]).iloc[::-1]
    axes[1].barh(rows["feature"], rows["mean"], xerr=rows["std"], color=NAVY, alpha=0.9)
    axes[1].axvline(0, linewidth=0.8, color=SLATE)
    axes[1].set(xlabel="Average precision drop", title="Held-out permutation importance")
    save(fig, "policy_importance")
