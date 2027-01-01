"""Train fixed candidates, validate a probability and threshold policy, and test once."""

import logging

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import logit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    FEATURES,
    METADATA_PATH,
    METRICS,
    MODEL_PATH,
    MODEL_REVISION,
    SEED,
    TARGET,
)
from src.data import describe, load_dataset, source_digest, split_dataset, write_json
from src.evaluate import (
    choose_threshold,
    decision_metrics,
    discrimination_curves,
    make_architecture_figure,
    make_figures,
    reliability,
    score_metrics,
)
from src.predict import calibrated_scores
from src.preprocessing import build_pipeline

logger = logging.getLogger(__name__)


def partitions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate learning inputs from the binary target, omitting the identifier."""
    return frame.loc[:, list(FEATURES)], frame[TARGET].eq("Yes").astype(int)


def select_candidate(
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
) -> tuple[str, Pipeline, list[dict]]:
    """Compare fixed configurations by mean training CV average precision."""
    logistic = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    forest = RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=8,
        max_features="sqrt",
        random_state=SEED,
    )
    candidates = {
        "Prior baseline": build_pipeline(DummyClassifier(strategy="prior")),
        "Logistic regression": build_pipeline(logistic),
        "Logistic regression + engineered": build_pipeline(logistic, engineered=True),
        "Random forest": build_pipeline(forest),
        "Random forest + engineered": build_pipeline(forest, engineered=True),
        "Gradient boosting": build_pipeline(
            GradientBoostingClassifier(
                n_estimators=100,
                max_depth=2,
                min_samples_leaf=12,
                random_state=SEED,
            )
        ),
        "MLP": build_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(24,),
                alpha=0.01,
                max_iter=180,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=12,
                random_state=SEED,
            )
        ),
    }
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, candidate in candidates.items():
        metrics = cross_validate(
            candidate,
            x_fit,
            y_fit,
            cv=cv,
            error_score="raise",
            scoring=("average_precision", "roc_auc", "neg_brier_score", "accuracy"),
        )
        ap = metrics["test_average_precision"]
        row = {
            "model": name,
            "ap_mean": float(ap.mean()),
            "ap_std": float(ap.std()),
            "ap_folds": ap.tolist(),
            "roc_auc_mean": float(metrics["test_roc_auc"].mean()),
            "brier_mean": float(-metrics["test_neg_brier_score"].mean()),
            "accuracy_mean": float(metrics["test_accuracy"].mean()),
        }
        rows.append(row)
        logger.info("%s: CV AP %.4f (+/- %.4f)", name, row["ap_mean"], row["ap_std"])
    winner = max(rows, key=lambda row: row["ap_mean"])["model"]
    return winner, candidates[winner].fit(x_fit, y_fit), rows


def subgroup_results(
    x_test: pd.DataFrame,
    y_test: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> list[dict]:
    """Descriptive error-rate slices, not a fairness certification."""
    rows = []
    for feature in ("gender", "SeniorCitizen"):
        for group in sorted(x_test[feature].unique()):
            mask = x_test[feature].eq(group).to_numpy()
            target, selected_scores = y_test[mask], scores[mask]
            result = decision_metrics(target, selected_scores, threshold)
            rows.append(
                {
                    "feature": feature,
                    "group": str(group),
                    "n": int(mask.sum()),
                    "observed_rate": float(target.mean()),
                    "recall": result["recall"],
                    "false_positive_rate": result["fp"] / (result["fp"] + result["tn"]),
                }
            )
    return rows


def train() -> None:
    """Produce one fitted artifact and aggregate evidence without exporting identities."""
    frame = load_dataset()
    splits = split_dataset(frame)
    x_fit, y_fit = partitions(splits["fit"])
    x_cal, y_cal = partitions(splits["calibration"])
    x_policy, y_policy = partitions(splits["policy"])

    winner, pipeline, cv_rows = select_candidate(x_fit, y_fit)
    raw_cal = pipeline.predict_proba(x_cal)[:, 1]
    sigmoid = LogisticRegression(C=1e6, random_state=SEED).fit(
        logit(np.clip(raw_cal, 1e-6, 1 - 1e-6)).reshape(-1, 1),
        y_cal,
    )
    raw_policy = pipeline.predict_proba(x_policy)[:, 1]
    adjusted_policy = calibrated_scores(raw_policy, sigmoid)
    validation_brier = {
        "raw": float(brier_score_loss(y_policy, raw_policy)),
        "sigmoid": float(brier_score_loss(y_policy, adjusted_policy)),
    }
    # On a tie retain raw scores, which are simpler.
    method = min(validation_brier, key=validation_brier.__getitem__)
    policy_scores = adjusted_policy if method == "sigmoid" else raw_policy
    selected, grid = choose_threshold(y_policy, policy_scores)
    threshold = selected["threshold"]

    # Everything that affects the deployed model is frozen before accessing test labels.
    digest = source_digest()
    metadata = {
        "version": f"telco-{MODEL_REVISION}-{digest[:8]}",
        "model": winner,
        "threshold": threshold,
        "probability_method": method,
        "sklearn_version": sklearn.__version__,
        "source_sha256": digest,
        "features": list(FEATURES),
    }
    model_bundle = {
        "pipeline": pipeline,
        "calibrator": sigmoid if method == "sigmoid" else None,
        "metadata": metadata,
    }
    x_test, y_test = partitions(splits["test"])
    raw_test = pipeline.predict_proba(x_test)[:, 1]
    adjusted_test = calibrated_scores(raw_test, sigmoid)
    calibrator = model_bundle["calibrator"]
    scores = adjusted_test if calibrator is not None else raw_test
    baseline = np.full(len(y_test), float(y_fit.mean()))

    def served_average_precision(estimator, inputs, target) -> float:
        probabilities = calibrated_scores(estimator.predict_proba(inputs)[:, 1], calibrator)
        return float(average_precision_score(target, probabilities))

    importance = permutation_importance(
        pipeline,
        x_test,
        y_test,
        scoring=served_average_precision,
        n_repeats=8,
        random_state=SEED,
    )
    ordered = np.argsort(-importance.importances_mean, kind="stable")
    seen = x_fit.drop_duplicates().assign(in_fit=True)
    profile_overlap = x_test.merge(seen, how="left", on=list(FEATURES))["in_fit"].notna().sum()
    metrics = {
        "model": metadata,
        "experiment": "expanded",
        "seed": SEED,
        "cv": cv_rows,
        "splits": {
            k: {"n": len(v), "churned": int(v[TARGET].eq("Yes").sum())} for k, v in splits.items()
        },
        "policy": {"brier": validation_brier, "selected": selected, "grid": grid},
        "test": {
            "scores": score_metrics(y_test, scores),
            "baseline": score_metrics(y_test, baseline),
            "brier_by_method": {
                "raw": float(brier_score_loss(y_test, raw_test)),
                "sigmoid": float(brier_score_loss(y_test, adjusted_test)),
            },
            "decisions": decision_metrics(y_test, scores, threshold),
            "default_decisions": decision_metrics(y_test, scores, 0.5),
            "curves": discrimination_curves(y_test, scores),
            "reliability": {
                "raw": reliability(y_test, raw_test),
                "sigmoid": reliability(y_test, adjusted_test),
            },
            "importance": [
                {
                    "feature": FEATURES[i],
                    "mean": float(importance.importances_mean[i]),
                    "std": float(importance.importances_std[i]),
                }
                for i in ordered
            ],
            "subgroups": subgroup_results(x_test, y_test, scores, threshold),
            "profiles_also_in_fit": int(profile_overlap),
        },
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, MODEL_PATH, compress=3)
    write_json(METADATA_PATH, metadata)
    write_json(METRICS / "evaluation.json", metrics)
    write_json(METRICS / "eda_fit.json", describe(splits["fit"]))
    write_json(METRICS / "eda_full.json", describe(frame))
    make_figures(splits["fit"], metrics)
    make_architecture_figure()
    logger.info("Frozen model: %s; probability=%s, threshold=%.2f", winner, method, threshold)
    logger.info("Held-out metrics: %s", metrics["test"]["scores"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train()
