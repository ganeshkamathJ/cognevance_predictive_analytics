"""Leakage-safe preprocessing shared by training and inference."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import ADD_ONS, CHOICES, ENGINEERED, FEATURES, NUMERIC


def prepare_features(frame: pd.DataFrame, *, engineered: bool = False) -> pd.DataFrame:
    """Normalize raw fields and optionally derive two point-in-time features."""
    features = frame.loc[:, list(FEATURES)].copy()
    for name in NUMERIC:
        features[name] = pd.to_numeric(features[name], errors="raise").astype(float)
    for name in CHOICES:
        column = features[name].astype("string")
        features[name] = column.astype(object).where(column.notna(), np.nan)
    zero_missing = features["tenure"].eq(0) & features["TotalCharges"].isna()
    features.loc[zero_missing, "TotalCharges"] = 0.0
    if engineered:
        add_ons = features[list(ADD_ONS)]
        known = add_ons.isin(("No", "Yes", "No internet service")).all(axis=1)
        features["add_on_count"] = add_ons.eq("Yes").sum(axis=1).where(known)
        average = features["TotalCharges"] / features["tenure"].where(features["tenure"].gt(0))
        features["monthly_charge_gap"] = features["MonthlyCharges"] - average
    return features


def build_pipeline(estimator: BaseEstimator, *, engineered: bool = False) -> Pipeline:
    """Fit median/mode imputers, scaling, and one-hot categories inside CV."""
    numeric = [*NUMERIC, *(ENGINEERED if engineered else ())]
    columns = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CHOICES),
            ),
        ]
    )
    return Pipeline(
        [
            ("derive", FunctionTransformer(prepare_features, kw_args={"engineered": engineered})),
            ("preprocess", columns),
            ("model", estimator),
        ]
    )
