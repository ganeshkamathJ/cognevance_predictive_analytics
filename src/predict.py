"""Validated inputs and a single inference path for the API and dashboard."""

import csv
import io
import pickle
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src.config import FEATURES, MAX_BATCH, MODEL_PATH, NUMERIC, NUMERIC_LIMITS

Category = Annotated[str, Field(min_length=1, max_length=64, strict=True)]
Monthly = Annotated[float, Field(ge=0, le=NUMERIC_LIMITS["MonthlyCharges"], strict=True)]
Total = Annotated[float, Field(ge=0, le=NUMERIC_LIMITS["TotalCharges"], strict=True)]
Months = Annotated[int, Field(ge=0, le=NUMERIC_LIMITS["tenure"], strict=True)]
Binary = Annotated[int, Field(ge=0, le=1, strict=True)]

EXAMPLE_CUSTOMER = {
    "tenure": 8,
    "MonthlyCharges": 79.85,
    "TotalCharges": 643.35,
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


class Customer(BaseModel):
    """Required keys; explicit nulls allow the same imputation as training."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={"examples": [EXAMPLE_CUSTOMER]},
    )
    tenure: Months | None = Field(description="Completed months at the scoring snapshot.")
    MonthlyCharges: Monthly | None
    TotalCharges: Total | None
    gender: Category | None
    SeniorCitizen: Binary | None = Field(description="0 = no, 1 = yes.")
    Partner: Category | None
    Dependents: Category | None
    PhoneService: Category | None
    MultipleLines: Category | None
    InternetService: Category | None
    OnlineSecurity: Category | None
    OnlineBackup: Category | None
    DeviceProtection: Category | None
    TechSupport: Category | None
    StreamingTV: Category | None
    StreamingMovies: Category | None
    Contract: Category | None
    PaperlessBilling: Category | None
    PaymentMethod: Category | None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    flagged: bool
    threshold: float = Field(ge=0, le=1)
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class ArtifactError(RuntimeError):
    """A local model cannot be safely used by this service."""


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load only a trusted local joblib artifact saved by this project's training."""
    try:
        bundle = joblib.load(path)
        metadata = bundle["metadata"]
        if metadata["sklearn_version"] != sklearn.__version__:
            raise ArtifactError("scikit-learn version mismatch. Install pinned dependencies.")
        if metadata["features"] != list(FEATURES):
            raise ArtifactError("Model input schema mismatch. Retrain the model.")
        if not (
            hasattr(bundle["pipeline"], "predict_proba")
            and 0 < metadata["threshold"] < 1
            and isinstance(metadata["version"], str)
            and (
                (metadata["probability_method"] == "raw" and bundle["calibrator"] is None)
                or (
                    metadata["probability_method"] == "sigmoid"
                    and hasattr(bundle["calibrator"], "predict_proba")
                )
            )
        ):
            raise ArtifactError("Invalid model bundle. Retrain the model.")
    except FileNotFoundError as exc:
        raise ArtifactError("Model not found. Run python -m src.train.") from exc
    except (
        OSError,
        pickle.PickleError,
        EOFError,
        ValueError,
        ImportError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
    ) as exc:
        raise ArtifactError(
            "Could not read the model. Rebuild it with python -m src.train."
        ) from exc
    return bundle


def calibrated_scores(raw: np.ndarray, calibrator: LogisticRegression | None) -> np.ndarray:
    """Apply the validation-fitted sigmoid to clipped probability logits."""
    if calibrator is None:
        return raw
    logits = logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def score_frame(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Score rows already validated by the source loader or Customer schema."""
    raw = bundle["pipeline"].predict_proba(frame.loc[:, list(FEATURES)])[:, 1]
    return calibrated_scores(raw, bundle["calibrator"])


def predict_customers(bundle: dict, customers: list[Customer]) -> list[Prediction]:
    """Use precisely the same path and order for a single request or a batch."""
    features = pd.DataFrame([customer.model_dump() for customer in customers])
    # Keep nominal integer categories consistent when other rows contain null.
    features["SeniorCitizen"] = features["SeniorCitizen"].astype("Int64")
    scores = score_frame(bundle, features)
    metadata = bundle["metadata"]
    return [
        Prediction(
            churn_probability=float(score),
            flagged=bool(score >= metadata["threshold"]),
            threshold=metadata["threshold"],
            model_version=metadata["version"],
        )
        for score in scores
    ]


def read_batch(payload: bytes) -> list[Customer]:
    """Accept a strict UTF-8 CSV schema, reporting a row/field on invalid input."""
    if len(payload) > 2_000_000:
        raise ValueError("CSV exceeds the 2 MB limit.")
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(FEATURES) or set(headers) != set(FEATURES):
            raise ValueError("CSV must have exactly the template columns, with no IDs or labels.")
        customers = []
        for row in reader:
            if len(customers) == MAX_BATCH:
                raise ValueError(f"CSV may contain at most {MAX_BATCH:,} customers.")
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV line {line} has the wrong number of fields.")
            clean = {name: value.strip() or None for name, value in row.items()}
            for name in (*NUMERIC, "SeniorCitizen"):
                if clean[name] is not None:
                    try:
                        cast = int if name in ("tenure", "SeniorCitizen") else float
                        clean[name] = cast(clean[name])
                    except ValueError as exc:
                        raise ValueError(f"CSV line {line}, {name}: invalid number.") from exc
            try:
                customers.append(Customer.model_validate(clean))
            except ValidationError as exc:
                issue = exc.errors(include_input=False)[0]
                raise ValueError(f"CSV line {line}, {issue['loc'][0]}: {issue['msg']}") from exc
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Could not parse a well-formed UTF-8 CSV.") from exc
    if not customers:
        raise ValueError("CSV has no customer rows.")
    return customers
