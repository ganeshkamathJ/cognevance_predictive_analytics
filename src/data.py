"""Acquire, validate, and summarize the pinned IBM sample."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CHOICES,
    DATA_PATH,
    DATA_URL,
    EXPECTED_SOURCE_SHA256,
    FEATURES,
    ID,
    METRICS,
    NUMERIC,
    NUMERIC_LIMITS,
    SEED,
    TARGET,
)

logger = logging.getLogger(__name__)


def download(path: Path = DATA_PATH) -> None:
    """Download the exact upstream revision without overwriting a valid local copy."""
    if path.exists():
        load_dataset(path)
        if source_digest(path) != EXPECTED_SOURCE_SHA256:
            raise ValueError("Existing CSV does not match the pinned IBM file.")
        logger.info("Using existing data: %s", path)
        return
    with urlopen(DATA_URL, timeout=30) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != EXPECTED_SOURCE_SHA256:
        raise ValueError("Downloaded CSV does not match the pinned IBM file.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".download")
    try:
        pending.write_bytes(payload)
        load_dataset(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    logger.info("Saved %s", path)


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Validate source fields, labels and ID uniqueness; preserve missing charges."""
    frame = pd.read_csv(path, keep_default_na=False)
    required = {ID, TARGET, *FEATURES}
    if set(frame) != required:
        raise ValueError(f"Dataset columns differ: {sorted(set(frame) ^ required)}")
    if frame.empty or frame[ID].str.strip().eq("").any() or frame[ID].duplicated().any():
        raise ValueError("Customer IDs must be nonblank and unique.")
    if set(frame[TARGET]) != {"Yes", "No"}:
        raise ValueError("Dataset must contain both churn labels: Yes and No.")
    for name in NUMERIC:
        raw = frame[name].astype(str).str.strip()
        values = pd.to_numeric(raw.mask(raw.eq("")), errors="raise")
        if np.isinf(values).any() or values.lt(0).any():
            raise ValueError(f"{name} must be finite and nonnegative.")
        if values.gt(NUMERIC_LIMITS[name]).any():
            raise ValueError(f"{name} exceeds the accepted range.")
        if name != "TotalCharges" and values.isna().any():
            raise ValueError(f"{name} cannot be blank in the source dataset.")
        if name == "tenure" and values.mod(1).ne(0).any():
            raise ValueError("Tenure must be a whole number of months.")
        frame[name] = values
    for name, allowed in CHOICES.items():
        if not frame[name].isin(allowed).all():
            raise ValueError(f"Unexpected source category in {name}.")
    return frame


def split_dataset(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Make disjoint stratified fit, calibration, policy, and test partitions."""
    development, test = train_test_split(
        frame,
        test_size=0.20,
        stratify=frame[TARGET],
        random_state=SEED,
    )
    fit, validation = train_test_split(
        development,
        test_size=0.25,
        stratify=development[TARGET],
        random_state=SEED,
    )
    calibration, policy = train_test_split(
        validation,
        test_size=0.50,
        stratify=validation[TARGET],
        random_state=SEED,
    )
    return {"fit": fit, "calibration": calibration, "policy": policy, "test": test}


def observed_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return counts and observed churn proportion by a business segment."""
    return (
        frame.assign(churned=frame[TARGET].eq("Yes"))
        .groupby(column, observed=True)["churned"]
        .agg(customers="size", churned="sum", churn_rate="mean")
        .reset_index()
    )


def describe(frame: pd.DataFrame) -> dict:
    """Summarize data quality and feature distributions without publishing row data."""
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "churned": int(frame[TARGET].eq("Yes").sum()),
        "churn_rate": float(frame[TARGET].eq("Yes").mean()),
        "missing": {k: int(v) for k, v in frame.isna().sum().items() if v},
        "zero_tenure": int(frame["tenure"].eq(0).sum()),
        "zero_tenure_missing_total": int(
            (frame["tenure"].eq(0) & frame["TotalCharges"].isna()).sum()
        ),
        "duplicate_profiles_excluding_id_and_target": int(
            frame.duplicated(subset=list(FEATURES)).sum()
        ),
        "numeric": json.loads(frame[list(NUMERIC)].describe().to_json()),
        "categorical": {
            name: {str(key): int(count) for key, count in frame[name].value_counts().items()}
            for name in CHOICES
        },
        "segments": {
            name: observed_by(frame, name).to_dict("records")
            for name in ("Contract", "InternetService", "SeniorCitizen", "gender")
        },
    }


def source_digest(path: Path = DATA_PATH) -> str:
    """Fingerprint the input file for reproducibility."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, content: dict) -> None:
    """Write human-readable strict JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned IBM CSV.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.download:
        download()
    fit = split_dataset(load_dataset())["fit"]
    summary = describe(fit)
    write_json(METRICS / "eda_fit.json", summary)
    logger.info(
        "Fit-only EDA: %s rows, %.1f%% churn, missing %s",
        summary["rows"],
        100 * summary["churn_rate"],
        summary["missing"],
    )
    logger.info("Fit-only contract segments: %s", summary["segments"]["Contract"])


if __name__ == "__main__":
    main()
