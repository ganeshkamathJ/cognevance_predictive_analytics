"""Shared paths, dataset schema, and experiment settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/"
    "d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv"
)
EXPECTED_SOURCE_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
MODEL_PATH = ROOT / "models/best_model.joblib"
METADATA_PATH = ROOT / "models/model_metadata.json"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
FIGURES = REPORTS / "figures"
SEED = 42
CV_FOLDS = 5
MAX_BATCH = 1000
FN_COST = 3
MODEL_REVISION = "1"
ID = "customerID"
TARGET = "Churn"
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
NUMERIC_LIMITS = {"tenure": 1200, "MonthlyCharges": 1_000_000, "TotalCharges": 1_000_000_000}
YES_NO = ("No", "Yes")
ADD_ONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)
CHOICES = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": (0, 1),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{name: (*YES_NO, "No internet service") for name in ADD_ONS},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}
FEATURES = (*NUMERIC, *CHOICES)
ENGINEERED = ("add_on_count", "monthly_charge_gap")
