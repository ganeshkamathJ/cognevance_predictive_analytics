import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, METADATA_PATH, METRICS
from src.data import load_dataset, source_digest, split_dataset
from src.evaluate import choose_threshold
from src.predict import (
    EXAMPLE_CUSTOMER,
    ArtifactError,
    Customer,
    load_model,
    predict_customers,
    read_batch,
    score_frame,
)


@pytest.fixture(scope="module")
def bundle():
    return load_model()


def test_serialized_model_agrees_with_metadata_and_evaluation(bundle, tmp_path):
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(bundle, path)
    loaded = load_model(path)
    evaluation = json.loads((METRICS / "evaluation.json").read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert loaded["metadata"] == bundle["metadata"] == metadata == evaluation["model"]
    assert loaded["metadata"]["source_sha256"] == source_digest()
    customer = Customer(**EXAMPLE_CUSTOMER)
    assert predict_customers(bundle, [customer]) == predict_customers(loaded, [customer])


def test_expanded_comparison_keeps_protocol_and_selects_by_cv_only():
    original = json.loads((METRICS / "evaluation_original.json").read_text(encoding="utf-8"))
    expanded = json.loads((METRICS / "evaluation.json").read_text(encoding="utf-8"))
    assert expanded["experiment"] == "expanded"
    assert original["seed"] == expanded["seed"]
    assert original["splits"] == expanded["splits"]
    rows = expanded["cv"]
    assert [row["model"] for row in rows] == [
        *(row["model"] for row in original["cv"]),
        "Gradient boosting",
        "MLP",
    ]
    assert all(len(row["ap_folds"]) == 5 and 0 <= row["accuracy_mean"] <= 1 for row in rows)
    assert expanded["model"]["model"] == max(rows, key=lambda row: row["ap_mean"])["model"]


def test_invalid_and_missing_artifacts(tmp_path):
    path = tmp_path / "broken.joblib"
    with pytest.raises(ArtifactError, match="Model not found"):
        load_model(path)
    path.write_bytes(b"not a serialized model")
    with pytest.raises(ArtifactError, match="Could not read"):
        load_model(path)


def test_single_batch_consistency_with_unseen_and_missing_input(bundle):
    rows = [
        Customer(**EXAMPLE_CUSTOMER),
        Customer(**dict(EXAMPLE_CUSTOMER, Contract="New plan", SeniorCitizen=None, tenure=None)),
        Customer(**{name: None for name in FEATURES}),
    ]
    batch = predict_customers(bundle, rows)
    for i, customer in enumerate(rows):
        standalone = predict_customers(bundle, [customer])[0]
        assert batch[i].churn_probability == pytest.approx(standalone.churn_probability, abs=1e-12)
        assert 0 <= batch[i].churn_probability <= 1
        assert batch[i].flagged is (batch[i].churn_probability >= batch[i].threshold)


def test_training_serving_consistency(bundle):
    assert tuple(Customer.model_fields) == FEATURES
    held_out = split_dataset(load_dataset())["test"].head(25)
    records = held_out.loc[:, list(FEATURES)].replace({np.nan: None}).to_dict("records")
    api = predict_customers(bundle, [Customer.model_validate(row) for row in records])
    np.testing.assert_allclose(
        [row.churn_probability for row in api],
        score_frame(bundle, held_out),
        atol=1e-12,
    )


def test_batch_csv_uses_schema_and_preserves_order():
    csv = (
        pd.DataFrame(
            [
                EXAMPLE_CUSTOMER,
                dict(EXAMPLE_CUSTOMER, tenure=0, Contract="New plan"),
            ]
        )
        .to_csv(index=False)
        .encode()
    )
    customers = read_batch(csv)
    assert [customer.tenure for customer in customers] == [8, 0]
    assert customers[1].Contract == "New plan"
    with pytest.raises(ValueError, match="template columns"):
        read_batch(b"Churn,customerID\nYes,123\n")
    with pytest.raises(ValueError, match="line 2.*MonthlyCharges"):
        read_batch(csv.replace(b"79.85", b"-79.85", 1))


def test_threshold_cost_and_inclusive_boundary():
    chosen, rows = choose_threshold(np.array([0, 1, 1]), np.array([0.25, 0.35, 0.8]))
    assert chosen["threshold"] == 0.35
    at_cutoff = next(row for row in rows if row["threshold"] == 0.35)
    assert (at_cutoff["tp"], at_cutoff["fp"], at_cutoff["fn"]) == (2, 0, 0)
