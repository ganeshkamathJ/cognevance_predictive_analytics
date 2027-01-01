from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.config import ID, TARGET
from src.data import load_dataset, split_dataset
from src.predict import EXAMPLE_CUSTOMER
from src.preprocessing import prepare_features


@pytest.fixture(scope="module")
def source():
    return load_dataset()


def test_real_dataset_and_blank_totals(source):
    assert source.shape == (7043, 21)
    assert source[ID].is_unique
    assert source[TARGET].eq("Yes").sum() == 1869
    missing = source[source["TotalCharges"].isna()]
    assert len(missing) == 11
    assert missing["tenure"].eq(0).all()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.drop(columns=["Contract"]), "Dataset columns"),
        (lambda df: df.assign(customerID="duplicate"), "unique"),
        (lambda df: df.assign(Churn="Maybe"), "both churn labels"),
        (lambda df: df.assign(tenure=-1), "nonnegative"),
        (lambda df: df.assign(MonthlyCharges="not a number"), "parse string"),
        (lambda df: df.assign(Contract="invalid"), "Unexpected source category"),
    ],
)
def test_invalid_source(tmp_path, source, mutate, message):
    path = tmp_path / "invalid.csv"
    mutate(source.head(30)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_dataset(path)


def test_split_is_disjoint_stratified_and_repeatable(source):
    splits = split_dataset(source)
    assert {key: len(part) for key, part in splits.items()} == {
        "fit": 4225,
        "calibration": 704,
        "policy": 705,
        "test": 1409,
    }
    for a, b in combinations(splits.values(), 2):
        assert set(a[ID]).isdisjoint(b[ID])
    assert sum(map(len, splits.values())) == len(source)
    for key, repeat in split_dataset(source).items():
        assert splits[key][ID].equals(repeat[ID])
        assert repeat[TARGET].eq("Yes").mean() == pytest.approx(1869 / 7043, abs=0.001)


def test_derivation_and_zero_tenure():
    frame = pd.DataFrame(
        [
            dict(EXAMPLE_CUSTOMER, tenure=0, TotalCharges=None),
            dict(EXAMPLE_CUSTOMER, tenure=2, MonthlyCharges=60, TotalCharges=100),
            dict(EXAMPLE_CUSTOMER, tenure=2, TotalCharges=None, OnlineSecurity=None),
        ]
    )
    derived = prepare_features(frame, engineered=True)
    assert derived.loc[0, "TotalCharges"] == 0
    assert np.isnan(derived.loc[0, "monthly_charge_gap"])
    assert derived.loc[1, "monthly_charge_gap"] == 10
    assert derived.loc[1, "add_on_count"] == 1
    assert np.isnan(derived.loc[2, "TotalCharges"])
    assert np.isnan(derived.loc[2, "add_on_count"])
    assert pd.isna(frame.loc[0, "TotalCharges"])
