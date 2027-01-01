import json

import pytest
from fastapi.testclient import TestClient

from app import api
from src.predict import EXAMPLE_CUSTOMER, ArtifactError


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_swagger_and_schema(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "Swagger UI" in client.get("/docs").text
    assert "/predict/batch" in client.get("/openapi.json").json()["paths"]


def test_valid_single(client):
    response = client.post("/predict", json=EXAMPLE_CUSTOMER)
    assert response.status_code == 200
    result = response.json()
    assert result["model_version"] == client.get("/health").json()["model_version"]
    assert 0 <= result["churn_probability"] <= 1
    assert result["flagged"] == (result["churn_probability"] >= result["threshold"])


@pytest.mark.parametrize(
    "change",
    [
        {"MonthlyCharges": -1},
        {"TotalCharges": "20"},
        {"tenure": 0.5},
        {"SeniorCitizen": 2},
        {"TotalCharges": 1e300},
        {"Contract": " "},
        {"Churn": "Yes"},
    ],
)
def test_invalid_values_return_422_without_input_values(client, change):
    response = client.post("/predict", json={**EXAMPLE_CUSTOMER, **change})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_missing_and_nonfinite_fields(client):
    body = {k: v for k, v in EXAMPLE_CUSTOMER.items() if k != "TotalCharges"}
    missing = client.post("/predict", json=body)
    assert missing.status_code == 422
    assert missing.json()["detail"][0]["loc"] == ["body", "TotalCharges"]
    nonfinite = json.dumps(dict(EXAMPLE_CUSTOMER, TotalCharges=float("nan")))
    assert (
        client.post(
            "/predict", content=nonfinite, headers={"Content-Type": "application/json"}
        ).status_code
        == 422
    )


def test_batch_order_unseen_category_and_empty_batch(client):
    unknown = dict(EXAMPLE_CUSTOMER, Contract="Pilot", SeniorCitizen=None)
    response = client.post("/predict/batch", json={"customers": [EXAMPLE_CUSTOMER, unknown]})
    assert response.status_code == 200
    for result, request in zip(
        response.json()["predictions"], (EXAMPLE_CUSTOMER, unknown), strict=True
    ):
        single = client.post("/predict", json=request).json()
        assert result["churn_probability"] == pytest.approx(single["churn_probability"])
        assert result["flagged"] == single["flagged"]
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_model_loaded_once_and_unavailable_is_clear(monkeypatch):
    calls = []

    def unavailable():
        calls.append(True)
        raise ArtifactError("Model not found. Run python -m src.train.")

    monkeypatch.setattr(api, "load_model", unavailable)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        response = client.post("/predict", json=EXAMPLE_CUSTOMER)
        assert response.status_code == 503
        assert "Run python -m src.train" in response.json()["detail"]
    assert calls == [True]
