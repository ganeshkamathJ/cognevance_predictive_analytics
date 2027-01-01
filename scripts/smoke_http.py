"""Verify the running local servers and save observed HTTP evidence."""

import argparse
import json
import logging
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.config import METADATA_PATH, METRICS
from src.data import write_json
from src.predict import EXAMPLE_CUSTOMER

logger = logging.getLogger(__name__)


def call(base: str, path: str, payload: dict | None = None) -> tuple[int, object]:
    request = Request(
        base.rstrip("/") + path,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=10) as response:
            status, body = response.status, response.read()
    except HTTPError as exc:
        status, body = exc.code, exc.read()
    try:
        return status, json.loads(body)
    except json.JSONDecodeError:
        return status, body.decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dashboard", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    second_customer = dict(EXAMPLE_CUSTOMER, Contract="Two year")
    requests = (
        ("health", "/health", None, 200),
        ("single", "/predict", EXAMPLE_CUSTOMER, 200),
        (
            "batch",
            "/predict/batch",
            {"customers": [EXAMPLE_CUSTOMER, second_customer]},
            200,
        ),
        ("missing", "/predict", {}, 422),
        ("invalid", "/predict", dict(EXAMPLE_CUSTOMER, MonthlyCharges=-1), 422),
        ("swagger", "/docs", None, 200),
        ("openapi", "/openapi.json", None, 200),
    )
    results = {}
    for name, path, payload, expected in requests:
        status, body = call(args.api, path, payload)
        if status != expected:
            raise RuntimeError(f"{path}: expected {expected}, got {status}")
        logger.info("%s %s -> %s", "GET" if payload is None else "POST", path, status)
        result = {"status": status}
        if name == "swagger":
            if "Swagger UI" not in body:
                raise RuntimeError("Swagger UI not found.")
        elif name == "openapi":
            if "/predict/batch" not in body["paths"]:
                raise RuntimeError("Batch route missing from OpenAPI.")
        else:
            result["response"] = body
        if name in ("single", "batch"):
            result["illustrative_request"] = payload
        if name == "missing":
            result["response"] = {"detail": body["detail"][:1], "total_errors": len(body["detail"])}
        results[name] = result
    single = results["single"]["response"]
    batch = results["batch"]["response"]
    if any(
        result["model_version"] != metadata["version"]
        for result in (single, batch, results["health"]["response"])
    ):
        raise RuntimeError("Running API does not match on-disk metadata; restart it.")
    status, second = call(args.api, "/predict", second_customer)
    if status != 200:
        raise RuntimeError("Second customer could not be scored individually.")
    for observed, expected in zip(batch["predictions"], (single, second), strict=True):
        probability = observed["churn_probability"]
        if (
            abs(probability - expected["churn_probability"]) > 1e-12
            or observed["threshold"] != metadata["threshold"]
            or observed["flagged"] is not (probability >= metadata["threshold"])
            or observed["model_version"] != metadata["version"]
        ):
            raise RuntimeError("Batch result disagrees with single inference or policy.")
    status, body = call(args.dashboard, "/_stcore/health")
    if status != 200 or body.strip() != "ok":
        raise RuntimeError("Streamlit health endpoint did not report ok.")
    results["streamlit_health"] = {"status": status, "response": body}
    write_json(METRICS / "http_verification.json", results)
    logger.info("Streamlit health -> %s; saved HTTP evidence", status)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
