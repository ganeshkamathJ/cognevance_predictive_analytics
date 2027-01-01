"""FastAPI inference service. Run with uvicorn app.api:app."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.predict import (
    ArtifactError,
    BatchRequest,
    BatchResponse,
    Customer,
    Prediction,
    load_model,
    predict_customers,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.bundle = None
    app.state.load_error = None
    try:
        app.state.bundle = load_model()
    except ArtifactError as exc:
        app.state.load_error = str(exc)
        logger.error("Model unavailable: %s", exc)
    yield


app = FastAPI(
    title="Telco Churn Inference",
    description=(
        "Local scoring for an IBM benchmark. All 19 feature keys are required; explicit "
        "nulls are imputed. Unknown string categories use the encoder's all-zero block. "
        "Scores are estimates for a sample label, not guaranteed future outcomes."
    ),
    lifespan=lifespan,
)
UNAVAILABLE = {503: {"description": "Local model artifact unavailable"}}


class Health(BaseModel):
    status: str
    model_version: str


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Do not echo customer values or invalid nonfinite JSON values in error bodies."""
    detail = [{key: issue[key] for key in ("loc", "msg", "type")} for issue in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def require_model(request: Request) -> dict:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail=request.app.state.load_error)
    return bundle


@app.get("/health", response_model=Health, responses=UNAVAILABLE)
def health(request: Request) -> Health:
    bundle = require_model(request)
    return Health(status="ok", model_version=bundle["metadata"]["version"])


@app.post("/predict", response_model=Prediction, responses=UNAVAILABLE)
def predict(customer: Customer, request: Request) -> Prediction:
    return predict_customers(require_model(request), [customer])[0]


@app.post("/predict/batch", response_model=BatchResponse, responses=UNAVAILABLE)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    bundle = require_model(request)
    return BatchResponse(
        model_version=bundle["metadata"]["version"],
        predictions=predict_customers(bundle, batch.customers),
    )
