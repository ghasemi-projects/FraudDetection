"""FastAPI application for the fraud detection system."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request

from fraud_detection.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TransactionRequest,
)
from fraud_detection.pipeline.inference import FraudPredictor
from fraud_detection.pipeline.serialization import load_model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the production model during application startup."""

    model, metadata = load_model()

    app.state.predictor = FraudPredictor(
        model=model,
        threshold=float(metadata["decision_threshold"]),
    )

    app.state.metadata = metadata

    yield

    app.state.predictor = None
    app.state.metadata = None


app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Machine learning API for detecting fraudulent "
        "credit card transactions using XGBoost."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Return basic API information."""

    return {
        "name": "Fraud Detection API",
        "version": "1.0.0",
        "documentation": "/docs",
        "status": "running",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["General"],
)
def health(request: Request) -> HealthResponse:
    """Check API and model availability."""

    model_loaded = (
        getattr(request.app.state, "predictor", None)
        is not None
    )

    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
    )


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"],
)
def model_info(request: Request) -> ModelInfoResponse:
    """Return production model metadata."""

    metadata = request.app.state.metadata

    return ModelInfoResponse(
        model_name=metadata["model"],
        model_version=metadata["model_version"],
        feature_count=metadata["feature_count"],
        feature_names=metadata["feature_names"],
        decision_threshold=metadata["decision_threshold"],
        calibration_applied=metadata["calibration_applied"],
        metrics=metadata["test_metrics"],
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict(
    transaction: TransactionRequest,
    request: Request,
) -> PredictionResponse:
    """Predict whether a single transaction is fraudulent."""

    predictor = request.app.state.predictor

    result = predictor.predict_single(
        transaction.model_dump()
    )

    return PredictionResponse(**result)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
def predict_batch(
    batch: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Predict fraud for multiple transactions."""

    predictor = request.app.state.predictor

    data = pd.DataFrame(
        [
            transaction.model_dump()
            for transaction in batch.transactions
        ]
    )

    results = predictor.predict_batch(data)

    predictions = [
        PredictionResponse(
            fraud_probability=float(row.Fraud_Probability),
            predicted_class=int(row.Predicted),
            is_fraud=bool(row.Is_Fraud),
            threshold=predictor.threshold,
        )
        for row in results.itertuples(index=False)
    ]

    fraud_count = int(results["Predicted"].sum())
    total_transactions = len(predictions)

    return BatchPredictionResponse(
        total_transactions=total_transactions,
        fraud_count=fraud_count,
        normal_count=total_transactions - fraud_count,
        predictions=predictions,
    )