from contextlib import asynccontextmanager
from time import perf_counter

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
from fraud_detection.monitoring import MetricsCollector
from fraud_detection.pipeline.inference import FraudPredictor
from fraud_detection.pipeline.serialization import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load production resources during application startup."""
    model, metadata = load_model()

    app.state.predictor = FraudPredictor(
        model=model,
        threshold=metadata["decision_threshold"],
    )

    app.state.metadata = metadata
    app.state.metrics = MetricsCollector()

    try:
        yield

    finally:
        app.state.predictor = None
        app.state.metadata = None
        app.state.metrics = None


app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Machine learning API for credit card fraud detection "
        "using a production-ready XGBoost classifier."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------
# Monitoring Middleware
# ---------------------------------------------------------


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """Record API request counts and response latency."""
    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

        return response

    finally:
        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        request.app.state.metrics.record_request(
            status_code=status_code,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------
# General Endpoints
# ---------------------------------------------------------


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Return general API information."""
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
def health() -> HealthResponse:
    """Check application health and model availability."""
    model_loaded = (
        getattr(app.state, "predictor", None) is not None
    )

    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
    )


# ---------------------------------------------------------
# Model Information
# ---------------------------------------------------------


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"],
)
def model_info() -> ModelInfoResponse:
    """Return production model metadata and evaluation metrics."""
    metadata = app.state.metadata

    return ModelInfoResponse(
        model_name=metadata["model"],
        model_version=metadata["model_version"],
        feature_count=metadata["feature_count"],
        feature_names=metadata["feature_names"],
        decision_threshold=metadata["decision_threshold"],
        calibration_applied=metadata["calibration_applied"],
        metrics=metadata["test_metrics"],
    )


# ---------------------------------------------------------
# Prediction Endpoints
# ---------------------------------------------------------


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict(
    transaction: TransactionRequest,
) -> PredictionResponse:
    """Predict fraud probability for a single transaction."""
    predictor = app.state.predictor

    result = predictor.predict_single(
        transaction.model_dump()
    )

    response = PredictionResponse(**result)

    app.state.metrics.record_predictions(
        fraud_count=int(response.is_fraud),
        normal_count=int(not response.is_fraud),
    )

    return response


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
def predict_batch(
    request: BatchPredictionRequest,
) -> BatchPredictionResponse:
    """Predict fraud probabilities for multiple transactions."""
    predictor = app.state.predictor

    transactions = pd.DataFrame(
        [
            transaction.model_dump()
            for transaction in request.transactions
        ]
    )

    results = predictor.predict_batch(transactions)

    predictions = [
        PredictionResponse(
            fraud_probability=float(
                row["Fraud_Probability"]
            ),
            predicted_class=int(row["Predicted"]),
            is_fraud=bool(row["Is_Fraud"]),
            threshold=predictor.threshold,
        )
        for _, row in results.iterrows()
    ]

    fraud_count = sum(
        prediction.predicted_class
        for prediction in predictions
    )

    total_transactions = len(predictions)
    normal_count = total_transactions - fraud_count

    response = BatchPredictionResponse(
        total_transactions=total_transactions,
        fraud_count=fraud_count,
        normal_count=normal_count,
        predictions=predictions,
    )

    app.state.metrics.record_predictions(
        fraud_count=fraud_count,
        normal_count=normal_count,
    )

    return response


# ---------------------------------------------------------
# Monitoring Endpoint
# ---------------------------------------------------------


@app.get(
    "/monitoring/metrics",
    tags=["Monitoring"],
)
def monitoring_metrics() -> dict[str, int | float]:
    """Return current API and prediction monitoring metrics."""
    return app.state.metrics.get_metrics()