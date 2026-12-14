"""Request and response schemas for the fraud detection API."""

from pydantic import BaseModel, ConfigDict, Field


class TransactionRequest(BaseModel):
    """Input schema for a single transaction."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    Time: float = Field(ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0)


class BatchPredictionRequest(BaseModel):
    """Input schema for batch prediction."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionRequest] = Field(
        min_length=1,
        max_length=1000,
    )


class PredictionResponse(BaseModel):
    """Prediction result for a single transaction."""

    fraud_probability: float = Field(ge=0, le=1)
    predicted_class: int = Field(ge=0, le=1)
    is_fraud: bool
    threshold: float = Field(gt=0, lt=1)


class BatchPredictionResponse(BaseModel):
    """Prediction results for multiple transactions."""

    total_transactions: int
    fraud_count: int
    normal_count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """API health status."""

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Production model information."""

    model_name: str
    model_version: str
    feature_count: int
    feature_names: list[str]
    decision_threshold: float
    calibration_applied: bool
    metrics: dict[str, float]