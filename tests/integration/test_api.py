import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.main import app
from fraud_detection.pipeline.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
)


@pytest.fixture(scope="module")
def client():
    """Create a test client with application lifespan."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def transaction():
    """Create a valid synthetic transaction."""
    data = {
        feature: 0.0
        for feature in FEATURE_COLUMNS
    }

    data["Time"] = 100.0
    data["Amount"] = 50.0

    return data


def test_root_endpoint(client):
    """Verify the API root endpoint."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


def test_health_endpoint(client):
    """Verify that the production model is loaded."""
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_model_info_endpoint(client):
    """Verify production model information."""
    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "XGBoost"
    assert data["model_version"] == "1.0.0"
    assert data["feature_count"] == 30
    assert data["feature_names"] == list(FEATURE_COLUMNS)
    assert data["decision_threshold"] == DECISION_THRESHOLD
    assert data["calibration_applied"] is False
    assert "average_precision" in data["metrics"]


def test_predict_endpoint(client, transaction):
    """Verify single transaction prediction."""
    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 200

    data = response.json()

    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["predicted_class"] in {0, 1}
    assert data["threshold"] == DECISION_THRESHOLD
    assert data["is_fraud"] == bool(
        data["predicted_class"]
    )


def test_prediction_threshold_consistency(
    client, transaction
):
    """Verify the configured classification threshold."""
    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 200

    data = response.json()

    expected = int(
        data["fraud_probability"] >= DECISION_THRESHOLD
    )

    assert data["predicted_class"] == expected


def test_batch_prediction(client, transaction):
    """Verify batch transaction prediction."""
    response = client.post(
        "/predict/batch",
        json={
            "transactions": [
                transaction,
                transaction.copy(),
            ]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_transactions"] == 2
    assert len(data["predictions"]) == 2
    assert data["fraud_count"] + data["normal_count"] == 2

    assert data["fraud_count"] == sum(
        prediction["predicted_class"]
        for prediction in data["predictions"]
    )


def test_single_batch_consistency(client, transaction):
    """Verify consistent single and batch predictions."""
    single_response = client.post(
        "/predict",
        json=transaction,
    )

    batch_response = client.post(
        "/predict/batch",
        json={"transactions": [transaction]},
    )

    assert single_response.status_code == 200
    assert batch_response.status_code == 200

    single = single_response.json()
    batch = batch_response.json()["predictions"][0]

    assert single["fraud_probability"] == pytest.approx(
        batch["fraud_probability"]
    )

    assert single["predicted_class"] == batch["predicted_class"]
    assert single["is_fraud"] == batch["is_fraud"]
    assert single["threshold"] == batch["threshold"]


@pytest.mark.parametrize(
    "feature",
    ["Time", "V1", "V28", "Amount"],
)
def test_reject_missing_features(
    client, transaction, feature
):
    """Reject incomplete transaction requests."""
    del transaction[feature]

    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "feature",
    ["Time", "Amount"],
)
def test_reject_negative_values(
    client, transaction, feature
):
    """Reject negative time and amount values."""
    transaction[feature] = -1.0

    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "value",
    ["invalid", "10.5", True, None],
)
def test_reject_invalid_feature_types(
    client, transaction, value
):
    """Reject invalid feature data types."""
    transaction["V1"] = value

    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 422


def test_reject_extra_features(client, transaction):
    """Reject unexpected transaction fields."""
    transaction["Unexpected"] = 1.0

    response = client.post(
        "/predict",
        json=transaction,
    )

    assert response.status_code == 422


def test_reject_empty_batch(client):
    """Reject empty batch requests."""
    response = client.post(
        "/predict/batch",
        json={"transactions": []},
    )

    assert response.status_code == 422


def test_reject_oversized_batch(client, transaction):
    """Reject batches exceeding the maximum size."""
    response = client.post(
        "/predict/batch",
        json={"transactions": [transaction] * 1001},
    )

    assert response.status_code == 422


def test_reject_invalid_batch_transaction(
    client, transaction
):
    """Reject batches containing invalid transactions."""
    invalid = transaction.copy()
    invalid["Amount"] = -100.0

    response = client.post(
        "/predict/batch",
        json={"transactions": [transaction, invalid]},
    )

    assert response.status_code == 422


def test_openapi_documentation(client):
    """Verify OpenAPI documentation availability."""
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths
    assert "/model/info" in paths
    assert "/predict" in paths
    assert "/predict/batch" in paths
    assert "/monitoring/metrics" in paths


def test_monitoring_metrics(client, transaction):
    """Verify monitoring metrics after API requests."""
    response = client.get("/monitoring/metrics")

    assert response.status_code == 200

    before = response.json()

    single_response = client.post(
        "/predict",
        json=transaction,
    )

    assert single_response.status_code == 200

    batch_response = client.post(
        "/predict/batch",
        json={"transactions": [transaction, transaction]},
    )

    assert batch_response.status_code == 200

    invalid_response = client.post(
        "/predict",
        json={},
    )

    assert invalid_response.status_code == 422

    response = client.get("/monitoring/metrics")

    assert response.status_code == 200

    after = response.json()

    assert after["total_requests"] == (
        before["total_requests"] + 4
    )

    assert after["successful_requests"] == (
        before["successful_requests"] + 3
    )

    assert after["failed_requests"] == (
        before["failed_requests"] + 1
    )

    assert after["total_predictions"] == (
        before["total_predictions"] + 3
    )

    assert after["total_predictions"] == (
        after["fraud_predictions"]
        + after["normal_predictions"]
    )

    assert 0.0 <= after["predicted_fraud_rate"] <= 1.0
    assert 0.0 <= after["success_rate"] <= 1.0
    assert after["average_latency_ms"] >= 0.0
    assert after["max_latency_ms"] >= after["average_latency_ms"]
    assert after["uptime_seconds"] >= 0.0