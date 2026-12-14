import pytest

from fraud_detection.monitoring import MetricsCollector


@pytest.fixture
def collector():
    """Create a fresh metrics collector."""
    return MetricsCollector()


def test_initial_metrics(collector):
    """Initialize all counters with zero values."""
    metrics = collector.get_metrics()

    assert metrics["total_requests"] == 0
    assert metrics["successful_requests"] == 0
    assert metrics["failed_requests"] == 0
    assert metrics["total_predictions"] == 0
    assert metrics["fraud_predictions"] == 0
    assert metrics["normal_predictions"] == 0
    assert metrics["predicted_fraud_rate"] == 0.0
    assert metrics["success_rate"] == 0.0
    assert metrics["average_latency_ms"] == 0.0
    assert metrics["max_latency_ms"] == 0.0


@pytest.mark.parametrize("status_code", [200, 201, 302])
def test_record_successful_request(collector, status_code):
    """Record successful HTTP responses."""
    collector.record_request(status_code, 10.0)

    metrics = collector.get_metrics()

    assert metrics["total_requests"] == 1
    assert metrics["successful_requests"] == 1
    assert metrics["failed_requests"] == 0


@pytest.mark.parametrize("status_code", [400, 422, 500])
def test_record_failed_request(collector, status_code):
    """Record unsuccessful HTTP responses."""
    collector.record_request(status_code, 10.0)

    metrics = collector.get_metrics()

    assert metrics["total_requests"] == 1
    assert metrics["successful_requests"] == 0
    assert metrics["failed_requests"] == 1


def test_success_rate(collector):
    """Calculate the request success rate."""
    collector.record_request(200, 10.0)
    collector.record_request(200, 20.0)
    collector.record_request(422, 5.0)
    collector.record_request(500, 15.0)

    metrics = collector.get_metrics()

    assert metrics["total_requests"] == 4
    assert metrics["success_rate"] == 0.5


def test_average_latency(collector):
    """Calculate average request latency."""
    collector.record_request(200, 10.0)
    collector.record_request(200, 20.0)
    collector.record_request(200, 30.0)

    assert collector.get_metrics()["average_latency_ms"] == 20.0


def test_max_latency(collector):
    """Track maximum request latency."""
    collector.record_request(200, 10.0)
    collector.record_request(200, 50.0)
    collector.record_request(200, 20.0)

    assert collector.get_metrics()["max_latency_ms"] == 50.0


def test_record_normal_prediction(collector):
    """Record a normal transaction prediction."""
    collector.record_predictions(
        fraud_count=0,
        normal_count=1,
    )

    metrics = collector.get_metrics()

    assert metrics["total_predictions"] == 1
    assert metrics["normal_predictions"] == 1
    assert metrics["fraud_predictions"] == 0


def test_record_fraud_prediction(collector):
    """Record a fraudulent transaction prediction."""
    collector.record_predictions(
        fraud_count=1,
        normal_count=0,
    )

    metrics = collector.get_metrics()

    assert metrics["total_predictions"] == 1
    assert metrics["fraud_predictions"] == 1
    assert metrics["predicted_fraud_rate"] == 1.0


def test_record_batch_predictions(collector):
    """Record multiple transaction predictions."""
    collector.record_predictions(
        fraud_count=3,
        normal_count=7,
    )

    metrics = collector.get_metrics()

    assert metrics["total_predictions"] == 10
    assert metrics["fraud_predictions"] == 3
    assert metrics["normal_predictions"] == 7
    assert metrics["predicted_fraud_rate"] == 0.3


def test_accumulate_predictions(collector):
    """Accumulate predictions across multiple requests."""
    collector.record_predictions(2, 8)
    collector.record_predictions(3, 7)

    metrics = collector.get_metrics()

    assert metrics["total_predictions"] == 20
    assert metrics["fraud_predictions"] == 5
    assert metrics["normal_predictions"] == 15
    assert metrics["predicted_fraud_rate"] == 0.25


@pytest.mark.parametrize(
    ("fraud_count", "normal_count"),
    [(-1, 0), (0, -1), (-1, -1)],
)
def test_reject_negative_counts(
    collector, fraud_count, normal_count
):
    """Reject invalid prediction counts."""
    with pytest.raises(ValueError):
        collector.record_predictions(
            fraud_count,
            normal_count,
        )


def test_uptime(collector):
    """Return a non-negative service uptime."""
    assert collector.get_metrics()["uptime_seconds"] >= 0


def test_independent_collectors(collector):
    """Keep separate collector instances independent."""
    collector.record_request(200, 10.0)
    collector.record_predictions(1, 4)

    other = MetricsCollector()

    assert other.get_metrics()["total_requests"] == 0
    assert other.get_metrics()["total_predictions"] == 0