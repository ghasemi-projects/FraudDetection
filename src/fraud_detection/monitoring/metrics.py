from threading import Lock
from time import perf_counter


class MetricsCollector:
    """Collect thread-safe API and prediction metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._start_time = perf_counter()

        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0

        self._total_predictions = 0
        self._fraud_predictions = 0
        self._normal_predictions = 0

        self._total_latency_ms = 0.0
        self._max_latency_ms = 0.0

    def record_request(
        self,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Record an API request and its response time."""
        with self._lock:
            self._total_requests += 1

            if 200 <= status_code < 400:
                self._successful_requests += 1
            else:
                self._failed_requests += 1

            self._total_latency_ms += latency_ms

            self._max_latency_ms = max(
                self._max_latency_ms,
                latency_ms,
            )

    def record_predictions(
        self,
        fraud_count: int,
        normal_count: int,
    ) -> None:
        """Record single or batch prediction counts."""
        if fraud_count < 0 or normal_count < 0:
            raise ValueError(
                "Prediction counts cannot be negative."
            )

        with self._lock:
            self._fraud_predictions += fraud_count
            self._normal_predictions += normal_count

            self._total_predictions += (
                fraud_count + normal_count
            )

    def get_metrics(self) -> dict[str, int | float]:
        """Return a consistent snapshot of service metrics."""
        with self._lock:
            average_latency = (
                self._total_latency_ms / self._total_requests
                if self._total_requests
                else 0.0
            )

            fraud_rate = (
                self._fraud_predictions / self._total_predictions
                if self._total_predictions
                else 0.0
            )

            success_rate = (
                self._successful_requests / self._total_requests
                if self._total_requests
                else 0.0
            )

            return {
                "total_requests": self._total_requests,
                "successful_requests": self._successful_requests,
                "failed_requests": self._failed_requests,
                "success_rate": round(success_rate, 6),
                "total_predictions": self._total_predictions,
                "fraud_predictions": self._fraud_predictions,
                "normal_predictions": self._normal_predictions,
                "predicted_fraud_rate": round(fraud_rate, 6),
                "average_latency_ms": round(average_latency, 4),
                "max_latency_ms": round(self._max_latency_ms, 4),
                "uptime_seconds": round(
                    perf_counter() - self._start_time,
                    2,
                ),
            }