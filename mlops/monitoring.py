import json
import os
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Metrics:
    """Three metric types: a counter, a gauge and a latency distribution."""

    def __init__(self):
        self.total = 0                          # counter: all predictions
        self.errors = 0                         # counter: failed requests
        self.recent_flags = deque(maxlen=100)   # for the gauge: last 100 cancel-risk flags
        self.latencies = []                     # distribution: every latency in ms

    def flagged_share(self):                    # gauge
        return sum(self.recent_flags) / len(self.recent_flags) if self.recent_flags else 0.0

    def percentiles(self):
        if not self.latencies:
            return {}
        p50, p95, p99 = np.percentile(self.latencies, [50, 95, 99])
        return {"P50": p50, "P95": p95, "P99": p99}


metrics = Metrics()


def record_error(latency_ms):
    metrics.errors += 1
    metrics.latencies.append(latency_ms)


def record_request(endpoint, model_version, prediction, confidence, latency_ms, flag=None):
    """Update the metrics and write ONE json line. The request body is never written."""
    metrics.total += 1
    metrics.latencies.append(latency_ms)
    if flag is not None:
        metrics.recent_flags.append(int(flag))
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")