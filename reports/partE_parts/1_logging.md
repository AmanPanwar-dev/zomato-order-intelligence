## Structured logging and latency (200 simulated requests)

- Counter: total predictions = 200, total errors = 0.
- Gauge: share flagged among the last 100 cancel-risk predictions = 0.24.

| percentile | latency (ms) |
|---|---|
| P50 | 11.27 |
| P95 | 13.45 |
| P99 | 18.73 |

The P99 matters more than the average because it shows what the slowest 1 in 100 customers experience, and an average can hide those bad waits.

20 sample lines from logs/predictions.jsonl (no request bodies, no personal data):

```
{"timestamp": "2026-12-20T06:55:51.000003+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 49.342, "confidence": null, "latency_ms": 69.805}
{"timestamp": "2026-12-20T06:55:51.018022+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6338, "latency_ms": 13.746}
{"timestamp": "2026-12-20T06:55:51.033787+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.844, "confidence": null, "latency_ms": 12.802}
{"timestamp": "2026-12-20T06:55:51.049740+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9833, "latency_ms": 14.297}
{"timestamp": "2026-12-20T06:55:51.067193+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.697, "confidence": null, "latency_ms": 13.266}
{"timestamp": "2026-12-20T06:55:51.082962+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6337, "latency_ms": 13.384}
{"timestamp": "2026-12-20T06:55:51.096724+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 56.957, "confidence": null, "latency_ms": 12.291}
{"timestamp": "2026-12-20T06:55:51.112488+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8097, "latency_ms": 13.192}
{"timestamp": "2026-12-20T06:55:51.127113+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.903, "confidence": null, "latency_ms": 12.097}
{"timestamp": "2026-12-20T06:55:51.141577+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8627, "latency_ms": 11.271}
{"timestamp": "2026-12-20T06:55:51.348236+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.977, "confidence": null, "latency_ms": 202.809}
{"timestamp": "2026-12-20T06:55:51.349024+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7965, "latency_ms": 7.045}
{"timestamp": "2026-12-20T06:55:51.370038+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 43.434, "confidence": null, "latency_ms": 10.629}
{"timestamp": "2026-12-20T06:55:51.384721+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5223, "latency_ms": 11.242}
{"timestamp": "2026-12-20T06:55:51.398337+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 43.509, "confidence": null, "latency_ms": 10.63}
{"timestamp": "2026-12-20T06:55:51.412323+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6912, "latency_ms": 10.802}
{"timestamp": "2026-12-20T06:55:51.425879+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 61.388, "confidence": null, "latency_ms": 11.17}
{"timestamp": "2026-12-20T06:55:51.440410+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.6083, "latency_ms": 11.612}
{"timestamp": "2026-12-20T06:55:51.455371+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 88.117, "confidence": null, "latency_ms": 13.139}
{"timestamp": "2026-12-20T06:55:51.477391+00:00", "model_version": "cancel-xgboost-v1", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8325, "latency_ms": 18.215}
```
