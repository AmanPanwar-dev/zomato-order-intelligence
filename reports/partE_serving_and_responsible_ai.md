# Part E: serving, MLOps and responsible AI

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

## Drift detection (reference = data/train.csv)

Weather missing: train 193 of 9568, test 46 of 2392.

### (a) Test set versus training set

| input | bins | KS p-value | PSI | flag |
|---|---|---|---|---|
| items | 6 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.8471 | 0.0031 | no drift |
| prep_time_min | 10 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.9996 | 0.0000 | no drift |
| weather (4 categories) | 4 | nan | 0.0007 | no drift |

### (b) Shifted test set (distance +4 km; heavy rain 184 -> 598 of 2392 rows)

| input | bins | KS p-value | PSI | flag |
|---|---|---|---|---|
| items | 6 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 3.409e-321 | 4.8945 | significant drift |
| prep_time_min | 10 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.9996 | 0.0000 | no drift |
| weather (4 categories) | 4 | nan | 0.2326 | significant drift |

## Retraining rule

If the PSI of any model input stays above 0.2 for a full week, or the errors on recent orders rise clearly above what we saw at release, we retrain the models on fresh data. Before the new models go live, we run all the release gates again, and only deploy them if every gate passes.

## Fairness by city (cancel-risk model at the chosen threshold, test set)

Threshold: 0.57.

| city | orders | real cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5455 | 0.1608 | 0.1875 |
| Delhi | 450 | 25 | 0.1667 | 0.6000 | 0.1412 | 0.2000 |
| Hyderabad | 426 | 29 | 0.1854 | 0.6552 | 0.1511 | 0.2405 |
| Mumbai | 525 | 29 | 0.2133 | 0.6897 | 0.1855 | 0.1786 |
| Pune | 473 | 41 | 0.1839 | 0.5610 | 0.1481 | 0.2644 |

- Demographic parity difference (max - min selection rate): 0.0467
- Equal-opportunity difference (max - min true-positive rate): 0.1442
- Selection ratio (min / max): 0.7812 (FLAGGED, below 0.80)

## Human oversight policy (bands from the cost threshold 0.57 and an upper band at 0.75)

| band | action | orders per 1,000 | real cancellation rate | cost note |
|---|---|---|---|---|
| no action | no action | 812.3 | 0.032 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |
| proactive confirmation message | proactive confirmation message | 119.1 | 0.140 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |
| human support call | human support call | 68.6 | 0.335 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |


## Retraining rule

If the PSI of any model input stays above 0.2 for a full week, or the errors on recent orders rise clearly above what we saw at release, we retrain the models on fresh data. Before the new models go live, we run all the release gates again, and only deploy them if every gate passes.

## Fairness

At threshold 0.57 the selection rate ranges from 0.1667 (Delhi) to 0.2133 (Mumbai), so the demographic parity difference is 0.0467, the equal-opportunity difference is 0.1442, and the selection ratio is 0.7812, just below the 0.80 line. Each city has only 25 to 41 real cancellations, so one or two orders can move a rate by several points, and this is a warning to monitor, not proof of unfairness. One mitigation is to set a separate threshold for each city so the selection rates are closer. The trade-off is that a lower threshold in some cities raises false alarms and cost there, and per-city rules are harder to explain.

## Human oversight

Orders below 0.57 (812 per 1,000, 3.2% really cancel) need no action. Orders from 0.57 to 0.75 (119 per 1,000, 14.0% cancel) get a proactive confirmation message. Orders above 0.75 (69 per 1,000, 33.5% cancel) get a human support call, since that is where a person's time pays off most.

## Privacy

| File | Column or key | Class | Note |
|---|---|---|---|
| orders | order_id, customer_id | direct identifier | link to a person |
| orders | order_ts, city | quasi-identifier | can identify with other fields |
| orders | restaurant_id, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used | quasi-identifier / non-identifying | behaviour data, low risk alone |
| orders | delivery_time_min, cancelled, refund_issued | non-identifying | outcomes |
| restaurants | restaurant_id | quasi-identifier | business, not personal |
| restaurants | cuisine, rating, avg_prep_min, price_tier | non-identifying | |
| customers | customer_id | direct identifier | |
| customers | city | quasi-identifier | |
| customers | monthly_orders, avg_order_value_inr, promo_share, late_night_share | quasi-identifier | habits can single someone out |
| interactions | user_id | direct identifier | pseudonymous panel id |
| interactions | restaurant_id, rating | quasi-identifier / non-identifying | |
| tickets | ticket_id | direct identifier | |
| tickets | text | quasi-identifier | free text may hold names or numbers |
| tickets | category | non-identifying | |
| anomaly_truth | order_id | direct identifier | |
| help_center, golden_set | doc_id, text, question, expected_doc_id | non-identifying | public policy text |

Pseudonymisation replaces identifiers with a code that can be reversed with a key. Anonymisation removes identifiers so a person cannot be re-identified at all. Decision: the prediction logs store no identifiers at all (not even pseudonymised), because nothing in monitoring needs them.
