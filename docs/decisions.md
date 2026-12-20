# Decision records

## Decision 1: Keep prep_time_min and rider_load as features
- Context: both are strong predictors, but they are only useful if known when the estimate is shown.
- Decision: keep them, and show the estimate after the restaurant accepts and a rider is assigned.
- Consequence: if the estimate must be shown earlier, both columns must be removed and the models retrained.

## Decision 2: Choose the cancellation cut-off by cost
- Context: the default 0.5 ignores that a miss (INR 120) costs eight times a false alarm (INR 15).
- Decision: sweep 0.05 to 0.95 on out-of-fold training predictions and use 0.57.
- Consequence: test cost fell from INR 5,600 to INR 5,330 per 1,000 orders, with lower recall.

## Decision 3: Serve XGBoost, not the neural network
- Context: the network had lower PR-AUC (0.2888 against 0.3205) and higher cost.
- Decision: serve XGBoost.
- Consequence: SHAP explanations are available and the service stays light.

## Decision 4: Use stand-ins for the language model
- Context: a small local model was avoided to save time and downloads.
- Decision: use a deterministic stub for triage, answers and the judge, and say so openly.
- Consequence: the triage score of 1.0000 is not evidence of real-world quality.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Input drift (distance, weather) | medium | wrong ETAs | PSI monitoring, retraining rule |
| Fairness gap between cities | medium | uneven flagging | monitor, consider per-city thresholds |
| Prompt-injection rephrasings | medium | unsafe answers | model-based check, regular red-team tests |
| Stub judge and triage too optimistic | high | false confidence | replace with a real model and fresh test data |
| Synthetic data differs from real orders | high | poor accuracy | validate on real data before launch |