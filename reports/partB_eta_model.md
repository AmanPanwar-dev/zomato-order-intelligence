# Stage 1: delivery-time (ETA) model

Target: delivery_time_min. Problem: regression. Success metric: RMSE (minutes).

| item | value |
|---|---|
| baseline (train mean = 53.92 min), test RMSE | 14.750 |
| success target: test RMSE at most | 10.325 (30% below baseline) |
| baseline RMSE on practice quiz | 14.309 |
| linear regression RMSE on practice quiz | 4.790 |
| design matrix rank / columns incl. intercept | 31 / 31 |
