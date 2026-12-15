# Stage 1: delivery-time (ETA) model

Target: delivery_time_min. Problem: regression. Success metric: RMSE (minutes).

| item | value |
|---|---|
| baseline (train mean = 53.92 min), test RMSE | 14.750 |
| success target: test RMSE at most | 10.325 (30% below baseline) |
| baseline RMSE on practice quiz | 14.309 |
| linear regression RMSE on practice quiz | 4.790 |
| design matrix rank / columns incl. intercept | 31 / 31 |

## k-nearest neighbours: 5-fold cross-validation

| k | mean RMSE | std across folds |
|---|---|---|
| 3 | 7.721 | 0.182 |
| 5 | 7.275 | 0.227 |
| 7 | 7.119 | 0.241 |
| 9 | 7.045 | 0.248 |
| 11 | 6.995 | 0.254 |
| 13 | 6.983 | 0.273 |
| 15 | 6.976 | 0.264 |
| 17 | 6.974 | 0.262 |
| 19 | 6.985 | 0.251 |
| 21 | 6.995 | 0.253 |
| 23 | 7.008 | 0.248 |
| 25 | 7.027 | 0.254 |
| 27 | 7.045 | 0.255 |
| 29 | 7.060 | 0.253 |
| 31 | 7.072 | 0.252 |

Best k = 17. RMSE on practice quiz with this k: 6.833.

## Linear regression: three largest coefficients

| feature | coefficient |
|---|---|
| cat__weather_heavy_rain | 14.232 |
| num__distance_km | 11.415 |
| cat__weather_rain | 6.106 |
