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

## Regularisation: alpha chosen by 5-fold cross-validation

Grid: 10 values on a log scale (Ridge 0.001 to 1000, others 0.0001 to 10).

| model | best alpha | cross-validated RMSE | practice-quiz RMSE |
|---|---|---|---|
| Ridge | 0.4642 | 4.796 | 4.790 |
| Lasso | 0.01668 | 4.794 | 4.781 |
| ElasticNet | 0.0003594 | 4.796 | 4.790 |

Lasso set 11 of 30 coefficients exactly to zero.
A zeroed dummy means that category is no different from its baseline category.

- num__items
- num__price_tier
- num__hour_sin
- num__restaurant_freq
- cat__city_Mumbai
- cat__city_Pune
- cat__payment_mode_cod
- cat__payment_mode_wallet
- cat__cuisine_Pizza
- cat__cuisine_South Indian
- cat__distance_band_short

## Tree models (fit on 80% part, checked on the 20% practice quiz)

| model | practice-quiz RMSE | note |
|---|---|---|
| Random forest (200 trees, min_samples_leaf=10) | 5.308 | |
| XGBoost | 4.987 | best iteration = 148 |

Random forest R-squared:

| out-of-bag R2 | practice-quiz R2 |
|---|---|
| 0.8657 | 0.8624 |

## Random forest: top 5 features by two methods

| rank | impurity importance | value | permutation importance | value |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6776 | num__distance_km | 1.0332 |
| 2 | num__prep_time_min | 0.1502 | num__prep_time_min | 0.2297 |
| 3 | num__distance_x_rain | 0.0592 | num__distance_x_rain | 0.0931 |
| 4 | num__rider_load | 0.0246 | num__is_peak | 0.0395 |
| 5 | num__is_peak | 0.0234 | num__rider_load | 0.0376 |

## Experiment log and final model

31 runs plus one FINAL row are in experiments/experiment_log.csv.
data_version (SHA-256 of data/train.csv): 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d

Five best runs by cross-validation RMSE:

| model | settings | cv RMSE | practice-quiz RMSE |
|---|---|---|---|
| Lasso | {"alpha": 0.016681005372000592} | 4.794 | 4.781 |
| ElasticNet | {"alpha": 0.00035938136638046257, "l1_ratio": 0.5} | 4.796 | 4.790 |
| Ridge | {"alpha": 0.46415888336127775} | 4.796 | 4.790 |
| Linear regression | {} | 4.796 | 4.790 |
| XGBoost | {"learning_rate": 0.15809435457612933, "max_depth": 2, "min_child_weight": 8, "n_estimators": 367, "subsample": 0.7323592099410596} | 4.910 | 4.942 |

Chosen model: Lasso {"alpha": 0.016681005372000592}.

| FINAL (test set, used once) | value |
|---|---|
| test RMSE | 4.914 |
| test MAE | 3.525 |
| test R-squared | 0.8890 |
| baseline test RMSE | 14.750 |
| reduction vs baseline | 66.7% (target: at least 30%) |
| 30% target met | yes |

models/eta_pipeline.joblib: 0.00 MB, SHA-256 7c82e2f104273fecd7ce66ffee50c859fbb72cd14fd714390e19251391e313bb
A model file must never be loaded from an untrusted source, because loading can run code.
First five test predictions from the reloaded file: [49.3, 57.1, 58.8, 35.5, 58.7]

## Leakage register: columns of orders.csv

| column | used? | reason |
|---|---|---|
| order_id | no | just an identifier, it carries no information about the order |
| customer_id | no | an identifier; customer details are not used in this model |
| restaurant_id | joined | used to attach restaurant details and the restaurant order count |
| delivery_time_min | no | it is the target we predict |
| cancelled | no | known only after the order ends, so it would be cheating |
| refund_issued | no | recorded after the order outcome, so it would be cheating |
| prep_time_min | yes | see the decision below |
| rider_load | yes | see the decision below |
| all other columns | yes | known when the order is placed |

**Decision for prep_time_min:** kept. We treat it as the kitchen's prep-time estimate, which is available once the restaurant accepts the order, and we show the delivery time after that point. If the estimate had to be shown before the restaurant accepts, this column would have to be removed and the model retrained.

**Decision for rider_load:** kept. The number of orders already assigned to the rider is known when a rider is assigned, and we show the estimate after that point.

The serving feature list in Part E follows these two decisions.

## Residuals on the test set (actual minus predicted)

Mean = -0.050 minutes, standard deviation = 4.914 minutes.

## RMSE by city

| group | orders | RMSE (min) | residual std (min) |
|---|---|---|---|
| Bengaluru | 518 | 4.618 | 4.622 |
| Delhi | 450 | 4.735 | 4.740 |
| Hyderabad | 426 | 4.920 | 4.926 |
| Mumbai | 525 | 4.818 | 4.823 |
| Pune | 473 | 5.463 | 5.455 |

## RMSE by distance band (cut points 3 km and 6 km)

| group | orders | RMSE (min) | residual std (min) |
|---|---|---|---|
| short (up to 3 km) | 950 | 3.593 | 3.591 |
| medium (3 to 6 km) | 866 | 4.151 | 4.153 |
| long (over 6 km) | 485 | 5.228 | 5.233 |
| distance missing | 91 | 13.792 | 13.828 |

## What I noticed (nearest neighbours and coefficients)

**1. What happens to the error as k gets too small or too big?**

When k is very small (like 3), the error is high (about 7.7) because the model trusts just a few neighbours, and one unusual order can mislead it. When k is too big (like 31), the error rises a little again (about 7.1) because it averages in orders that are not really similar. The lowest error (about 6.97) was around k = 17.

**2. What do the three biggest coefficients tell us about delivery time?**

Heavy rain adds about 14 minutes compared with clear weather, ordinary rain adds about 6 minutes, and distance has a big effect too, since one standard step of distance adds about 11 minutes. So weather and distance matter most for how long a delivery takes.

**3: Why can Lasso set a coefficient to exactly zero while Ridge cannot?**

Lasso's penalty adds up the size of each coefficient, which pulls every weak clue toward zero with the same steady force, so a clue that helps very little gets pulled all the way to 0. Ridge's penalty uses the square of each coefficient, so the pull gets weaker as a coefficient gets smaller. Ridge makes weights tiny but never exactly zero. In our run, Lasso switched off 11 of the 30 clues.

**Question 4: Do the out-of-bag and practice-quiz scores agree, and why might the two importance rankings differ?**

The out-of-bag R2 and the practice-quiz R2 are close to each other, which means the forest is not just memorising its training orders. The two importance rankings can differ because impurity importance counts how often a clue was used to split the training data, while permutation importance checks how much the guess gets worse on unseen orders when that clue is shuffled. If two clues carry similar information, they can share credit differently in the two methods.

**Question 5: Which model won, did it meet the 30% target, and why can we trust the test result?**

Lasso won because it had the lowest cross-validation error (4.794), though Ridge, ElasticNet and plain linear regression were almost tied with it. On the test set its error was 4.914 minutes, against 14.750 for the baseline, which is a 66.7% reduction, so it clearly meets the 30% target. The test result can be trusted because the test set was not used to pick the model or the settings. It was used only once, after the choice was made.

**Question 6: Do errors grow with distance, how should the estimate be shown, and what are the model's limits?**

Yes, the error grows with distance: about 3.6 minutes for short orders, 4.2 for medium and 5.2 for long ones. So the app should not show one exact time. It is better to show a range, such as "45 to 55 minutes", and to make the range wider for long-distance orders. A typical estimate is off by about 5 minutes. The model is least reliable when the distance is missing (about 13.8 minutes off), because we then have to guess the strongest clue, and it is also weaker for long distances and in Pune (5.5 minutes). The prep_time_min and rider_load clues are used on the assumption that they are known when the estimate is shown.
