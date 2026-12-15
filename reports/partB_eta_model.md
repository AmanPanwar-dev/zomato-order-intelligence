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

## What I noticed (nearest neighbours and coefficients)

**1. What happens to the error as k gets too small or too big?**

When k is very small (like 3), the error is high (about 7.7) because the model trusts just a few neighbours, and one unusual order can mislead it. When k is too big (like 31), the error rises a little again (about 7.1) because it averages in orders that are not really similar. The lowest error (about 6.97) was around k = 17.

**2. What do the three biggest coefficients tell us about delivery time?**

Heavy rain adds about 14 minutes compared with clear weather, ordinary rain adds about 6 minutes, and distance has a big effect too, since one standard step of distance adds about 11 minutes. So weather and distance matter most for how long a delivery takes.

**3: Why can Lasso set a coefficient to exactly zero while Ridge cannot?**

Lasso's penalty adds up the size of each coefficient, which pulls every weak clue toward zero with the same steady force, so a clue that helps very little gets pulled all the way to 0. Ridge's penalty uses the square of each coefficient, so the pull gets weaker as a coefficient gets smaller. Ridge makes weights tiny but never exactly zero. In our run, Lasso switched off 11 of the 30 clues.

**Question 4: Do the out-of-bag and practice-quiz scores agree, and why might the two importance rankings differ?**

The out-of-bag R2 and the practice-quiz R2 are close to each other, which means the forest is not just memorising its training orders. The two importance rankings can differ because impurity importance counts how often a clue was used to split the training data, while permutation importance checks how much the guess gets worse on unseen orders when that clue is shuffled. If two clues carry similar information, they can share credit differently in the two methods.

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
