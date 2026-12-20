# Model card: delivery-time (ETA) model

## Intended use
Shows a customer an estimated delivery time once the restaurant has accepted the order and a rider is assigned. It is not meant for deciding rider pay or penalising restaurants.

## Model
Lasso regression (alpha 0.0167) inside a scikit-learn pipeline. The first step is build_features, so training and serving use the same code. Version: eta-lasso-v1.

## Training data
9,568 synthetic orders (data/train.csv), cleaned in Part A. All data is synthetic. Restaurant order counts come from the training set only.

## Metrics (test set, 2,392 orders, used once)
| metric | value |
|---|---|
| RMSE | 4.914 minutes |
| MAE | 3.525 minutes |
| R-squared | 0.8890 |
| baseline RMSE | 14.750 minutes (a 66.7% reduction) |

By segment (RMSE, minutes): Bengaluru 4.618, Delhi 4.735, Hyderabad 4.920, Mumbai 4.818, Pune 5.463. Short distance 3.593, medium 4.151, long 5.228. Distance missing 13.792.

## Limitations
Errors grow with distance and are largest when the distance is missing (about 13.8 minutes) and in Pune. The model assumes prep_time_min and rider_load are known when the estimate is shown. The data is synthetic, so real-world accuracy is unknown.

## Ethical considerations
The estimate should be shown as a range, not as a promise. The model uses no personal attributes, but city is an input, so errors should be checked by city regularly.