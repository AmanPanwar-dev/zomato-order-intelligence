# Part A data audit

| step | rows | missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| step 1: duplicates | 12000 | 1200 |
| step 2: text | 12000 | 1440 |
| step 3: types | 12000 | 1440 |
| step 4: impossible | 11960 | 1437 |
| outlier flag: train | 9568 | 1148 |
| outlier flag: test | 2392 | 289 |
| imputed: train | 9568 | 0 |
| imputed: test | 2392 | 0 |

Outlier limits, medians and the mode are learned from the training set only.
Rows flagged as value outliers: train 124, test 30 (rows are kept).

## Delivery by city and weather

| city | weather | mean_minutes | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.65 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.15 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.16 |
| Pune | rain | 57.215 | 428 | 0.056 |

## Orders taking over 60 minutes

| city | percent_over_60 |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.72 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.02 |

## NumPy check

NumPy and pandas agree. Largest difference: 1.07e-13

## What I noticed

When it rains, delivery takes about 57 minutes. Clear days take about about 51 minutes, but heavy rain takes about 66 minutes. The no. of cancellations increases to about 12-16% in heavy rain, also the five cities look similar, because in each one about 3 out of 10 orders take more than an hour.

Order value is very skewed because a few orders are very large.
The thing most linked to delivery time is distance, so farther orders usually take longer.

## Skewness

| column | skew_before_log | skew_after_log |
|---|---|---|
| delivery_time_min | 0.717 | -0.089 |
| order_value_inr | 10.578 | 0.667 |

## Top 3 features linked to delivery time

| feature | correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.37 |
| avg_prep_min | 0.331 |

## Data quality

| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | 0 items or negative distance | 40 | step 4 |
| completeness | blank cells and the text NA | 1382 | step 2 marks NA; filled after the split |
| consistency | two date formats, city spellings, values as text | 4408 | steps 2 and 3 |
| timeliness | dates outside the window (none found) | 0 | no fix needed |
