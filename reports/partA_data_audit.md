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

## Hypothesis tests (significance level 0.05)

### Normality: clear

- H0: delivery time is normal
- H1: it is not normal
- Shapiro-Wilk W statistic = 0.9658, p-value = 2.17e-09
- Result: reject H0

### Normality: rain

- H0: delivery time is normal
- H1: it is not normal
- Shapiro-Wilk W statistic = 0.9823, p-value = 9.23e-06
- Result: reject H0

### Test 1: clear vs rain

- H0: neither group tends to have longer times
- H1: one group tends to have longer times
- Mann-Whitney U statistic = 5216525.0000, p-value = 3.27e-65
- Result: reject H0
- Why this test: at least one sample was not normal.

### Test 2: cities

- H0: all cities have the same distribution
- H1: at least one city differs
- Kruskal-Wallis H statistic = 2.9936, p-value = 0.559
- Result: fail to reject H0

### Test 3: payment and cancellation

- H0: they are independent
- H1: they are related
- Chi-square statistic = 182.2249, p-value = 2.92e-39
- Result: reject H0

Observed counts

| payment_mode | completed | cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts

| payment_mode | completed | cancelled |
|---|---|---|
| card | 1810.269 | 126.731 |
| cod | 1701.858 | 119.142 |
| upi | 4577.541 | 320.459 |
| wallet | 852.331 | 59.669 |

A link does not prove that payment mode causes cancellation, because something else could be behind both.

### Test 4: 95% confidence interval

Mean = 53.917 minutes, interval = 53.625 to 54.208.
If we repeated the sampling many times, about 95% of intervals built this way would contain the true mean.
Type I error (test 1): saying clear and rain differ when they really do not.
Type II error (test 1): missing a real difference between clear and rain.

## Business decisions

- Test 1: When it rains, the app shows longer delivery time.
- Test 2: Since the cities look alike, the company does not need, for now, separate delivery rules for each city.
- Test 3: For cash on delivery orders, the team could send a confirmation message before cooking starts.
- Test 4: A typical delivery takes about 54 minutes, so the business can use this to plan riders.

