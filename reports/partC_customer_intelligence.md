# Part C: customer intelligence

## K-Means on the four standardised behaviour columns (10 initialisations, seed 42)

| K | within-cluster sum of squares | Dunn index |
|---|---|---|
| 2 | 3587.0 | 0.1740 |
| 3 | 900.6 | 0.3342 |
| 4 | 811.8 | 0.0108 |
| 5 | 741.8 | 0.0138 |
| 6 | 702.1 | 0.0282 |
| 7 | 667.2 | 0.0282 |

## Segment profiles (K = 3, original unscaled means)

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.3 | 0.150 | 0.402 |
| 1 | 842 | 3.06 | 280.6 | 0.101 | 0.054 |
| 2 | 620 | 9.01 | 421.3 | 0.451 | 0.097 |

## PCA on the four standardised features

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed to keep 95% of the variance: **3**. The ratios sum to 1.000000.

## Cluster centroids in the first two PCA coordinates

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.434 | 2.230 |
| 1 | -1.511 | 0.040 |
| 2 | 1.270 | -1.270 |

## Anomaly detection on cleaned orders (train + test together)

11960 orders; 120 of the 120 injected anomalies are still present after cleaning (a few were removed by the impossible-value rule).

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score (|z| > 3) on order value | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order value | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## Isolation forest: sensitivity to contamination

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

## Restaurant recommender (item-based collaborative filtering)

Rating matrix: 3000 users x 80 restaurants, 19694 ratings, sparsity 0.9179.
Neighbour rule: the user's rated restaurants with positive similarity to the target, at most 10 (highest similarity, ties to the smaller restaurant_id). Prediction = user mean + sum(similarity x centred rating) / sum(|similarity|). No neighbour: user mean. No training rating: global training mean.

| predictor | test RMSE (20% held-out ratings) |
|---|---|
| global mean | 1.1751 |
| item-based | 1.0055 |

Item-based is lower than the global mean.

## Top 5 restaurants for users 1, 2 and 3 (refit on all ratings)

User 1 (7 ratings):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 71 | 2.4691 |
| 2 | 58 | 2.3439 |
| 3 | 56 | 2.2886 |
| 4 | 46 | 2.2824 |
| 5 | 6 | 2.2787 |

User 2 (6 ratings):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 42 | 4.7815 |
| 2 | 68 | 4.7236 |
| 3 | 10 | 4.6988 |
| 4 | 8 | 4.6801 |
| 5 | 59 | 4.6446 |

User 3 (3 ratings):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 1 | 4.0000 |
| 2 | 11 | 4.0000 |
| 3 | 12 | 4.0000 |
| 4 | 13 | 4.0000 |
| 5 | 14 | 4.0000 |


## What I noticed (segments)

**1: Which K did I choose, and why?**

I chose K = 3. The within-cluster sum of squares drops sharply from 3587.0 at K = 2 to 900.6 at K = 3, and after that it falls only slowly (811.8 at K = 4), so the elbow is at 3. The Dunn index agrees: it is highest at K = 3 (0.3342) and falls to about 0.01 for K = 4 and above, which means that with more clusters, groups get very close to each other. Both measures point to three customer groups.

**2: Who are the three segments, and what should the business do for each?**

- Segment 0, late-night big spenders (338 customers): about 5 orders a month, the highest basket (INR 647) and 40% of orders late at night. Action: offer late-night delivery guarantees and premium restaurant bundles, and make sure enough riders are on shift at night.
- Segment 1, occasional low spenders (842 customers): about 3 orders a month and a small basket (INR 281). Action: send a re-engagement offer, such as a small discount on the second order of the week, to raise the order frequency.
- Segment 2, frequent promo hunters (620 customers): about 9 orders a month and 45% of orders use a promo. Action: give a loyalty programme with a fixed benefit instead of constant coupons, so we do not lose margin on every order.

**3: What does PCA show, and what is one limitation?**

The first two components keep 93.87% of the variance, so a 2D picture shows the three groups well, but 3 components are needed to reach 95%. A limitation is that each component is a mixture of the original columns, so it is harder to explain in business terms than "orders per month". PCA also only captures straight-line patterns, so it can miss curved or more complex structure in the data.

**4: Which anomaly method would I deploy, and does the z-score's weakness apply here?**

I would deploy the z-score rule on order value: it flagged 120 orders, all 120 true anomalies (precision 1.0000, recall 1.0000), against F1 of 0.8696 for the IQR rule and 0.9750 for the isolation forest. The isolation forest was sensitive to contamination: 0.005 gave recall of only 0.5000 and 0.02 gave precision of only 0.5000. A z-score can fail when data is strongly skewed or when many extreme values inflate the mean and standard deviation (masking). Order value is very skewed here (skewness 10.58), but the anomalies are only about 1% of orders and far from the rest, so masking did not happen. This success depends on this data, so I would re-check it if the data changes.

**5: Does the recommender beat the simple guess, and why?**

The rating matrix is 3000 users by 80 restaurants with 19,694 ratings, so it is 91.79% empty. On the 20% held-out ratings, the item-based predictor had an RMSE of 1.0055 against 1.1751 for the global mean, so it is lower. Even with so few ratings per user, similar restaurants carry information about a user's taste, which the global mean ignores. Because of sparsity the gain is modest. User 3 has only 3 ratings, so no neighbours were found and every prediction fell back to the user's mean of 4.0. The tie-break (smaller restaurant_id) then decided the list: 1, 11, 12, 13, 14.
