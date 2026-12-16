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

## What I noticed (segments)

**1: Which K did I choose, and why?**

I chose K = 3. The within-cluster sum of squares drops sharply from 3587.0 at K = 2 to 900.6 at K = 3, and after that it falls only slowly (811.8 at K = 4), so the elbow is at 3. The Dunn index agrees: it is highest at K = 3 (0.3342) and falls to about 0.01 for K = 4 and above, which means that with more clusters, groups get very close to each other. Both measures point to three customer groups.

**2: Who are the three segments, and what should the business do for each?**

- Segment 0, late-night big spenders (338 customers): about 5 orders a month, the highest basket (INR 647) and 40% of orders late at night. Action: offer late-night delivery guarantees and premium restaurant bundles, and make sure enough riders are on shift at night.
- Segment 1, occasional low spenders (842 customers): about 3 orders a month and a small basket (INR 281). Action: send a re-engagement offer, such as a small discount on the second order of the week, to raise the order frequency.
- Segment 2, frequent promo hunters (620 customers): about 9 orders a month and 45% of orders use a promo. Action: give a loyalty programme with a fixed benefit instead of constant coupons, so we do not lose margin on every order.

**3: What does PCA show, and what is one limitation?**

The first two components keep 93.87% of the variance, so a 2D picture shows the three groups well, but 3 components are needed to reach 95%. A limitation is that each component is a mixture of the original columns, so it is harder to explain in business terms than "orders per month". PCA also only captures straight-line patterns, so it can miss curved or more complex structure in the data.
