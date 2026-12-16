## What I noticed (segments)

**1: Which K did I choose, and why?**

I chose K = 3. The within-cluster sum of squares drops sharply from 3587.0 at K = 2 to 900.6 at K = 3, and after that it falls only slowly (811.8 at K = 4), so the elbow is at 3. The Dunn index agrees: it is highest at K = 3 (0.3342) and falls to about 0.01 for K = 4 and above, which means that with more clusters, groups get very close to each other. Both measures point to three customer groups.

**2: Who are the three segments, and what should the business do for each?**

- Segment 0, late-night big spenders (338 customers): about 5 orders a month, the highest basket (INR 647) and 40% of orders late at night. Action: offer late-night delivery guarantees and premium restaurant bundles, and make sure enough riders are on shift at night.
- Segment 1, occasional low spenders (842 customers): about 3 orders a month and a small basket (INR 281). Action: send a re-engagement offer, such as a small discount on the second order of the week, to raise the order frequency.
- Segment 2, frequent promo hunters (620 customers): about 9 orders a month and 45% of orders use a promo. Action: give a loyalty programme with a fixed benefit instead of constant coupons, so we do not lose margin on every order.

**3: What does PCA show, and what is one limitation?**

The first two components keep 93.87% of the variance, so a 2D picture shows the three groups well, but 3 components are needed to reach 95%. A limitation is that each component is a mixture of the original columns, so it is harder to explain in business terms than "orders per month". PCA also only captures straight-line patterns, so it can miss curved or more complex structure in the data.