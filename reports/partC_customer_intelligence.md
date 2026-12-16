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

## What I noticed (segments)

**1: Which K did I choose, and why?**

I chose K = 3. The within-cluster sum of squares drops sharply from 3587.0 at K = 2 to 900.6 at K = 3, and after that it falls only slowly (811.8 at K = 4), so the elbow is at 3. The Dunn index agrees: it is highest at K = 3 (0.3342) and falls to about 0.01 for K = 4 and above, which means that with more clusters, groups get very close to each other. Both measures point to three customer groups.
