## Fairness by city (cancel-risk model at the chosen threshold, test set)

Threshold: 0.57.

| city | orders | real cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5455 | 0.1608 | 0.1875 |
| Delhi | 450 | 25 | 0.1667 | 0.6000 | 0.1412 | 0.2000 |
| Hyderabad | 426 | 29 | 0.1854 | 0.6552 | 0.1511 | 0.2405 |
| Mumbai | 525 | 29 | 0.2133 | 0.6897 | 0.1855 | 0.1786 |
| Pune | 473 | 41 | 0.1839 | 0.5610 | 0.1481 | 0.2644 |

- Demographic parity difference (max - min selection rate): 0.0467
- Equal-opportunity difference (max - min true-positive rate): 0.1442
- Selection ratio (min / max): 0.7812 (FLAGGED, below 0.80)

## Human oversight policy (bands from the cost threshold 0.57 and an upper band at 0.75)

| band | action | orders per 1,000 | real cancellation rate | cost note |
|---|---|---|---|---|
| no action | no action | 812.3 | 0.032 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |
| proactive confirmation message | proactive confirmation message | 119.1 | 0.140 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |
| human support call | human support call | 68.6 | 0.335 | a call or message costs INR 15 each; a missed cancellation costs INR 120 |
