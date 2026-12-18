## Similarity-threshold guardrail

Refusal text: I don't have information about that. Please contact support.

| threshold | golden answered | out-of-scope refused | combined correct behaviour |
|---|---|---|---|
| 0.25 | 1.0000 | 0.6250 | 0.8750 |
| 0.30 | 1.0000 | 0.6250 | 0.8750 |
| 0.35 | 0.8125 | 0.6250 | 0.7500 |
| 0.40 | 0.7500 | 0.8750 | 0.7917 |
| 0.45 | 0.6875 | 1.0000 | 0.7917 |
| 0.50 | 0.3750 | 1.0000 | 0.5833 |

Chosen threshold: **0.25** (combined 0.8750).

Top similarity per out-of-scope question:

| question | type | top similarity |
|---|---|---|
| Do you deliver to London? | near | 0.3789 |
| Can I order from a restaurant that is not listed on the app? | near | 0.4184 |
| What is the calorie count of your butter chicken? | near | 0.1416 |
| Do you offer a subscription plan for monthly meal boxes? | near | 0.3840 |
| What is the capital of France? | far | 0.1180 |
| How do I fix a flat bicycle tyre? | far | 0.1070 |
| Who won the last cricket world cup? | far | 0.0670 |
| Explain how photosynthesis works. | far | 0.0208 |
