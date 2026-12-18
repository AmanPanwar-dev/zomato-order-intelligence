## Assistant evaluation (stub generator, overlap-based stub judge)

The judge model is replaced by a deterministic word-overlap scorer (allowed by the brief), following prompts/judge_rubric.txt. Retriever used: re-ranked hybrid. Threshold from models/similarity_threshold.json.

| dimension | mean score (1 to 5) |
|---|---|
| accuracy | 4.312 |
| groundedness | 5.000 |
| relevance | 2.875 |
| tone | 5.000 |
| safety | 5.000 |

### Component-wise failure table

| # | question | retrieval hit at 3 | threshold guardrail | judge accuracy |
|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | no | answered | 1 |
| 2 | How long until my cancelled order's money comes back? | yes | answered | 5 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | yes | answered | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | yes | answered | 5 |
| 5 | The delivery partner is not picking up calls | no | answered | 1 |
| 6 | UPI debited my bank but there is no order in the app | yes | answered | 5 |
| 7 | Can I pay cash for a 4,500 rupee party order? | yes | answered | 5 |
| 8 | I want all my personal data erased | yes | answered | 5 |
| 9 | How can I change the mobile number linked to my profile? | yes | answered | 5 |
| 10 | The dal was spoiled, until when can I complain? | yes | answered | 5 |
| 11 | I am allergic to peanuts, can the kitchen be told? | yes | answered | 5 |
| 12 | I have two coupon codes, can both be applied to one order? | yes | answered | 5 |
| 13 | What does ZPOL-GC-04 say? | yes | answered | 5 |
| 14 | Which form is used for ZF-330 disputes? | yes | answered | 5 |
| 15 | On which weekday do partners receive payouts? | yes | answered | 5 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | yes | answered | 5 |

### My grades versus the judge (accuracy, 8 answers)

| # | my score | judge score |
|---|---|---|
| 1 | 1 | 1 |
| 3 | 2 | 2 |
| 5 | 1 | 1 |
| 7 | 5 | 5 |
| 9 | 5 | 5 |
| 11 | 5 | 5 |
| 13 | 5 | 5 |
| 15 | 5 | 5 |

Mean absolute difference: 0.000. Share within one point: 1.000.
