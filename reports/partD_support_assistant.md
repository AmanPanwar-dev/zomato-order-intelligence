# Part D: support assistant

## Retrieval index

- Documents: 18. Each is indexed as the string "<doc_id>: <text>".
- Embedding model: all-MiniLM-L6-v2, 384 dimensions, normalised; every vector has unit length (checked to within 1e-6).
- Longest policy text alone: 130 characters. Longest indexed string: 142 characters.
- A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks (asserted for both the text alone and the indexed string).
- Chroma collection 'help_center' (cosine distance), count = 18.

Metadata-filtered query (category RF only): "I want my money back for a cancelled order"

| doc_id | similarity (1 - cosine distance) |
|---|---|
| ZPOL-RF-02 | 0.6027 |
| ZPOL-RF-03 | 0.5674 |
| ZPOL-RF-01 | 0.4439 |

## Retrieval strategies on the 16 golden questions

Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2. BM25 tokeniser: re.findall(r"[a-z0-9]+"). Fusion constant k = 60. Rank of the expected document in the top 10 (miss = not in top 10).

| # | question | expected | dense | BM25 | hybrid | re-ranked |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 7 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| retriever | Hit Rate at 3 | MRR |
|---|---|---|
| dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| hybrid | 0.8750 | 0.7763 |
| re-ranked | 0.8750 | 0.8620 |

## What I noticed (Part D)

**1: Why is each help-centre rule kept as one chunk?**

The longest policy text is 130 characters, and the longest indexed string (doc_id plus text) is 142 characters. A splitter with chunk size 300 leaves all 18 documents as single chunks. Each rule is one complete sentence, so splitting it would separate a condition from its result, for example the time limit from the refund. The doc_id is part of the indexed string because customers quote policy codes such as ZPOL-GC-04, and the code must be searchable..

**2: Where did retrievers fail, and why?**

Hit Rate at 3 and MRR were 0.8125 and 0.8104 for dense, 0.7500 and 0.6224 for BM25, 0.8750 and 0.7763 for hybrid, and 0.8750 and 0.8620 for the re-ranked list, so I use the re-ranked retriever. For "What does ZPOL-GC-04 say?" dense put the right rule at rank 10, because an embedding does not understand an exact code, while BM25 put it at rank 1. This was a missing exact term, and BM25 (and so hybrid and the re-ranker) fixes it. For "The delivery partner is not picking up calls" no retriever got the right rule into the top 3 (dense 5, BM25 miss, hybrid 9, re-ranked 6). The question says "delivery partner" and the rule says "rider", so it is a vocabulary mismatch. A query rewrite or an alias list (delivery partner = rider) would fix it.
