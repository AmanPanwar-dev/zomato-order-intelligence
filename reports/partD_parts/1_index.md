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
