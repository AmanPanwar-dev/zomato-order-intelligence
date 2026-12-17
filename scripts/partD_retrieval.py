import json
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

np.random.seed(42)
docs = json.load(open("data/help_center.json", encoding="utf-8"))
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
ids = [d["doc_id"] for d in docs]
indexed = [f"{d['doc_id']}: {d['text']}" for d in docs]

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
doc_vecs = embedder.encode(indexed, normalize_embeddings=True)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokens(s) for s in indexed])
CROSS_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
try:
    cross = CrossEncoder(CROSS_NAME)
except Exception:
    cross = None


def dense(q, k=10):
    sims = doc_vecs @ embedder.encode([q], normalize_embeddings=True)[0]
    order = np.argsort(-sims)[:k]
    return [ids[i] for i in order], [float(sims[i]) for i in order]


def keyword(q, k=10):
    scores = bm25.get_scores(tokens(q))
    order = [i for i in np.argsort(-scores) if scores[i] > 0][:k]    # positive scores only
    return [ids[i] for i in order]


def hybrid(q, k=10, c=60):
    fused = {}
    for ranking in (dense(q)[0], keyword(q)):
        for rank, d in enumerate(ranking, 1):
            fused[d] = fused.get(d, 0) + 1 / (c + rank)
    return sorted(fused, key=lambda d: -fused[d])[:k]


def reranked(q, k=10):
    top = hybrid(q, k)
    if cross is None:                       # fallback: same as hybrid
        return top
    scores = cross.predict([(q, indexed[ids.index(d)]) for d in top])
    return [top[i] for i in np.argsort(-scores)]


methods = {"dense": lambda q: dense(q)[0], "BM25": keyword, "hybrid": hybrid, "re-ranked": reranked}
table, ranks = [], {m: [] for m in methods}
for g in golden:
    row = [g["question"], g["expected_doc_id"]]
    for m, fn in methods.items():
        result = fn(g["question"])
        r = result.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in result else None
        ranks[m].append(r)
        row.append(str(r) if r else "miss")
    table.append(row)


def hit3(rs):
    return sum(1 for r in rs if r and r <= 3) / len(rs)


def mrr(rs):
    return sum(1 / r if r else 0 for r in rs) / len(rs)


lines = ["## Retrieval strategies on the 16 golden questions", "",
         f"Cross-encoder: {CROSS_NAME if cross else 'not available, so row (d) equals row (c)'}. "
         "BM25 tokeniser: re.findall(r\"[a-z0-9]+\"). Fusion constant k = 60. "
         "Rank of the expected document in the top 10 (miss = not in top 10).", "",
         "| # | question | expected | dense | BM25 | hybrid | re-ranked |", "|---|---|---|---|---|---|---|"]
for n, row in enumerate(table, 1):
    lines.append(f"| {n} | {row[0]} | {row[1]} | " + " | ".join(row[2:]) + " |")
lines += ["", "| retriever | Hit Rate at 3 | MRR |", "|---|---|---|"]
for m in methods:
    lines.append(f"| {m} | {hit3(ranks[m]):.4f} | {mrr(ranks[m]):.4f} |")

with open("reports/partD_parts/2_retrieval.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))