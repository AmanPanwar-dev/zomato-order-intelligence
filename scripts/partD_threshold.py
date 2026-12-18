import json

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

np.random.seed(42)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert sum(q["type"] == "near" for q in oos) >= 3 and sum(q["type"] == "far" for q in oos) >= 3

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="chroma_store").get_collection("help_center")


def top_similarity(q):
    res = col.query(query_embeddings=embedder.encode([q], normalize_embeddings=True).tolist(), n_results=1)
    return 1 - res["distances"][0][0]          # cosine collection: similarity = 1 - distance


g_sim = np.array([top_similarity(g["question"]) for g in golden])
o_sim = np.array([top_similarity(q["question"]) for q in oos])

lines = ["## Similarity-threshold guardrail", "",
         "Refusal text: I don't have information about that. Please contact support.", "",
         "| threshold | golden answered | out-of-scope refused | combined correct behaviour |", "|---|---|---|---|"]
best_t, best_score = None, -1
for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    answered = (g_sim >= t).mean()
    refused = (o_sim < t).mean()
    combined = ((g_sim >= t).sum() + (o_sim < t).sum()) / 24
    lines.append(f"| {t:.2f} | {answered:.4f} | {refused:.4f} | {combined:.4f} |")
    if combined > best_score + 1e-12:               # strict ">" keeps the lower threshold on ties
        best_t, best_score = t, combined
lines += ["", f"Chosen threshold: **{best_t:.2f}** (combined {best_score:.4f}).", "",
          "Top similarity per out-of-scope question:", "", "| question | type | top similarity |", "|---|---|---|"]
lines += [f"| {q['question']} | {q['type']} | {s:.4f} |" for q, s in zip(oos, o_sim)]
json.dump({"threshold": best_t}, open("models/similarity_threshold.json", "w"))

with open("reports/partD_parts/3_threshold.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))