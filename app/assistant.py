import json
import re

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

REFUSAL = "I don't have information about that. Please contact support."
_state = {}


def _load():
    if _state:
        return _state
    docs = json.load(open("data/help_center.json", encoding="utf-8"))
    ids = [d["doc_id"] for d in docs]
    indexed = [f"{d['doc_id']}: {d['text']}" for d in docs]
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    try:
        cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        cross = None
    try:
        col = chromadb.PersistentClient(path="chroma_store").get_collection("help_center")
    except Exception:
        col = None                      # store missing: every question will be refused
    _state.update(
        docs={d["doc_id"]: d["text"] for d in docs}, ids=ids, indexed=indexed, embedder=embedder,
        vecs=embedder.encode(indexed, normalize_embeddings=True), cross=cross, col=col,
        bm25=BM25Okapi([_tokens(s) for s in indexed]),
        threshold=json.load(open("models/similarity_threshold.json"))["threshold"])
    return _state


def _tokens(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def retrieve(question, k=10):
    """Dense + BM25, fused with reciprocal rank fusion (k = 60), re-ordered by the cross-encoder."""
    s = _load()
    sims = s["vecs"] @ s["embedder"].encode([question], normalize_embeddings=True)[0]
    dense = [s["ids"][i] for i in np.argsort(-sims)[:k]]
    sc = s["bm25"].get_scores(_tokens(question))
    kw = [s["ids"][i] for i in np.argsort(-sc) if sc[i] > 0][:k]
    fused = {}
    for ranking in (dense, kw):
        for r, d in enumerate(ranking, 1):
            fused[d] = fused.get(d, 0) + 1 / (60 + r)
    top = sorted(fused, key=lambda d: -fused[d])[:k]
    if s["cross"] is None:
        return top
    scores = s["cross"].predict([(question, s["indexed"][s["ids"].index(d)]) for d in top])
    return [top[i] for i in np.argsort(-scores)]


def top_similarity(question):
    s = _load()
    if s["col"] is None:
        return 0.0
    q = s["embedder"].encode([question], normalize_embeddings=True).tolist()
    return 1 - s["col"].query(query_embeddings=q, n_results=1)["distances"][0][0]


def build_prompt(question, context):
    return open("prompts/rag_answer.txt", encoding="utf-8").read().format(context=context, question=question)


def answer(question):
    """Stub generator: the top retrieved policy text, returned verbatim."""
    s = _load()
    sim = top_similarity(question)
    if sim < s["threshold"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "similarity": sim, "ranking": []}
    ranking = retrieve(question)
    best = ranking[0]
    prompt = build_prompt(question, f"{best}: {s['docs'][best]}")   # what a real model would receive
    return {"answer": s["docs"][best], "refused": False, "sources": [best], "similarity": sim,
            "ranking": ranking, "prompt": prompt}