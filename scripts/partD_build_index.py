import json
import os

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

np.random.seed(42)
docs = json.load(open("data/help_center.json", encoding="utf-8"))
indexed = [f"{d['doc_id']}: {d['text']}" for d in docs]      # the string every retriever uses

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(indexed, normalize_embeddings=True)
assert vectors.shape[1] == 384
assert np.abs(np.linalg.norm(vectors, axis=1) - 1).max() < 1e-6

# is splitting needed? measure the longest text and the longest indexed string
longest_text = max(len(d["text"]) for d in docs)
longest_indexed = max(len(s) for s in indexed)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
assert all(len(splitter.split_text(d["text"])) == 1 for d in docs)
assert all(len(splitter.split_text(s)) == 1 for s in indexed)

# persisted Chroma collection with COSINE distance
client = chromadb.PersistentClient(path="chroma_store")
if "help_center" in [c.name for c in client.list_collections()]:
    client.delete_collection("help_center")
try:
    col = client.create_collection("help_center", configuration={"hnsw": {"space": "cosine"}})
except Exception:
    col = client.create_collection("help_center", metadata={"hnsw:space": "cosine"})
col.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(), documents=indexed,
        metadatas=[{"category": d["doc_id"].split("-")[1]} for d in docs])

query = "I want my money back for a cancelled order"
q_vec = model.encode([query], normalize_embeddings=True)
res = col.query(query_embeddings=q_vec.tolist(), n_results=3, where={"category": "RF"})

lines = ["## Retrieval index", "",
         f"- Documents: {len(docs)}. Each is indexed as the string \"<doc_id>: <text>\".",
         f"- Embedding model: all-MiniLM-L6-v2, {vectors.shape[1]} dimensions, normalised; "
         f"every vector has unit length (checked to within 1e-6).",
         f"- Longest policy text alone: {longest_text} characters. "
         f"Longest indexed string: {longest_indexed} characters.",
         "- A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks "
         "(asserted for both the text alone and the indexed string).",
         f"- Chroma collection 'help_center' (cosine distance), count = {col.count()}.", "",
         f"Metadata-filtered query (category RF only): \"{query}\"", "",
         "| doc_id | similarity (1 - cosine distance) |", "|---|---|"]
lines += [f"| {i} | {1 - d:.4f} |" for i, d in zip(res["ids"][0], res["distances"][0])]

os.makedirs("reports/partD_parts", exist_ok=True)
with open("reports/partD_parts/1_index.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))