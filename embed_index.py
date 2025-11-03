# embed_index.py
from sentence_transformers import SentenceTransformer
import faiss, pickle
import numpy as np
from chunker import build_documents

print("Loading documents...")
documents = build_documents()

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast model

texts = [d["text"] for d in documents]
print("Creating embeddings (turning text into numbers)...")
embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

# normalize values so they compare fairly
faiss.normalize_L2(embeddings)

dim = embeddings.shape[1]
print("Building FAISS index with dimension =", dim)
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

print("Saving index and metadata...")
faiss.write_index(index, "faiss.index")
with open("meta.pkl", "wb") as f:
    pickle.dump(documents, f)

print("✅ Done! Total documents:", len(documents))
