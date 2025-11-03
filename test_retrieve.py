import faiss, pickle
from sentence_transformers import SentenceTransformer

# Load model, FAISS index & stored text
model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("faiss.index")
with open("meta.pkl", "rb") as f:
    texts = pickle.load(f)

# --- Search function ---
def retrieve(query, top_k=2):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    print("\n🔍 Query:", query)
    print("📄 Most relevant text:")
    for idx in I[0]:
        print("-", texts[idx])

# --- Try it ---
retrieve("What is the world of Aram?")
