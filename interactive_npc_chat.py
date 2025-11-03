import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Load FAISS index and metadata
index = faiss.read_index("faiss.index")
with open("meta.pkl", "rb") as f:
    meta = pickle.load(f)

# Embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize Hugging Face Inference Client
client = InferenceClient(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

# Retrieve top-k relevant context
def retrieve_context(query, k=2):
    query_emb = embedder.encode([query])
    _, idxs = index.search(query_emb, k)
    return "\n".join(meta[i]["text"] for i in idxs[0])

# Conversation memory
conversation_history = [
    {
        "role": "system",
        "content": (
            "You are Mira, a witty, kind-hearted, and slightly sarcastic shopkeeper "
            "in the fantasy town of Aram. Speak naturally as if talking to a traveler. "
            "Do NOT include 'Player:' lines or describe actions. Stay in character, "
            "keep replies short (2–4 sentences), and make your tone warm and conversational."
        )
    }
]

# NPC reply with memory
def npc_reply(user_input):
    context = retrieve_context(user_input)
    conversation_history.append({
        "role": "user",
        "content": f"Context:\n{context}\n\n{user_input}"
    })

    response = client.chat.completions.create(
        messages=conversation_history,
        max_tokens=200,
        temperature=0.8,
    )

    reply = response.choices[0].message["content"].strip()
    conversation_history.append({"role": "assistant", "content": reply})

    print(f"\n🧙 Mira:\n{reply}\n")

# Run chat
print("💬 Chat started! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("👋 Chat ended. Mira waves goodbye with a smirk.")
        break
    npc_reply(user_input)
