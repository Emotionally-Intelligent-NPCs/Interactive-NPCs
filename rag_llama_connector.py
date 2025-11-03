# rag_llama_connector.py
# Single final script: loads FAISS/meta, gets RAG context, calls HF chat_completion, prints reply.

import os
import faiss, pickle, numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN missing in .env — add HF_TOKEN=hf_xxx")

# Init HF client (uses token from .env)
client = InferenceClient(model="mistralai/Mistral-7B-Instruct-v0.2", token=HF_TOKEN)

# Load index & metadata (created earlier)
index = faiss.read_index("faiss.index")
with open("meta.pkl", "rb") as f:
    meta = pickle.load(f)

# Embedder must match the one used when building the index
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_context(query: str, top_k: int = 3):
    qv = embedder.encode([query])
    D, I = index.search(np.array(qv).astype("float32"), top_k)
    results = [meta[i] for i in I[0]]
    return results

def build_messages(player_input: str, context_docs: list):
    # System prompt: instruct persona / constraints
    system = {
        "role": "system",
        "content": (
            "You are an NPC in a fantasy game. Stay in-character, be concise (<= 2 short paragraphs), "
            "do not invent facts beyond the provided context; if context is insufficient say so politely."
        )
    }

    # Context as an assistant/system content chunk (keeps model aware)
    context_text = "\n".join(f"- {d['text']}" for d in context_docs)
    assistant_context = {"role": "assistant", "content": f"Context:\n{context_text}"}

    # User message (player)
    user = {"role": "user", "content": f"Player: {player_input}\nReply as the NPC."}

    return [system, assistant_context, user]

def npc_reply(player_input: str, top_k: int = 3):
    docs = retrieve_context(player_input, top_k=top_k)
    messages = build_messages(player_input, docs)

    # call chat_completion (modern unified API)
    resp = client.chat_completion(
        messages=messages,
        max_tokens=150,
        temperature=0.7,
        top_p=0.9,
    )

    # safe extraction of text
    try:
        choice = resp.choices[0]
        msg = choice.message.get("content") if hasattr(choice, "message") else None
        if not msg:
            # fallback structure
            msg = choice["message"]["content"] if isinstance(choice, dict) else str(resp)
    except Exception:
        msg = str(resp)

    print("\n--- NPC Reply ---\n")
    print(msg.strip())
    print("\n-----------------\n")

if __name__ == "__main__":
    # Quick interactive test: change the string or call npc_reply from other code
    npc_reply("Hello there, who are you?")
