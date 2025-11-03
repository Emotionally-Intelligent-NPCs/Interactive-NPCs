# chunker.py
import os, re

def simple_chunk(text, max_chars=500):
    parts = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 <= max_chars:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks

def build_documents(data_folder="data"):
    docs = []
    for fname in os.listdir(data_folder):
        path = os.path.join(data_folder, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = simple_chunk(text)
        for i, c in enumerate(chunks):
            docs.append({"id": f"{fname}_{i}", "text": c, "source": fname})
    return docs

if __name__ == "__main__":
    docs = build_documents()
    for d in docs:
        print(d["id"], "-", d["text"])
