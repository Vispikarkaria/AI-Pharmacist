# build_index.py
#!/usr/bin/env python3
import os, glob, json, re
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

GOLD = "gold_corpus"
VEC = "vector_store"

def main():
    os.makedirs(VEC, exist_ok=True)
    docs = []
    for p in sorted(glob.glob(os.path.join(GOLD, "*.txt"))):
        with open(p, "r", encoding="utf-8") as f:
            raw = f.read()
        title = None
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln: continue
            m = re.match(r"^Title\s*:\s*(.+)$", ln, re.I)
            if m:
                title = m.group(1).strip()
                break
        if title is None:
            title = os.path.splitext(os.path.basename(p))[0]
        body = re.sub(r"^Title\s*:.*?$", "", raw, flags=re.I|re.M).strip()
        docs.append(Document(page_content=body, metadata={"title": title}))

    emb = OpenAIEmbeddings(model="text-embedding-3-large")
    vs = FAISS.from_documents(docs, emb)
    vs.save_local(VEC)
    print("Built FAISS index -> vector_store/")

if __name__ == "__main__":
    main()
