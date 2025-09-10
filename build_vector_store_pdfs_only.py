#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a pharmacist RAG vector store (FAISS) from ALL PDFs in ./books_pdfs
and save it to ./vector_store. Batches embeddings to avoid the 300k tokens/request cap.

Usage:
  export OPENAI_API_KEY="sk-..."   # required
  python build_vector_store_pdfs_only.py
"""

from __future__ import annotations
import os
import pathlib
from typing import List, Iterable, Tuple
from tqdm import tqdm

import tiktoken
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

# ----------- Config -----------
# ====== CONFIG ======
# Instead of requiring an environment variable, set your key here:
OPENAI_API_KEY = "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"

from openai import OpenAI
from langchain_openai import OpenAIEmbeddings

def get_client():
    if not OPENAI_API_KEY or not OPENAI_API_KEY.startswith("sk-"):
        raise RuntimeError("Please add your OpenAI API key string to OPENAI_API_KEY in this script.")
    return OpenAI(api_key=OPENAI_API_KEY)

def get_embeddings():
    if not OPENAI_API_KEY or not OPENAI_API_KEY.startswith("sk-"):
        raise RuntimeError("Please add your OpenAI API key string to OPENAI_API_KEY in this script.")
    return OpenAIEmbeddings(model="text-embedding-3-large", api_key=OPENAI_API_KEY)

# Later in your code:
# client = get_client()
# embeddings = get_embeddings()

BOOKS_DIR = "./books_pdfs"     # read all PDFs from here (recursively)
OUT_DIR = "./vector_store"     # save FAISS index here
CHUNK_SIZE = 800               # smaller chunks => fewer tokens per input
CHUNK_OVERLAP = 200
BATCH_SIZE = 64                # keep sum(tokens) per request well under 300k
EMBED_TOKEN_LIMIT = 2000       # truncate any chunk > this many tokens (defensive)
EMBED_MODEL = "text-embedding-3-large"
TIKTOKEN_MODEL_FOR_COUNT = "gpt-4o-mini"  # any modern model name works for counting


def require_api_key() -> None:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Please `export OPENAI_API_KEY='sk-...'` before running."
        )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)


def load_all_pdfs(root_dir: str) -> List[Document]:
    """Recursively load every PDF under root_dir; return a list of page Documents."""
    docs: List[Document] = []
    root = pathlib.Path(root_dir)
    if not root.exists():
        print(f"[WARN] Directory not found: {root_dir}")
        return docs

    pdf_paths = [p for p in root.rglob("*.pdf") if p.is_file()]
    if not pdf_paths:
        print(f"[WARN] No PDFs found under: {root_dir}")
        return docs

    print(f"[INFO] Found {len(pdf_paths)} PDF file(s) under {root_dir}")
    for path in tqdm(pdf_paths, desc="Loading PDFs"):
        try:
            pages = PyPDFLoader(str(path)).load()
            # Add minimal provenance
            for d in pages:
                d.metadata.setdefault("source", str(path))
                d.metadata.setdefault("title", path.stem)
            docs.extend(pages)
        except Exception as e:
            # Corrupt/odd PDFs will be skipped but others continue
            print(f"[WARN] Failed to load {path.name}: {e}")
    print(f"[INFO] Loaded {len(docs)} pages from PDFs")
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Chunked into {len(chunks)} segments (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def tiktoken_encode(text: str):
    enc = tiktoken.encoding_for_model(TIKTOKEN_MODEL_FOR_COUNT)
    return enc.encode(text)


def truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    ids = tiktoken_encode(text)
    if len(ids) <= max_tokens:
        return text
    enc = tiktoken.encoding_for_model(TIKTOKEN_MODEL_FOR_COUNT)
    return enc.decode(ids[:max_tokens])


def prepare_texts_and_metas(chunks: List[Document]) -> Tuple[List[str], List[dict]]:
    texts, metas = [], []
    for d in chunks:
        txt = d.page_content or ""
        # Defensive: truncate very long chunks to keep per-input tokens small
        safe_txt = truncate_text_to_tokens(txt, EMBED_TOKEN_LIMIT)
        texts.append(safe_txt)
        metas.append(d.metadata or {})
    return texts, metas


def batched(iterable: List, n: int) -> Iterable[List]:
    """Yield successive n-sized batches from iterable."""
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


def build_and_save_faiss_batched(chunks: List[Document], out_dir: str) -> None:
    if not chunks:
        print("[INFO] No content to index; aborting.")
        return

    texts, metas = prepare_texts_and_metas(chunks)
    emb = get_embeddings()

    os.makedirs(out_dir, exist_ok=True)

    vs = None
    total = len(texts)
    print(f"[INFO] Embedding in batches of {BATCH_SIZE} (total {total} chunks)…")

    for i, (t_batch, m_batch) in enumerate(
        tqdm(zip(batched(texts, BATCH_SIZE), batched(metas, BATCH_SIZE)),
             total=(total + BATCH_SIZE - 1)//BATCH_SIZE, desc="Embedding")):
        if vs is None:
            # First batch creates the index
            vs = FAISS.from_texts(t_batch, emb, metadatas=m_batch)
        else:
            vs.add_texts(t_batch, metadatas=m_batch)

    if vs is None:
        print("[INFO] No vectors created.")
        return

    vs.save_local(out_dir)
    print(f"[OK] Saved FAISS index to: {out_dir}/index.faiss and {out_dir}/index.pkl")


def main():
    require_api_key()
    pages = load_all_pdfs(BOOKS_DIR)
    chunks = chunk_documents(pages)
    build_and_save_faiss_batched(chunks, OUT_DIR)


if __name__ == "__main__":
    main()
