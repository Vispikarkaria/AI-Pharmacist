#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Pharmacist — Streamlit + LangGraph 
(RAG-first • doctor report aware • OCR for images • permissive fallback • hardcoded API key)

New in this version:
- Accepts doctor's reports as PDF/TXT **and** images (PNG/JPEG).
- OCR for images via pytesseract; optional OCR for scanned PDFs if pdf2image present.
- Better JSON extraction robustness for report struct.

Educational use only. Not medical advice.
"""

from __future__ import annotations

import os
import re
import io
import tempfile
from typing import List, Dict, Any, Optional, TypedDict

import streamlit as st

# RAG
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# For report ingestion
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.docstore.document import Document

# OCR (images)
from PIL import Image
import pytesseract

# Optional OCR for scanned PDFs
try:
    from pdf2image import convert_from_path  # requires poppler
    PDF2IMAGE_AVAILABLE = True
except Exception:
    PDF2IMAGE_AVAILABLE = False

# LangGraph
from langgraph.graph import StateGraph, END

# OpenAI (official)
from openai import OpenAI

# ========= Configuration =========
APP_NAME = "AI Pharmacist (RAG-first • US medicines • OCR report-aware)"
DISCLAIMER = (
    "This tool summarizes information and is not a substitute for professional medical advice. "
    "For urgent or severe symptoms, seek in-person care immediately."
)

# HARD-CODED API KEY (per your request)
OPENAI_API_KEY = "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"

# Vector store folder (must already contain index.faiss and index.pkl built from your books)
VECTOR_DIR = os.path.join(os.getcwd(), "vector_store")

# Safety patterns (minimal)
RED_FLAG_PATTERNS = [
    r"\bchest pain\b",
    r"\btrouble breathing\b|\bshort(ness)? of breath\b",
    r"\bsigns? of stroke\b|\bfacial droop\b|\bslurred speech\b",
    r"\bsevere allergic reaction\b|\banaphylaxis\b|\bswelling of (the )?face\b|\bhives\b",
    r"\bblack (tarry )?stools\b|\bblood in (stool|vomit)\b",
    r"\bworst headache of (my|your) life\b",
    r"\bsuicidal (thoughts|ideation)\b",
]

# ========= App State =========
class AppState(TypedDict):
    user_query: str
    retrieved_docs: List[Dict[str, Any]]
    red_flags: List[str]
    escalated: bool
    citations: List[str]
    answer: str
    trace: List[Dict[str, Any]]
    report_text: str
    report_struct: Dict[str, Any]

# ========= Helpers =========
def get_client() -> OpenAI:
    return OpenAI(api_key=OPENAI_API_KEY)

def embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-large", api_key=OPENAI_API_KEY)

def load_vectorstore_or_none() -> Optional[FAISS]:
    faiss_idx = os.path.join(VECTOR_DIR, "index.faiss")
    meta_pkl = os.path.join(VECTOR_DIR, "index.pkl")
    if not (os.path.exists(faiss_idx) and os.path.exists(meta_pkl)):
        return None
    try:
        return FAISS.load_local(VECTOR_DIR, embeddings(), allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Failed to load FAISS index from {VECTOR_DIR}: {e}")
        return None

def sim_search(vs: FAISS, query: str, k: int = 12, min_score: float = 0.10) -> List[Dict[str, Any]]:
    results = vs.similarity_search_with_relevance_scores(query, k=k)
    out = []
    for doc, score in results:
        if score is None:
            continue
        if float(score) < min_score:
            continue
        meta = dict(doc.metadata)
        meta["text"] = doc.page_content
        meta["score"] = float(score)
        out.append(meta)
    return out

def detect_red_flags(text: str) -> List[str]:
    flags = []
    for pat in RED_FLAG_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            flags.append(pat)
    return flags

def call_gpt(client: OpenAI, system_prompt: str, user_prompt: str, model: str = "gpt-4o", temperature: float = 0.2) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "system", "content": system_prompt},{"role": "user", "content": user_prompt}],
    )
    return resp.choices[0].message.content.strip()

# ========= OCR & Report Ingestion =========
def ocr_image_bytes(img_bytes: bytes, lang: str = "eng") -> str:
    try:
        img = Image.open(io.BytesIO(img_bytes))
        txt = pytesseract.image_to_string(img, lang=lang)
        return txt or ""
    except Exception as e:
        st.warning(f"OCR failed: {e}")
        return ""

def read_reports(files: List[Any]) -> str:
    """
    Read uploaded PDFs/TXTs/Images into a single text blob.
    - PDF: try native text via PyPDFLoader; if empty and pdf2image available, OCR pages.
    - TXT: read directly.
    - PNG/JPG/JPEG: OCR via pytesseract.
    """
    texts: List[str] = []
    for f in files or []:
        name = f.name
        lower = name.lower()
        # Save to temp file
        tmp = None
        try:
            if lower.endswith((".png", ".jpg", ".jpeg")):
                # OCR image directly from bytes
                img_bytes = f.read()
                out = ocr_image_bytes(img_bytes, lang="eng")
                if out.strip():
                    texts.append(out)
                else:
                    st.info(f"OCR produced no text for {name}.")
                continue

            # For PDFs/TXTs write to temp and use loaders
            suffix = ".pdf" if lower.endswith(".pdf") else (".txt" if lower.endswith(".txt") else "")
            if not suffix:
                st.info(f"Skipping unsupported file type: {name}")
                continue

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                handle.write(f.read())
                tmp = handle.name

            if lower.endswith(".pdf"):
                # First: try native text
                try:
                    pages = PyPDFLoader(tmp).load()
                    raw = "\n".join([p.page_content for p in pages if p.page_content])
                except Exception as e:
                    st.warning(f"PDF parse issue for {name}: {e}")
                    raw = ""

                # If no native text and pdf2image available, OCR each page
                if not raw.strip() and PDF2IMAGE_AVAILABLE:
                    try:
                        imgs = convert_from_path(tmp)  # requires poppler
                        page_texts = []
                        for img in imgs:
                            with io.BytesIO() as buf:
                                img.save(buf, format="PNG")
                                page_texts.append(ocr_image_bytes(buf.getvalue(), lang="eng"))
                        raw = "\n".join([t for t in page_texts if t.strip()])
                        if raw.strip():
                            st.info(f"Used OCR on scanned PDF: {name}")
                    except Exception as e:
                        st.info(f"Could not OCR scanned PDF {name}: {e}")

                if raw.strip():
                    texts.append(raw)
                else:
                    st.info(f"No readable text found in {name}.")

            elif lower.endswith(".txt"):
                try:
                    docs = TextLoader(tmp, encoding="utf-8").load()
                    raw = "\n".join([d.page_content for d in docs if d.page_content])
                    if raw.strip():
                        texts.append(raw)
                    else:
                        st.info(f"No readable text found in {name}.")
                except Exception as e:
                    st.warning(f"TXT read issue for {name}: {e}")

        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass

    return "\n\n".join([t for t in texts if t]).strip()

def extract_report_struct(client: OpenAI, report_text: str) -> Dict[str, Any]:
    """Use GPT to extract structured info from the doctor's report with robust JSON handling."""
    if not report_text.strip():
        return {}
    sys = (
        "You are a medical scribe. Extract key clinical details from the report. "
        "Return STRICT JSON with keys: problems (list), current_meds (list), allergies (list), "
        "assessment (string), plan (string), vitals (object if present), labs (object if present). "
        "If a field is unknown, return an empty list/string/object."
    )
    usr = f"Doctor's report:\n\n{report_text[:20000]}\n\nReturn JSON only. No commentary."
    out = call_gpt(client, sys, usr, model="gpt-4o", temperature=0.0)

    # Try strict JSON parse; if it fails, try to find a {...} block heuristically
    import json as _json
    try:
        data = _json.loads(out)
    except Exception:
        # Heuristic: find first { ... } block
        m = re.search(r"\{.*\}", out, flags=re.DOTALL)
        if not m:
            return {}
        try:
            data = _json.loads(m.group(0))
        except Exception:
            return {}

    defaults = {
        "problems": [], "current_meds": [], "allergies": [],
        "assessment": "", "plan": "", "vitals": {}, "labs": {}
    }
    for k, v in defaults.items():
        if k not in data:
            data[k] = v
        # type-normalize a bit
        if k in ("problems", "current_meds", "allergies") and not isinstance(data[k], list):
            data[k] = [str(data[k])]
        if k in ("vitals", "labs") and not isinstance(data[k], dict):
            data[k] = {}
        if k in ("assessment", "plan") and not isinstance(data[k], str):
            data[k] = str(data[k])
    return data

def build_augmented_query(user_q: str, report_struct: Dict[str, Any]) -> str:
    if not report_struct:
        return user_q
    problems = ", ".join(report_struct.get("problems", [])[:8])
    meds = ", ".join(report_struct.get("current_meds", [])[:8])
    allergies = ", ".join(report_struct.get("allergies", [])[:6])
    assessment = report_struct.get("assessment", "")
    plan = report_struct.get("plan", "")

    parts = [user_q]
    if problems:
        parts.append(f"Problems: {problems}")
    if meds:
        parts.append(f"Current meds: {meds}")
    if allergies:
        parts.append(f"Allergies: {allergies}")
    if assessment:
        parts.append(f"Assessment: {assessment[:300]}")
    if plan:
        parts.append(f"Plan: {plan[:300]}")
    return "\n".join(parts)

# ========= Nodes =========
def n_retrieve(state: AppState) -> AppState:
    vs = st.session_state["vectorstore"]
    augmented_q = build_augmented_query(state["user_query"], state.get("report_struct", {}))
    hits = sim_search(vs, augmented_q, k=12, min_score=0.10)
    state["retrieved_docs"] = hits
    state["citations"] = [d.get("title") or d.get("source", "doc") for d in hits]
    preview = []
    for h in hits[:3]:
        preview.append({
            "title": h.get("title") or h.get("source"),
            "score": round(h.get("score", 0.0), 3),
            "snippet": (h.get("text","")[:260] + "…")
        })
    state["trace"].append({
        "node": "retrieve",
        "hits_n": len(hits),
        "augmented_query": augmented_q[:400],
        "preview": preview
    })
    return state

def n_safety(state: AppState) -> AppState:
    combined = state["user_query"] + "\n" + state.get("report_text", "")
    flags = detect_red_flags(combined)
    state["red_flags"] = flags
    state["escalated"] = len(flags) > 0
    state["trace"].append({"node": "safety", "red_flags": flags, "escalated": state["escalated"]})
    return state

def n_answer(state: AppState) -> AppState:
    client: OpenAI = st.session_state["client"]

    danger = (
        "CRITICAL: Concerning symptoms detected. Seek in-person medical evaluation. If severe, call emergency services."
        if state.get("escalated") else "None."
    )

    report_overlay = ""
    if state.get("report_struct"):
        rs = state["report_struct"]
        report_overlay = (
            "From doctor's report (extracted):\n"
            f"- Problems: {', '.join(rs.get('problems', [])) or '—'}\n"
            f"- Current meds: {', '.join(rs.get('current_meds', [])) or '—'}\n"
            f"- Allergies: {', '.join(rs.get('allergies', [])) or '—'}\n"
            f"- Assessment: {(rs.get('assessment') or '')[:300]}\n"
            f"- Plan: {(rs.get('plan') or '')[:300]}"
        )

    # --- RAG-FIRST PATH ---
    if state.get("retrieved_docs"):
        ctx_snips = []
        for d in state.get("retrieved_docs", [])[:8]:
            txt = d.get("text", "")
            src = d.get("title", d.get("source", "doc"))
            ctx_snips.append(f"[{src}] {txt[:1200]}")
        ctx = "\n\n".join(ctx_snips)

        system_prompt = (
            "You are a US pharmacist assistant. Answer using ONLY the provided RAG context. "
            "Do not fabricate drugs, brands, or dosing. Recommend medicines available in the United States "
            "only if explicitly supported in the context. No diagnosis. Keep it concise with source titles."
        )
        user_prompt = f"""
Mode: RAG-GROUNDED

User question:
{state['user_query']}

{report_overlay if report_overlay else ""}

RAG Context:
{ctx}

Safety signals: {danger}

Instructions:
- Base every statement on the RAG context. If the context lacks a point, say so.
- If dosing exists in context, you may summarize it; otherwise, state that dosing is not available in the loaded sources.
- Consider allergies/current meds from the report when listing options; avoid options that clearly conflict with the report details if the context mentions such conflicts.
- End with a short "Sources" list using the titles in brackets.
"""
        reply = call_gpt(client, system_prompt, user_prompt, model="gpt-4o", temperature=0.1)
        state["answer"] = reply
        state["trace"].append({"node": "answer", "mode": "rag", "chars": len(reply)})
        return state

    # --- PERMISSIVE FALLBACK (UNGROUNDED) ---
    system_prompt = (
        "You are a careful US pharmacist assistant. No RAG context is available. "
        "Provide general pharmacist-style options that are commonly used and available in the USA, "
        "without diagnosis and without individualized prescription dosing. Prefer generics; include brand examples only if well-known. "
        "Take into account allergies/current meds from the doctor's report if present (avoid obvious conflicts in your general guidance). "
        "Be explicit that this section is NOT grounded in the user's library and that they should add authoritative sources."
    )
    user_prompt = f"""
Mode: UNGROUNDED FALLBACK (no matching sources were retrieved)

User question:
{state['user_query']}

{report_overlay if report_overlay else ""}

Safety signals: {danger}

Write sections:
1) Quick Take (clearly say this is ungrounded fallback)
2) Common US Medicine Options (generic names; brand examples ok; no individualized Rx dosing) — respect obvious allergies/med conflicts if mentioned
3) Precautions / When to seek care
4) How to ground this (which references to add to the vector store, e.g., AHFS, DiPiro, DailyMed for <drug>)
"""
    reply = call_gpt(client, system_prompt, user_prompt, model="gpt-4o", temperature=0.2)
    state["answer"] = reply
    state["trace"].append({"node": "answer", "mode": "fallback", "chars": len(reply)})
    return state

# ========= Graph =========
def make_graph():
    g = StateGraph(AppState)
    g.add_node("retrieve_agent", n_retrieve)
    g.add_node("safety_agent", n_safety)
    g.add_node("answer_agent", n_answer)
    g.set_entry_point("retrieve_agent")
    g.add_edge("retrieve_agent", "safety_agent")
    g.add_edge("safety_agent", "answer_agent")
    g.add_edge("answer_agent", END)
    return g.compile()

# ========= Streamlit App =========
def init_app():
    st.set_page_config(page_title=APP_NAME, page_icon="💊", layout="wide")
    if "boot" not in st.session_state:
        st.session_state["boot"] = True
        st.session_state["client"] = get_client()
        st.session_state["vectorstore"] = load_vectorstore_or_none()
        st.session_state["graph"] = make_graph()
        st.session_state["messages"] = []
        st.session_state["report_text"] = ""
        st.session_state["report_struct"] = {}

def header():
    st.title("💊 " + APP_NAME)
    st.info(DISCLAIMER)
    if st.session_state.get("vectorstore") is None:
        st.warning(
            "No vector store found in ./vector_store. I can still answer in UNGROUNDED FALLBACK mode, "
            "but you should add authoritative PDFs and rebuild the index for grounded answers."
        )

    # ===== Upload & analyze doctor's report =====
    with st.expander("📄 Upload doctor's report (PDF/TXT/PNG/JPG) — optional"):
        uploaded = st.file_uploader(
            "Upload one or more reports", 
            type=["pdf", "txt", "png", "jpg", "jpeg"], 
            accept_multiple_files=True
        )
        col1, col2 = st.columns([1,1])
        with col1:
            if st.button("Analyze report"):
                text = read_reports(uploaded)
                st.session_state["report_text"] = text
                if text:
                    with st.spinner("Extracting problems/meds/allergies…"):
                        struct = extract_report_struct(st.session_state["client"], text)
                    st.session_state["report_struct"] = struct or {}
                    if struct:
                        st.success("Report analyzed.")
                    else:
                        st.info("Could not extract structured data; will proceed without it.")
                else:
                    st.info("No readable text found in the uploaded files.")
        with col2:
            if st.button("Clear report"):
                st.session_state["report_text"] = ""
                st.session_state["report_struct"] = {}
                st.success("Cleared report data.")

    # Show a compact summary, if available
    if st.session_state.get("report_struct"):
        rs = st.session_state["report_struct"]
        with st.container(border=True):
            st.markdown("**Report summary (extracted):**")
            st.markdown(f"- **Problems:** {', '.join(rs.get('problems', [])) or '—'}")
            st.markdown(f"- **Current meds:** {', '.join(rs.get('current_meds', [])) or '—'}")
            st.markdown(f"- **Allergies:** {', '.join(rs.get('allergies', [])) or '—'}")
            if rs.get("assessment"):
                st.markdown(f"- **Assessment:** {rs.get('assessment')[:220]}{'…' if len(rs.get('assessment',''))>220 else ''}")
            if rs.get("plan"):
                st.markdown(f"- **Plan:** {rs.get('plan')[:220]}{'…' if len(rs.get('plan',''))>220 else ''}")

def chat():
    # replay chat
    for role, content in st.session_state["messages"]:
        with st.chat_message(role):
            st.markdown(content)

    user_q = st.chat_input("Ask about a medicine or therapy (US focus)…")
    if not user_q:
        return

    st.session_state["messages"].append(("user", user_q))

    init_state: AppState = {
        "user_query": user_q,
        "retrieved_docs": [],
        "red_flags": [],
        "escalated": False,
        "citations": [],
        "answer": "",
        "trace": [],
        "report_text": st.session_state.get("report_text",""),
        "report_struct": st.session_state.get("report_struct", {}),
    }

    with st.chat_message("assistant"):
        with st.spinner("Searching your library (and considering the doctor's report)…"):
            result = st.session_state["graph"].invoke(init_state)
        st.markdown(result["answer"] or "Sorry, I couldn't generate a response.")
        cits = result.get("citations", [])
        if cits:
            st.markdown("**Sources:** " + ", ".join(sorted(set(cits))))
        with st.expander("Trace"):
            st.json(result.get("trace", []))

    st.session_state["messages"].append(("assistant", result["answer"] or "(no answer)"))

def main():
    init_app()
    header()
    chat()

if __name__ == "__main__":
    main()
