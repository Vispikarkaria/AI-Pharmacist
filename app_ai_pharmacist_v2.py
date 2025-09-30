#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Pharmacist — Streamlit + LangGraph (compact: 7 nodes, TREE + LOOP)
RAG-first • report-aware • OCR • env/placeholder API key

Graph (7 nodes):
retrieve → safety → experts_fanout → expert_merge → draft → ugfr_loop → gatekeeper → END

- TREE: experts_fanout (marker) → expert_merge (aggregates efficacy/safety/cost)
- LOOP: ugfr_loop runs a for-range UGFR cycle (map→focused retrieve→refine→verify)
- Keeps: PNG plot of compiled graph; Doctor report upload & OCR
Educational use only. Not medical advice.
"""

from __future__ import annotations

import os, re, io, tempfile, json
from typing import List, Dict, Any, Optional, TypedDict, Tuple, Set
import streamlit as st
import streamlit.components.v1 as components

# Vector store
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Loaders
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# OCR
from PIL import Image
import pytesseract

# PDF OCR fallback
try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except Exception:
    PDF2IMAGE_AVAILABLE = False

# LangGraph
from langgraph.graph import StateGraph, END

# OpenAI
from openai import OpenAI

# ========= Configuration =========
APP_NAME = "AI Pharmacist (compact • TREE+LOOP)"
DISCLAIMER = (
    "This tool summarizes information and is not a substitute for professional medical advice. "
    "For urgent or severe symptoms, seek in-person care immediately."
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # <-- set env var
OPENAI_API_KEY = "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"

VECTOR_DIR = os.path.join(os.getcwd(), "vector_store")
GRAPH_OUTPUT_DIR = os.path.join(os.getcwd(), "graph_outputs")
GRAPH_BASENAME = "ai_pharmacist_graph_compact"

RED_FLAG_PATTERNS = [
    r"\bchest pain\b",
    r"\btrouble breathing\b|\bshort(ness)? of breath\b",
    r"\bsigns? of stroke\b|\bfacial droop\b|\bslurred speech\b",
    r"\bsevere allergic reaction\b|\banaphylaxis\b|\bswelling of (the )?face\b|\bhives\b",
    r"\bblack (tarry )?stools\b|\bblood in (stool|vomit)\b",
    r"\bworst headache of (my|your) life\b",
    r"\bsuicidal (thoughts|ideation)\b",
]

MAX_LOOPS = 2
TARGET_SUPPORT = 0.75
UNCERTAINTY_CHECK = True

# ========= App State =========
class AppState(TypedDict):
    user_query: str
    report_text: str
    report_struct: Dict[str, Any]
    retrieved_docs: List[Dict[str, Any]]
    safe_hits: List[Dict[str, Any]]
    citations: List[str]
    red_flags: List[str]
    escalated: bool
    panel_outline: str
    draft_answer: str
    support_ratio: float
    answer: str
    trace: List[Dict[str, Any]]

# ========= Session-safe helpers =========
def get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        st.error("OPENAI_API_KEY not set. Export it in your environment.")
    return OpenAI(api_key=OPENAI_API_KEY)

def client_ss() -> OpenAI:
    c = st.session_state.get("client")
    if c is None:
        c = get_client()
        st.session_state["client"] = c
    return c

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
        st.error(f"Failed to load FAISS index: {e}")
        return None

def vectorstore_ss() -> Optional[FAISS]:
    vs = st.session_state.get("vectorstore")
    if vs is None:
        vs = load_vectorstore_or_none()
        st.session_state["vectorstore"] = vs
    return vs

def call_gpt(system_prompt: str, user_prompt: str, model: str = "gpt-4o", temperature: float = 0.2) -> str:
    client = client_ss()
    out = client.chat.completions.create(
        model=model, temperature=temperature,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}]
    )
    return out.choices[0].message.content.strip()

# ========= OCR & File ingest =========
def ocr_image_bytes(img_bytes: bytes, lang: str = "eng") -> str:
    try:
        img = Image.open(io.BytesIO(img_bytes))
        return pytesseract.image_to_string(img, lang=lang) or ""
    except Exception as e:
        st.warning(f"OCR failed: {e}")
        return ""

def read_reports(files: List[Any]) -> str:
    texts: List[str] = []
    for f in files or []:
        name = f.name
        lower = name.lower()
        tmp = None
        try:
            if lower.endswith((".png", ".jpg", ".jpeg")):
                out = ocr_image_bytes(f.read(), lang="eng")
                texts.append(out) if out.strip() else st.info(f"OCR produced no text for {name}.")
                continue
            suffix = ".pdf" if lower.endswith(".pdf") else (".txt" if lower.endswith(".txt") else "")
            if not suffix:
                st.info(f"Skipping unsupported file type: {name}"); continue
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                handle.write(f.read()); tmp = handle.name
            if lower.endswith(".pdf"):
                try:
                    pages = PyPDFLoader(tmp).load()
                    raw = "\n".join(p.page_content for p in pages if p.page_content)
                except Exception as e:
                    st.warning(f"PDF parse issue for {name}: {e}"); raw = ""
                if not raw.strip() and PDF2IMAGE_AVAILABLE:
                    try:
                        imgs = convert_from_path(tmp)
                        parts = []
                        for img in imgs:
                            bio = io.BytesIO(); img.save(bio, format="PNG")
                            parts.append(ocr_image_bytes(bio.getvalue(), lang="eng"))
                        raw = "\n".join([t for t in parts if t.strip()])
                        if raw.strip(): st.info(f"Used OCR on scanned PDF: {name}")
                    except Exception as e:
                        st.info(f"OCR for PDF {name} failed: {e}")
                texts.append(raw) if raw.strip() else st.info(f"No readable text in {name}.")
            elif lower.endswith(".txt"):
                try:
                    docs = TextLoader(tmp, encoding="utf-8").load()
                    raw = "\n".join(d.page_content for d in docs if d.page_content)
                    texts.append(raw) if raw.strip() else st.info(f"No readable text in {name}.")
                except Exception as e:
                    st.warning(f"TXT read issue for {name}: {e}")
        finally:
            if tmp and os.path.exists(tmp):
                try: os.remove(tmp)
                except Exception: pass
    return "\n\n".join([t for t in texts if t]).strip()

def extract_report_struct(report_text: str) -> Dict[str, Any]:
    if not report_text.strip(): return {}
    sys = ("You are a medical scribe. Extract key clinical details. "
           "Return STRICT JSON with keys: problems, current_meds, allergies, assessment, plan, vitals, labs.")
    usr = f"Doctor's report:\n\n{report_text[:18000]}\n\nReturn JSON only. No commentary."
    out = call_gpt(sys, usr, model="gpt-4o", temperature=0.0)
    try:
        data = json.loads(out)
    except Exception:
        m = re.search(r"\{.*\}", out, flags=re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
    defaults = {"problems": [], "current_meds": [], "allergies": [], "assessment": "", "plan": "", "vitals": {}, "labs": {}}
    for k, v in defaults.items():
        if k not in data: data[k] = v
        if k in ("problems","current_meds","allergies") and not isinstance(data[k], list): data[k] = [str(data[k])]
        if k in ("vitals","labs") and not isinstance(data[k], dict): data[k] = {}
        if k in ("assessment","plan") and not isinstance(data[k], str): data[k] = str(data[k])
    return data

# ========= Light RAG helpers =========
def build_augmented_query(user_q: str, rs: Dict[str, Any]) -> str:
    if not rs: return user_q
    def j(key, n): 
        v = rs.get(key, [])
        return ", ".join(v[:n]) if isinstance(v, list) else str(v)[:300]
    parts = [user_q]
    if rs.get("problems"): parts.append(f"Problems: {j('problems',8)}")
    if rs.get("current_meds"): parts.append(f"Current meds: {j('current_meds',8)}")
    if rs.get("allergies"): parts.append(f"Allergies: {j('allergies',6)}")
    if rs.get("assessment"): parts.append(f"Assessment: {str(rs.get('assessment'))[:280]}")
    if rs.get("plan"): parts.append(f"Plan: {str(rs.get('plan'))[:280]}")
    return "\n".join(parts)

def sim_search(vs: Optional[FAISS], query: str, k: int = 10, min_score: float = 0.10) -> List[Dict[str, Any]]:
    if not vs: return []
    results = vs.similarity_search_with_relevance_scores(query, k=k)
    out = []
    for doc, score in results:
        if score is None or float(score) < min_score: continue
        meta = dict(doc.metadata)
        meta["text"] = doc.page_content
        meta["score"] = float(score)
        out.append(meta)
    return out

def detect_red_flags(text: str) -> List[str]:
    return [pat for pat in RED_FLAG_PATTERNS if re.search(pat, text, re.IGNORECASE)]

# ====== Claims/verify helpers (very light) ======
DOSE_PAT = re.compile(r"\b(\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|mL|%|units|IU))\b", re.I)
DRUG_TOKEN = re.compile(r"\b([A-Z][a-z]{2,}(?:[-\s][A-Z][a-z]{2,}){0,2})\b")

def extract_claims(text: str) -> List[str]:
    sents = re.split(r"(?<=[\.\!\?])\s+", text or "")
    claims = []
    for s in sents:
        if DOSE_PAT.search(s) or re.search(r"\b(recommend|use|consider|option|avoid)\b", s, re.I):
            if DRUG_TOKEN.search(s): claims.append(s.strip())
    return claims[:30]

def supported_by_hits(claim: str, hits_text: str) -> bool:
    cl = set(re.findall(r"[a-z0-9%\.]+", claim.lower()))
    cl = {w for w in cl if len(w) > 2}
    ht = set(re.findall(r"[a-z0-9%\.]+", (hits_text or "").lower()))
    return len(cl & ht) >= 4

# ========= GRAPH NODES (7) =========
def n_retrieve(state: AppState) -> AppState:
    vs = vectorstore_ss()
    q = build_augmented_query(state["user_query"], state.get("report_struct", {}))
    hits = sim_search(vs, q, k=10, min_score=0.10)
    state["retrieved_docs"] = hits
    state["safe_hits"] = hits
    state["citations"] = [h.get("title") or h.get("source","doc") for h in hits]
    state["trace"].append({"node":"retrieve","hits_n":len(hits),"aug_q_preview":q[:240]})
    return state

def n_safety(state: AppState) -> AppState:
    combined = state["user_query"] + "\n" + state.get("report_text","")
    flags = detect_red_flags(combined)
    state["red_flags"] = flags
    state["escalated"] = bool(flags)
    state["trace"].append({"node":"safety","escalated":state["escalated"],"flags":flags})
    return state

def n_experts_fanout(state: AppState) -> AppState:
    # marker only, to show the TREE split conceptually
    state["trace"].append({"node":"experts_fanout","note":"fanout to efficacy/safety/cost (sequentialized)"})
    return state

def n_expert_merge(state: AppState) -> AppState:
    # compact "tree": three specialist calls then merge
    rs = state.get("report_struct", {})
    def expert(role, t):
        sys = f"You are a {role} specialist. Give 3-4 short bullets."
        usr = f"Q: {state['user_query']}\nPatient context (JSON): {json.dumps(rs)[:600]}"
        return call_gpt(sys, usr, temperature=t)
    eff = expert("efficacy", 0.25)
    saf = expert("safety (contraindications & DDIs)", 0.25)
    cst = expert("cost/formulary (US access & generics)", 0.35)
    sys = "Merge the three outlines into 5–7 bullets. Order: safety → efficacy → cost."
    usr = f"Efficacy:\n{eff}\n\nSafety:\n{saf}\n\nCost:\n{cst}"
    outline = call_gpt(sys, usr, temperature=0.2)
    state["panel_outline"] = outline
    state["trace"].append({"node":"expert_merge","outline_chars":len(outline)})
    return state

def n_draft(state: AppState) -> AppState:
    rs = state.get("report_struct") or {}
    hits = state.get("safe_hits") or []
    danger = ("CRITICAL: concerning symptoms detected — seek in-person care." if state.get("escalated") else "None.")
    report_overlay = ""
    if rs:
        report_overlay = (
            "From report:\n"
            f"- Problems: {', '.join(rs.get('problems', [])) or '—'}\n"
            f"- Current meds: {', '.join(rs.get('current_meds', [])) or '—'}\n"
            f"- Allergies: {', '.join(rs.get('allergies', [])) or '—'}"
        )
    if hits:
        ctx = "\n\n".join([f"[{(d.get('title') or d.get('source','doc'))}] {(d.get('text','')[:900])}" for d in hits[:8]])
        sys = ("You are a US pharmacist assistant. Use ONLY the RAG context. Be concise. Cite title names.")
        usr = f"""Q: {state['user_query']}

{report_overlay}

Panel outline:
{state.get('panel_outline','')}

RAG Context:
{ctx}

Safety: {danger}

Write sections:
1) Quick Take
2) Medicine Options
3) Precautions / When to seek care
4) Sources (titles)
"""
        draft = call_gpt(sys, usr, temperature=0.1)
    else:
        sys = "No RAG context. Provide general info (US). Avoid individualized Rx dosing. Label UNGROUNDED FALLBACK."
        usr = f"""Q: {state['user_query']}

{report_overlay}

Panel outline:
{state.get('panel_outline','')}

Sections:
1) Quick Take (state ungrounded)
2) Common Options
3) Precautions / When to seek care
4) How to add sources
"""
        draft = call_gpt(sys, usr, temperature=0.2)
    state["draft_answer"] = draft
    state["trace"].append({"node":"draft","draft_chars":len(draft)})
    return state

def n_ugfr_loop(state: AppState) -> AppState:
    """Small for-loop: map → focused retrieve → refine → verify; stop if supported."""
    vs = vectorstore_ss()
    draft = state.get("draft_answer","")
    hits = list(state.get("safe_hits") or [])
    loop_log = []
    for i in range(MAX_LOOPS):
        # map
        sents = re.split(r"(?<=[\.\!\?])\s+", draft or "")
        spans = []
        for s in sents:
            score = 0
            if re.search(r"\b(q\d+h|bid|tid|qid|qhs|qod|prn)\b", s, re.I): score += 1
            if re.search(r"\b(avoid|contraindicat\w*|not recommended|black box)\b", s, re.I): score += 2
            if DOSE_PAT.search(s): score += 2
            if score >= 2: spans.append(s[:180])
        # focused retrieve
        extra = []
        if vs and spans:
            for sp in spans[:6]:
                q = f"guidance / dose / warnings for: {sp}"
                extra.extend(sim_search(vs, q, k=3, min_score=0.08))
            # merge unique
            seen = {(h.get("title") or h.get("source","doc"), (h.get("text") or "")[:120]) for h in hits}
            for h in extra:
                key = (h.get("title") or h.get("source","doc"), (h.get("text") or "")[:120])
                if key not in seen:
                    hits.append(h); seen.add(key)
        # refine
        ctx = "\n\n".join([f"[{(d.get('title') or d.get('source','doc'))}] {(d.get('text','')[:800])}" for d in hits[:10]])
        sys_r = "Refine using ONLY the context; fix dose/frequency/contraindication; if unclear, say 'see label'."
        usr_r = f"Current answer:\n{draft[:5000]}\n\nFocused context:\n{ctx}"
        draft = call_gpt(sys_r, usr_r, temperature=0.1)
        # verify
        claims = extract_claims(draft)
        hits_text = "\n".join([h.get("text","") for h in hits])
        unsupported = [c for c in claims if not supported_by_hits(c, hits_text)]
        support = 0.0 if not claims else (1.0 - len(unsupported)/len(claims))
        loop_log.append({"iter": i+1, "spans_n": len(spans), "extra_hits": len(extra), "claims": len(claims), "support": round(support,3)})
        if support >= TARGET_SUPPORT:
            state["support_ratio"] = round(support,3)
            break
        state["support_ratio"] = round(support,3)

    state["draft_answer"] = draft
    state["safe_hits"] = hits
    state["trace"].append({"node":"ugfr_loop","loop":loop_log,"final_support":state.get("support_ratio",0.0)})
    return state

def n_gatekeeper(state: AppState) -> AppState:
    hits_n = len(state.get("safe_hits") or [])
    support = float(state.get("support_ratio", 0.0))
    final = state.get("draft_answer","")
    notes = []
    if state.get("escalated"):
        notes.append("⚠️ Concerning symptoms — seek in-person care. If severe, call emergency services.")
    if hits_n == 0:
        notes.append("🔎 No sources found. Add authoritative PDFs (DailyMed, AHFS, DiPiro) and rebuild the index.")
    if hits_n > 0 and support < 0.6:
        notes.append("📚 Some statements may be weakly supported; consider adding the specific label/guideline.")
    if notes:
        final = "**Safety/Provenance Notes**\n- " + "\n- ".join(notes) + "\n\n" + final
    state["answer"] = final
    state["trace"].append({"node":"gatekeeper","hits_n":hits_n,"support":support})
    return state

# ========= Graph build (7 nodes) =========
def make_graph():
    g = StateGraph(AppState)
    g.add_node("retrieve", n_retrieve)
    g.add_node("safety", n_safety)
    g.add_node("experts_fanout", n_experts_fanout)  # TREE marker
    g.add_node("expert_merge", n_expert_merge)      # TREE merge
    g.add_node("draft", n_draft)
    g.add_node("ugfr_loop", n_ugfr_loop)            # for-loop inside
    g.add_node("gatekeeper", n_gatekeeper)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "safety")
    g.add_edge("safety", "experts_fanout")
    g.add_edge("experts_fanout", "expert_merge")
    g.add_edge("expert_merge", "draft")
    g.add_edge("draft", "ugfr_loop")
    g.add_edge("ugfr_loop", "gatekeeper")
    g.add_edge("gatekeeper", END)
    return g.compile()

# ========= Graph plotting (PNG + Mermaid if available) =========
def save_compiled_graph_assets(app, output_dir: str = GRAPH_OUTPUT_DIR, basename: str = GRAPH_BASENAME) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    out: Dict[str, Any] = {}
    try:
        if hasattr(app.get_graph(), "draw_png"):
            png_bytes = app.get_graph().draw_png()
            png_path = os.path.join(output_dir, f"{basename}.png")
            with open(png_path, "wb") as f: f.write(png_bytes)
            out["png"] = png_path; out["png_bytes"] = png_bytes
        else:
            out["png_error"] = "draw_png() not available."
    except Exception as e:
        out["png_error"] = f"draw_png failed: {e}"
    try:
        if hasattr(app.get_graph(), "draw_mermaid"):
            mmd = app.get_graph().draw_mermaid()
            mmd_path = os.path.join(output_dir, f"{basename}.mmd")
            with open(mmd_path, "w", encoding="utf-8") as f: f.write(mmd)
            out["mmd"] = mmd_path; out["mermaid_text"] = mmd
        else:
            out["mmd_error"] = "draw_mermaid() not available."
    except Exception as e:
        out["mmd_error"] = f"draw_mermaid failed: {e}"
    return out

def graph_view():
    with st.expander("🗺️ View LangGraph diagram"):
        saved = st.session_state.get("graph_paths") or {}
        if "png_bytes" in saved:
            st.image(saved["png_bytes"], caption="LangGraph (PNG)")
        elif saved.get("png") and os.path.exists(saved["png"]):
            st.image(saved["png"], caption="LangGraph (PNG)")
        else:
            if "png_error" in saved: st.warning(saved["png_error"])
        if "mermaid_text" in saved:
            components.html(f"""
                <div class="mermaid">{saved['mermaid_text']}</div>
                <script type="module">
                  import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
                  mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
                </script>
            """, height=520, scrolling=True)
        elif "mmd_error" in saved:
            st.caption(saved["mmd_error"])
        if "png" in saved: st.write(f"PNG saved: `{saved['png']}`")
        if "mmd" in saved: st.write(f"Mermaid saved: `{saved['mmd']}`")
        if "error" in saved: st.error(saved["error"])

# ========= UI =========
def init_app():
    st.set_page_config(page_title=APP_NAME, page_icon="💊", layout="wide")
    # idempotent
    client_ss(); vectorstore_ss()
    if "graph" not in st.session_state:
        st.session_state["graph"] = make_graph()
    if "graph_paths" not in st.session_state:
        try:
            st.session_state["graph_paths"] = save_compiled_graph_assets(
                st.session_state["graph"], GRAPH_OUTPUT_DIR, GRAPH_BASENAME
            )
        except Exception as e:
            st.session_state["graph_paths"] = {"error": str(e)}
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "report_text" not in st.session_state:
        st.session_state["report_text"] = ""
    if "report_struct" not in st.session_state:
        st.session_state["report_struct"] = {}
    if not OPENAI_API_KEY:
        st.error("Set OPENAI_API_KEY in your environment.")

def header():
    st.title("💊 " + APP_NAME)
    st.info(DISCLAIMER)
    if vectorstore_ss() is None:
        st.warning("No vector store at ./vector_store. I can answer in UNGROUNDED FALLBACK mode; add PDFs and rebuild index for grounded answers.")

    with st.expander("📄 Upload doctor's report (PDF/TXT/PNG/JPG) — optional"):
        uploaded = st.file_uploader("Upload one or more reports", type=["pdf","txt","png","jpg","jpeg"], accept_multiple_files=True)
        c1, c2 = st.columns([1,1])
        with c1:
            if st.button("Analyze report"):
                text = read_reports(uploaded)
                st.session_state["report_text"] = text
                if text:
                    with st.spinner("Extracting problems/meds/allergies…"):
                        st.session_state["report_struct"] = extract_report_struct(text) or {}
                    st.success("Report analyzed.") if st.session_state["report_struct"] else st.info("Could not extract structured data.")
                else:
                    st.info("No readable text found.")
        with c2:
            if st.button("Clear report"):
                st.session_state["report_text"] = ""
                st.session_state["report_struct"] = {}
                st.success("Cleared.")

    if st.session_state.get("report_struct"):
        rs = st.session_state["report_struct"]
        with st.container(border=True):
            st.markdown("**Report summary (extracted):**")
            st.markdown(f"- **Problems:** {', '.join(rs.get('problems', [])) or '—'}")
            st.markdown(f"- **Current meds:** {', '.join(rs.get('current_meds', [])) or '—'}")
            st.markdown(f"- **Allergies:** {', '.join(rs.get('allergies', [])) or '—'}")
            if rs.get("assessment"):
                st.markdown(f"- **Assessment:** {str(rs.get('assessment'))[:220]}{'…' if len(str(rs.get('assessment'))) > 220 else ''}")
            if rs.get("plan"):
                st.markdown(f"- **Plan:** {str(rs.get('plan'))[:220]}{'…' if len(str(rs.get('plan'))) > 220 else ''}")

def chat():
    for role, content in st.session_state["messages"]:
        with st.chat_message(role):
            st.markdown(content)

    user_q = st.chat_input("Ask about a medicine or therapy (US focus)…")
    if not user_q: return
    st.session_state["messages"].append(("user", user_q))

    init_state: AppState = {
        "user_query": user_q,
        "report_text": st.session_state.get("report_text",""),
        "report_struct": st.session_state.get("report_struct", {}),
        "retrieved_docs": [], "safe_hits": [], "citations": [],
        "red_flags": [], "escalated": False,
        "panel_outline": "", "draft_answer": "",
        "support_ratio": 0.0, "answer": "", "trace": [],
    }

    with st.chat_message("assistant"):
        with st.spinner("Thinking with TREE + LOOP…"):
            result = st.session_state["graph"].invoke(init_state)
        st.markdown(result.get("answer") or "Sorry, I couldn't generate a response.")
        cits = result.get("citations", [])
        if cits: st.markdown("**Sources:** " + ", ".join(sorted(set(cits))))
        with st.expander("Trace"):
            st.json(result.get("trace", []))

    st.session_state["messages"].append(("assistant", result.get("answer") or "(no answer)"))

# ========= Main =========
def main():
    init_app()
    header()
    graph_view()
    chat()

if __name__ == "__main__":
    main()
