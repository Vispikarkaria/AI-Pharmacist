#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Pharmacist — Streamlit + LangGraph (multi-agent RAG)
-------------------------------------------------------
A single-file Streamlit app that implements an "AI Pharmacist" using:
  • GPT-4o via the OpenAI API
  • LangGraph for a lightweight multi-agent workflow
  • Local RAG over uploaded PDFs (drug monographs / guidelines) using FAISS
  • Rule-based red-flag detection and interaction checks
  • Safety-first escalation to consult a clinician when appropriate

Install (example):
    pip install streamlit langgraph langchain langchain-openai langchain-community faiss-cpu pypdf tiktoken openai

Run:
    streamlit run app_ai_pharmacist.py

IMPORTANT
- This app provides general educational information only and is not a substitute for professional medical advice.
- For emergencies (e.g., chest pain, trouble breathing, stroke symptoms), call local emergency services immediately.
"""

from __future__ import annotations

import os
import re
import io
import json
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, TypedDict, Literal

import streamlit as st

# LangChain / RAG pieces
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

# LangGraph
from langgraph.graph import StateGraph, END

# OpenAI client (official)
from openai import OpenAI

# --------------- UI Theming ---------------

# ====== CONFIG ======
# Instead of requiring an environment variable, set your key here:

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

APP_NAME = "AI Pharmacist (Multi-Agent RAG)"
DISCLAIMER = (
    "This assistant provides general educational information and is **not** a substitute for professional medical advice, "
    "diagnosis, or treatment. It **does not** establish a pharmacist–patient relationship. "
    "Call emergency services immediately for severe symptoms (e.g., chest pain, trouble breathing, signs of stroke)."
)

# --------------- Red Flags & Knowledge ---------------
RED_FLAG_PATTERNS = [
    r"\bchest pain\b",
    r"\bshort(ness)? of breath\b|\btrouble breathing\b",
    r"\bsigns? of stroke\b|\bfacial droop\b|\bslurred speech\b|\bweakness on one side\b",
    r"\bsevere allergic reaction\b|\banaphylaxis\b|\bswelling of (the )?face\b|\bhives\b|\bdifficulty breathing\b",
    r"\bblack (tarry )?stools\b|\bblood in (stool|vomit)\b",
    r"\bhigh fever\b|\bfever over (102|103|104)",
    r"\bstiff neck\b.*\bfever\b",
    r"\bsevere (abdominal|stomach) pain\b",
    r"\bworst (headache|migraine) of (my|your) life\b",
    r"\bsuicidal (thoughts|ideation)\b",
    r"\bpregnan(t|cy)\b.*(bleeding|abdominal pain)",
    r"\bhead (injury|trauma)\b.*\bloss of consciousness\b",
]

# Minimal OTC knowledge base (fallback if no PDFs provided). Keep generic and safe.
FALLBACK_SNIPPETS = [
    Document(page_content=(
        "Acetaminophen (paracetamol) is commonly used for fever and mild to moderate pain. "
        "Adults: Follow the label; do not exceed 3,000 mg per day unless directed by a clinician. "
        "Avoid if you have severe liver disease or if drinking three or more alcoholic drinks daily. "
        "Seek care if pain or fever persists beyond a few days."
    ), metadata={"source": "fallback", "title": "Acetaminophen safety"}),
    Document(page_content=(
        "Ibuprofen and other NSAIDs can help with pain, fever, and inflammation. "
        "Take with food and water. Avoid in late pregnancy and in people with kidney disease, "
        "stomach ulcers, or bleeding risk unless advised by a clinician. "
        "If you take blood thinners or have heart/kidney issues, consult a clinician first."
    ), metadata={"source": "fallback", "title": "NSAID safety"}),
    Document(page_content=(
        "For colds and congestion, decongestants like pseudoephedrine may raise blood pressure and heart rate. "
        "People with hypertension, heart disease, or thyroid disease should consult a clinician before use. "
        "Antihistamines can cause drowsiness, especially first-generation types (e.g., diphenhydramine)."
    ), metadata={"source": "fallback", "title": "Cold/flu OTC notes"}),
    Document(page_content=(
        "Cough: Dextromethorphan can reduce cough. Avoid combining with MAOIs or certain antidepressants "
        "(risk of serotonin syndrome). If cough lasts more than 3 weeks, or is accompanied by fever, shortness of breath, "
        "chest pain, or blood, seek medical care."
    ), metadata={"source": "fallback", "title": "Cough remedies safety"}),
    Document(page_content=(
        "Heartburn: Antacids and H2 blockers (e.g., famotidine) can help. "
        "See a clinician for persistent symptoms, unintentional weight loss, trouble swallowing, "
        "or black stools."
    ), metadata={"source": "fallback", "title": "Heartburn basics"}),
]

# Common interaction heuristics (very small illustrative set; not a real interaction database)
INTERACTION_RULES = [
    {
        "pattern": r"\b(ibuprofen|naproxen|diclofenac|nsaid)s?\b.*\b(warfarin|apixaban|rivaroxaban|anticoagulant)s?\b",
        "message": "NSAIDs with anticoagulants may increase bleeding risk. Avoid unless advised by your clinician."
    },
    {
        "pattern": r"\b(acetaminophen|paracetamol)\b.*\b(alcohol|drinks?)\b",
        "message": "Acetaminophen plus regular alcohol use can raise liver risk. Keep doses conservative and consult a clinician if unsure."
    },
    {
        "pattern": r"\b(pseudoephedrine|phenylephrine|decongestant)s?\b.*\b(hypertension|high blood pressure|heart disease)\b",
        "message": "Decongestants may elevate blood pressure and heart rate. Consider alternatives and consult a clinician."
    },
    {
        "pattern": r"\b(dextromethorphan|dm)\b.*\b(ssri|snri|maoi|linezolid|triptan|antidepressant)\b",
        "message": "Potential serotonin syndrome risk with dextromethorphan plus certain antidepressants/MAOIs. Avoid or seek clinician guidance."
    },
    {
        "pattern": r"\b(diphenhydramine|doxylamine|chlorpheniramine)\b.*\b(older adult|elderly|falls|glaucoma|bph)\b",
        "message": "First-gen antihistamines can cause sedation, confusion, urinary retention, or worsen glaucoma. Use caution and consult a clinician."
    },
]

# --------------- LangGraph State ---------------
class PharmacistState(TypedDict):
    user_query: str
    mode: Literal["auto", "symptom_triage", "drug_info", "interaction_check"]
    retrieved_docs: List[Dict[str, Any]]
    triage: Dict[str, Any]
    red_flags: List[str]
    interaction_findings: List[str]
    answer: str
    citations: List[str]
    escalated: bool
    agent_trace: List[Dict[str, Any]]


# --------------- Utilities ---------------
def get_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def call_gpt(client: OpenAI, system_prompt: str, user_prompt: str, model: str = "gpt-4o", temperature: float = 0.2) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def build_vectorstore_from_uploads(files: List[Any], embeddings: OpenAIEmbeddings) -> Optional[FAISS]:
    """Build (or update) a FAISS store from uploaded PDFs/text files."""
    docs: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    for f in files:
        try:
            if f.name.lower().endswith(".pdf"):
                # Persist to a temp file path for PyPDFLoader
                tmp_path = os.path.join(st.session_state["kb_dir"], f.name)
                with open(tmp_path, "wb") as out:
                    out.write(f.read())
                loader = PyPDFLoader(tmp_path)
                pages = loader.load()
                docs.extend(splitter.split_documents(pages))
            else:
                txt_bytes = f.read()
                text = txt_bytes.decode("utf-8", errors="ignore")
                base = os.path.join(st.session_state["kb_dir"], f.name)
                with open(base, "w", encoding="utf-8") as out:
                    out.write(text)
                loader = TextLoader(base, encoding="utf-8")
                docs.extend(splitter.split_documents(loader.load()))
        except Exception as e:
            st.warning(f"Failed to process {f.name}: {e}")

    if not docs:
        return None

    if "vectorstore" not in st.session_state or st.session_state["vectorstore"] is None:
        vs = FAISS.from_documents(docs, embeddings)
    else:
        vs = st.session_state["vectorstore"]
        vs.add_documents(docs)
    return vs


def ensure_fallback_vectorstore(embeddings: OpenAIEmbeddings) -> FAISS:
    if "vectorstore" in st.session_state and st.session_state["vectorstore"] is not None:
        return st.session_state["vectorstore"]
    return FAISS.from_documents(FALLBACK_SNIPPETS, embeddings)


def similarity_search_with_scores(vs: FAISS, query: str, k: int = 4) -> List[Dict[str, Any]]:
    results = vs.similarity_search_with_relevance_scores(query, k=k)
    out = []
    for doc, score in results:
        meta = doc.metadata.copy()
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


def interaction_scan(text: str) -> List[str]:
    findings = []
    for rule in INTERACTION_RULES:
        if re.search(rule["pattern"], text, re.IGNORECASE):
            findings.append(rule["message"])
    return findings


# --------------- Agent Nodes ---------------
def triage_node(state: PharmacistState) -> PharmacistState:
    client: OpenAI = st.session_state["client"]
    model = st.session_state["model"]
    temperature = st.session_state["temperature"]

    sys = (
        "You are a pharmacist triage agent. "
        "Classify the user's request into one of: symptom_triage, drug_info, interaction_check. "
        "Also summarize the user's key needs in 2 short bullets. "
        "Return strict JSON with fields: {\"route\": <one of the three>, \"bullets\": [ ... ]}."
    )
    user = state["user_query"]
    resp = call_gpt(client, sys, user, model=model, temperature=temperature)
    route = "drug_info"
    bullets = []
    try:
        data = json.loads(resp)
        route = data.get("route", "drug_info")
        if route not in {"symptom_triage", "drug_info", "interaction_check"}:
            route = "drug_info"
        bullets = data.get("bullets", [])
    except Exception:
        # fallback heuristic
        q = user.lower()
        if any(w in q for w in ["interact", "interaction", "with", "together"]) and any(
            d in q for d in ["mg", "tablet", "capsule", "take", "dose"]
        ):
            route = "interaction_check"
        elif any(w in q for w in ["fever", "cough", "pain", "vomit", "headache", "rash", "symptom", "sore throat"]):
            route = "symptom_triage"
        else:
            route = "drug_info"

    triage = {"route": route, "bullets": bullets}
    state["triage"] = triage
    state["agent_trace"].append({"agent": "triage", "output": triage})
    return state


def redflag_node(state: PharmacistState) -> PharmacistState:
    q = state["user_query"]
    flags = detect_red_flags(q)
    state["red_flags"] = flags
    state["escalated"] = len(flags) > 0
    state["agent_trace"].append({"agent": "redflag", "output": {"matches": flags, "escalated": state["escalated"]}})
    return state


def retrieve_node(state: PharmacistState) -> PharmacistState:
    vs: FAISS = st.session_state["vectorstore"]
    k = st.session_state.get("top_k", 4)
    retrieved = similarity_search_with_scores(vs, state["user_query"], k=k)
    state["retrieved_docs"] = retrieved
    state["citations"] = [
        f"{d.get('title') or d.get('source','doc')}" for d in retrieved if d.get("score", 0) >= 0
    ]
    state["agent_trace"].append({"agent": "retriever", "output": {"k": k, "hits": [d.get('title', d.get('source')) for d in retrieved]}})
    return state


def interaction_node(state: PharmacistState) -> PharmacistState:
    # Combine user query + any listed meds/conditions from sidebar
    supplements = st.session_state.get("user_profile", {})
    profile_text = json.dumps(supplements)
    text = state["user_query"] + "\n" + profile_text
    findings = interaction_scan(text)
    state["interaction_findings"] = findings
    state["agent_trace"].append({"agent": "interactions", "output": findings})
    return state


def pharmacist_node(state: PharmacistState) -> PharmacistState:
    client: OpenAI = st.session_state["client"]
    model = st.session_state["model"]
    temperature = st.session_state["temperature"]

    # Build context from retrieved docs
    ctx_snips = []
    for d in state.get("retrieved_docs", [])[:4]:
        txt = d.get("text", "")
        src = d.get("title", d.get("source", "doc"))
        ctx_snips.append(f"[{src}] {txt[:800]}")
    ctx = "\n\n".join(ctx_snips) if ctx_snips else "(no RAG context available)"

    # Safety prompts
    redflag_msg = ""
    if state.get("escalated"):
        redflag_msg = (
            "CRITICAL: One or more red-flag symptoms may be present. "
            "Advise the user to seek in-person medical evaluation promptly or call emergency services if severe."
        )
    interactions_msg = ""
    if state.get("interaction_findings"):
        interactions_msg = "Potential interaction(s) or cautions:\n- " + "\n- ".join(state["interaction_findings"])

    mode = state["triage"].get("route", "drug_info")
    task_directive = {
        "symptom_triage": (
            "Provide pharmacist-level home-care advice for symptom relief (OTC-only), "
            "clear self-care steps, hydration/sleep guidance, and when to escalate. "
            "Avoid prescribing. If pediatric/geriatric, be extra cautious. "
            "Keep doses generic and label-directed; do not provide individualized dosing beyond safe OTC labeling."
        ),
        "drug_info": (
            "Provide concise drug information for the user's question using OTC scope where possible: "
            "purpose, typical label guidance, main cautions, and what to watch for. "
            "Avoid individualized prescription dosing or diagnosis. "
            "If uncertain, advise to consult a clinician."
        ),
        "interaction_check": (
            "Summarize potential interactions and safety considerations at a consumer-friendly level, "
            "clarify uncertainty, and recommend consulting a clinician or pharmacist for confirmation."
        ),
    }[mode]

    sys = (
        "You are a board-certified clinical pharmacist assistant. "
        "Be concise, structured, and safety-first. "
        "Use the provided RAG context if relevant. "
        "Never provide medical diagnosis. "
        "If the request requires clinician evaluation or involves prescription dosing, advise consultation. "
        "Cite sources by short labels in a 'Sources' section."
    )

    user_prompt = f"""
User question:
{state['user_query']}

Mode: {mode}

Context (RAG excerpts):
{ctx}

Additional safety signals:
{redflag_msg if redflag_msg else "None"}
{interactions_msg if interactions_msg else ""}

Instruction:
{task_directive}

Respond with sections:
1) Quick Take
2) What you can try
3) Be careful / When to seek care
4) Sources (short list)
"""

    resp = call_gpt(client, sys, user_prompt, model=model, temperature=temperature)
    state["answer"] = resp
    state["agent_trace"].append({"agent": "pharmacist", "output": {"chars": len(resp)}})
    return state


# --------------- Graph Wiring ---------------
def build_graph() -> Any:
    workflow = StateGraph(PharmacistState)
    workflow.add_node("triage", triage_node)
    workflow.add_node("redflag", redflag_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("interactions", interaction_node)
    workflow.add_node("pharmacist", pharmacist_node)

    workflow.set_entry_point("triage")
    workflow.add_edge("triage", "redflag")

    def route_after_redflags(state: PharmacistState):
        # Always retrieve; interaction step only if the route is 'interaction_check'
        route = state.get("triage", {}).get("route", "drug_info")
        if route == "interaction_check":
            return "interactions"
        return "retrieve"

    def route_to_answer_after_branch(state: PharmacistState):
        return "pharmacist"

    workflow.add_conditional_edges("redflag", route_after_redflags, {"interactions": "interactions", "retrieve": "retrieve"})
    workflow.add_edge("interactions", "retrieve")
    workflow.add_conditional_edges("retrieve", route_to_answer_after_branch, {"pharmacist": "pharmacist"})
    workflow.add_edge("pharmacist", END)

    return workflow.compile()


# --------------- Streamlit App ---------------
def init_session():
    st.set_page_config(page_title=APP_NAME, page_icon="💊", layout="wide")
    if "initialized" not in st.session_state:
        st.session_state["initialized"] = True
        st.session_state["api_key"] = os.environ.get("OPENAI_API_KEY", "")
        st.session_state["model"] = "gpt-4o"
        st.session_state["temperature"] = 0.2
        st.session_state["top_k"] = 4
        st.session_state["kb_dir"] = os.path.join(os.getcwd(), "kb_uploads")
        os.makedirs(st.session_state["kb_dir"], exist_ok=True)
        st.session_state["vectorstore"] = None
        st.session_state["client"] = None
        st.session_state["graph"] = build_graph()
        st.session_state["messages"] = []
        st.session_state["user_profile"] = {"age_group": "", "conditions": "", "meds": "", "allergies": ""}


def sidebar():
    with st.sidebar:
        st.header("⚙️ Settings")
        st.session_state["api_key"] = st.text_input("OpenAI API Key", type="password", value=st.session_state["api_key"])
        st.session_state["model"] = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini"], index=0)
        st.session_state["temperature"] = st.slider("Temperature", 0.0, 1.0, st.session_state["temperature"], 0.05)
        st.session_state["top_k"] = st.slider("Top-K RAG", 1, 8, st.session_state["top_k"], 1)

        st.markdown("---")
        st.subheader("👤 Optional Profile (improves safety)")
        age_group = st.selectbox("Age group", ["", "Child", "Adolescent", "Adult", "Older adult"], index=0)
        conditions = st.text_input("Conditions (comma-separated)", placeholder="e.g., hypertension, kidney disease")
        meds = st.text_input("Current meds/supplements", placeholder="e.g., metformin, ibuprofen, sertraline")
        allergies = st.text_input("Allergies", placeholder="e.g., penicillin, peanuts")
        st.session_state["user_profile"] = {
            "age_group": age_group, "conditions": conditions, "meds": meds, "allergies": allergies
        }

        st.markdown("---")
        st.subheader("📚 Knowledge Base")
        uploads = st.file_uploader("Upload PDFs or .txt (optional)", type=["pdf", "txt"], accept_multiple_files=True)
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Build / Update KB"):
                if not st.session_state["api_key"]:
                    st.error("Add your OpenAI API key first.")
                else:
                    try:
                        client = get_client(st.session_state["api_key"])
                        st.session_state["client"] = client
                        embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=st.session_state["api_key"])
                        vs = build_vectorstore_from_uploads(uploads or [], embeddings)
                        if vs is None:
                            # fallback
                            st.info("No files processed; using a small built-in OTC knowledge base.")
                            vs = ensure_fallback_vectorstore(embeddings)
                        st.session_state["vectorstore"] = vs
                        st.success("Knowledge base ready.")
                    except Exception as e:
                        st.error(f"Failed to build KB: {e}")
        with col_b:
            if st.button("Use Fallback KB"):
                if not st.session_state["api_key"]:
                    st.error("Add your OpenAI API key first.")
                else:
                    try:
                        client = get_client(st.session_state["api_key"])
                        st.session_state["client"] = client
                        embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=st.session_state["api_key"])
                        st.session_state["vectorstore"] = ensure_fallback_vectorstore(embeddings)
                        st.success("Loaded fallback OTC knowledge base.")
                    except Exception as e:
                        st.error(f"Failed to load fallback KB: {e}")

        st.markdown("---")
        st.caption("Tip: You can persist FAISS locally by saving and loading indexes between runs if needed.")


def header():
    st.markdown(
        """
        <style>
        .big-title {font-size: 2.0rem; font-weight: 800; margin-bottom: 0.2rem;}
        .subtle {opacity: 0.85;}
        .disclaimer {background: #FFF8E1; border: 1px solid #F0D98C; padding: 0.6rem 0.8rem; border-radius: 8px; font-size: 0.95rem;}
        .audit {background: #F7FAFC; border: 1px solid #E2E8F0; padding: 0.6rem 0.8rem; border-radius: 8px;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="big-title">💊 {APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">Safety-first medication guidance with multi-agent RAG (LangGraph + GPT‑4o).</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def chat_window():
    for role, content in st.session_state["messages"]:
        with st.chat_message(role):
            st.markdown(content)

    user_prompt = st.chat_input("Describe your symptoms, ask about a medication, or paste your med list...")
    if user_prompt:
        if not st.session_state["api_key"]:
            st.error("Please add your OpenAI API key in the sidebar.")
            return

        if st.session_state.get("client") is None:
            st.session_state["client"] = get_client(st.session_state["api_key"])

        # Ensure a vectorstore
        if st.session_state.get("vectorstore") is None:
            try:
                embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=st.session_state["api_key"])
                st.session_state["vectorstore"] = ensure_fallback_vectorstore(embeddings)
            except Exception as e:
                st.error(f"Embeddings init failed: {e}")
                return

        st.session_state["messages"].append(("user", user_prompt))

        # Build initial state
        state: PharmacistState = {
            "user_query": user_prompt,
            "mode": "auto",
            "retrieved_docs": [],
            "triage": {},
            "red_flags": [],
            "interaction_findings": [],
            "answer": "",
            "citations": [],
            "escalated": False,
            "agent_trace": [],
        }

        with st.chat_message("assistant"):
            with st.spinner("Thinking like a pharmacist..."):
                graph = st.session_state["graph"]
                result_state = graph.invoke(state)  # synchronous run

            st.markdown(result_state["answer"] or "Sorry, I couldn't generate a response.")

            # Show sources if any
            cits = result_state.get("citations", [])
            if cits:
                st.markdown("**Sources:** " + ", ".join(sorted(set(cits))))

            # Debug / audit panel
            with st.expander("Audit trail (agents & safety checks)"):
                st.json(result_state.get("agent_trace", []))

        st.session_state["messages"].append(("assistant", result_state["answer"] or "(no answer)"))


def footer_tools():
    st.markdown("---")
    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        if st.button("🧹 Clear chat"):
            st.session_state["messages"] = []
            st.rerun()
    with col2:
        if st.button("⬇️ Export transcript"):
            transcript = "\n\n".join([f"{r.upper()}: {c}" for r, c in st.session_state["messages"]])
            st.download_button("Download .txt", transcript, file_name="ai_pharmacist_transcript.txt", mime="text/plain")
    with col3:
        st.caption("v1.0 — educational use only")


def main():
    init_session()
    header()
    sidebar()
    chat_window()
    footer_tools()


if __name__ == "__main__":
    main()
