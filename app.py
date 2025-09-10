# app.py
# AI Pharmacist — Streamlit + GPT-4o + LangGraph multi-agent RAG
# ---------------------------------------------------------------
# Quickstart:
#   1) pip install -r requirements.txt
#   2) Put your docs in ./data (txt/md/pdf) or upload in the UI
#   3) export OPENAI_API_KEY=...   (or use .env)
#   4) streamlit run app.py
#
# Notes:
# - Uses OpenAI GPT-4o for reasoning + generation.
# - RAG over your local knowledge base (FAISS).
# - Multi-agent flow with LangGraph: triage -> safety -> retrieval -> pharmacist -> scribe.
# - Safety rails: rule-based red flags & interaction checks, forced referrals when needed.
# - Outputs high-level reasoning summaries only (no chain-of-thought).
#
# Disclaimers:
# - Educational use only. Not medical advice. Always read medication labels and consult a professional.

import os
import re
import json
import time
import uuid
import base64
import traceback
from typing import List, Dict, Any, Optional, Tuple
from typing_extensions import TypedDict

import streamlit as st
from dotenv import load_dotenv

# LangGraph (orchestration) + FAISS vector store via LangChain community
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# We call OpenAI directly (for generation) and use LangChain only for vector store plumbing
from openai import OpenAI

# Embeddings via LangChain's OpenAI wrapper (convenience)
from langchain_openai import OpenAIEmbeddings

# PDF/text ingestion
import PyPDF2
import pandas as pd
import numpy as np

# -----------------------------
# Environment & global clients
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.warning("Set OPENAI_API_KEY env var or add it to a .env file.")
client = OpenAI(api_key=OPENAI_API_KEY)

EMBED_MODEL = "text-embedding-3-large"  # High-quality embeddings (RAG)
GEN_MODEL = "gpt-4o"                    # Main LLM


# -----------------------------
# Minimal rule-based knowledge
# -----------------------------
# Interaction & caution rules (demo set; extend/replace with a proper DB)
DEMO_RULES_CSV = r"""
type,pattern,applies_to,advice,severity
med_med,warfarin,ibuprofen|naproxen|aspirin,"Risk of bleeding with NSAIDs/aspirin while on warfarin; avoid and contact clinician.",major
med_med,ssri|fluoxetine|sertraline,dextromethorphan,"Possible serotonin syndrome with DM + SSRI; avoid combo; seek clinician if needed.",major
med_med,maoi|phenelzine|tranylcypromine,dextromethorphan|pseudoephedrine,"MAOI + DM/Decongestant: dangerous; avoid and contact clinician.",major
med_cond,hypertension,pseudoephedrine,"Decongestants may elevate BP; avoid or use with clinician guidance.",moderate
med_cond,glaucoma,diphenhydramine|dimenhydrinate,"Anticholinergic agents can worsen angle-closure glaucoma; avoid.",major
med_cond,ulcer|gi bleed,ibuprofen|naproxen|aspirin,"NSAIDs/aspirin can worsen GI bleeding; avoid and seek care for bleed symptoms.",major
med_cond,asthma (aspirin-sensitive),ibuprofen|naproxen|aspirin,"Risk of bronchospasm; avoid if aspirin-sensitive.",moderate
med_cond,liver disease,acetaminophen,"Limit total APAP dose; consult clinician.",moderate
med_cond,ckd|kidney disease,ibuprofen|naproxen,"NSAIDs can worsen kidney function; avoid unless clinician says otherwise.",major
med_cond,diabetes,pseudoephedrine,"May raise glucose and BP; prefer alternatives.",moderate
pop,pregnant,ibuprofen|naproxen|aspirin,"Avoid NSAIDs, especially in 3rd trimester; acetaminophen preferred if needed.",major
pop,breastfeeding,diphenhydramine,"May cause infant sedation; prefer non-sedating options.",moderate
pop,child <12,aspirin,"Avoid aspirin in children/teens with viral illness (Reye's risk).",major
pop,older adult,diphenhydramine,"High anticholinergic burden; avoid in older adults due to confusion/falls.",moderate
behavior,alcohol,acetaminophen,"Heavy alcohol + APAP raises liver risk; limit and adhere to lower max dose.",moderate
"""

RED_FLAG_PATTERNS = [
    r"chest pain|pressure in chest|tightness in chest",
    r"severe (?:headache|abdominal pain|back pain)",
    r"shortness of breath|difficulty breathing|trouble breathing|wheezing not relieved",
    r"fainting|syncope",
    r"confusion|new weakness on one side|face droop|slurred speech|stroke",
    r"suicidal|harming myself|want to die",
    r"anaphylaxis|throat swelling|lip swelling|tongue swelling|hives with breathing",
    r"overdose|took too many|too many pills",
    r"black tarry stools|vomiting blood|coughing blood",
    r"severe dehydration|no urination for (?:\d+ )?hours",
    r"high fever (?:> ?103|over 39\.4)",
    r"severe allergic reaction",
    r"pregnan(t|cy).*(bleeding|severe pain|cramps)|3rd trimester.*NSAID",
]

EMERGENCY_MESSAGE = (
    "**This could be serious.** Based on what you told me, I recommend seeking **urgent in-person care now** "
    "(call your local emergency number if you’re in immediate danger)."
)

GENERAL_DISCLAIMER = (
    "_Educational only — not a diagnosis or a prescription. Read labels, follow local guidance, "
    "and consult your healthcare professional for individualized care._"
)


# -----------------------------
# Utilities: parsing & rules
# -----------------------------
def load_rules_df() -> pd.DataFrame:
    from io import StringIO
    return pd.read_csv(StringIO(DEMO_RULES_CSV.strip()))

RULES_DF = load_rule
