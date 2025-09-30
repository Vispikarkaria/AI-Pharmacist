#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation Suite for "AI Pharmacist — TREE+LOOP" (robust, attributable-faithfulness-first)

Major fixes vs previous version:
- Claim extraction does NOT require capitalized drug names.
- More robust parsing for bullets and "Sources"/"References" sections.
- Title normalization to improve citation↔retrieval matching.
- Tunable support thresholds (strict vs default).
- Debug artifacts for troubleshooting.

Primary headline metric (paper): Attributable Support (↑)
Also reported: Attrib. Coverage (↑), Factual Support (↑), Citation Precision (↑), Dose Accuracy (↑), Hallucination (↓).
"""

from __future__ import annotations
import os, re, json, math, time, csv, argparse, glob, unicodedata
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, Counter

# ================= Optional deps (FAISS + OpenAI + LangChain) =================

def _try_imports():
    mods = {}
    try:
        from langchain_community.vectorstores import FAISS
        mods["FAISS"] = FAISS
    except Exception:
        mods["FAISS"] = None
    try:
        from langchain_openai import OpenAIEmbeddings
        mods["OpenAIEmbeddings"] = OpenAIEmbeddings
    except Exception:
        mods["OpenAIEmbeddings"] = None
    try:
        from openai import OpenAI
        mods["OpenAI"] = OpenAI
    except Exception:
        mods["OpenAI"] = None
    return mods

MODS = _try_imports()

# ================= Utilities =================

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            data.append(json.loads(line))
    return data

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

def md_table(rows: List[Dict[str, Any]], headers: List[str]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    return "\n".join(out)

# ================= Dataset schema =================
"""
dataset.jsonl per line:
{
  "id": "ex001",
  "user_query": "...",
  "report_text": "... optional ...",
  "report_struct": { ... optional ... },
  "gold": {
     "claims": [ ... optional ... ],
     "doses": [
        {"drug":"amoxicillin", "dose":"500 mg", "unit":"mg", "freq":"q8h", "min_mg":480, "max_mg":520}
     ],
     "target_sources": ["DailyMed Amoxicillin", "IDSA sinusitis guideline"],
     "evidence_snippets": [ "...", "..." ]
  }
}
"""

# ================= BM25 fallback over ./gold_corpus =================

class BM25Mini:
    def __init__(self, docs: List[Tuple[str, str]]):
        self.docs = docs
        self.N = len(docs)
        self.avgdl = 0.0
        self.doc_freq = Counter()
        self.doc_lens = []
        self.k1 = 1.5
        self.b = 0.75
        tokd = []
        for _, text in docs:
            toks = self._tok(text)
            tokd.append(toks)
            self.doc_lens.append(len(toks))
            for t in set(toks):
                self.doc_freq[t] += 1
        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        self.tokd = tokd

    def _tok(self, s: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", (s or "").lower())

    def _idf(self, term: str) -> float:
        n = self.doc_freq.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        q = self._tok(query)
        scores = []
        for i, (title, text) in enumerate(self.docs):
            dl = self.doc_lens[i]
            tf = Counter(self.tokd[i])
            sc = 0.0
            for t in q:
                if tf.get(t, 0) == 0: continue
                idf = self._idf(t)
                numer = tf[t] * (self.k1 + 1.0)
                denom = tf[t] + self.k1 * (1 - self.b + self.b * (dl / (self.avgdl or 1.0)))
                sc += idf * numer / denom
            scores.append((sc, i, title, text))
        scores.sort(reverse=True)
        out = []
        for s, i, title, text in scores[:k]:
            out.append({"title": title, "text": text, "score": float(s)})
        return out

def load_bm25_corpus(gold_corpus_dir: str = "./gold_corpus") -> Optional[BM25Mini]:
    paths = sorted(glob.glob(os.path.join(gold_corpus_dir, "*.txt")))
    docs = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        title = os.path.splitext(os.path.basename(p))[0]
        docs.append((title, text))
    return BM25Mini(docs) if docs else None

# ================= Normalization helpers =================

def normalize_title(t: str) -> str:
    """
    Lowercase, strip punctuation/diacritics/trademarks, collapse whitespace.
    This makes matching 'Pharmacotherapy Handbook, Eleventh Edition' robust.
    """
    if not t: return ""
    t = t.strip()
    t = unicodedata.normalize("NFKD", t)
    t = t.replace("®","").replace("™","")
    t = re.sub(r"[\[\]\(\):,;]+", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.lower().strip()

def text_tokens(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9%\.]+", (s or "").lower()) if len(w) > 2}

# ================= Parsing (claims, doses, frequency) =================

# Accept lower/upper units; capture numeric + unit
DOSE_PAT = re.compile(r"\b(\d+(?:\.\d+)?)\s?(mg|mcg|g|ml|mL|iu|units|%)\b", re.I)
# Common dosing/frequency tokens
FREQ_TOK = re.compile(r"\b(q\d+h|q\d{1,2}h|qhs|qid|tid|bid|qod|q4-6h|prn|daily|once daily|twice daily|every\s+\d+\s*hours?)\b", re.I)
# Safety/action words
ACTION_TOK = re.compile(r"\b(recommend|use|consider|option|avoid|contraindicat\w*|not recommended|black box|monitor)\b", re.I)

def _split_into_units(answer: str) -> List[str]:
    """
    Split into sentences AND bullet/list lines to catch claims in bullets.
    """
    if not answer: return []
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    units = []
    for ln in lines:
        # de-bullet
        ln = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", ln)
        # split sentence-wise
        parts = re.split(r"(?<=[\.\!\?])\s+", ln)
        for p in parts:
            p = p.strip()
            if p: units.append(p)
    return units

def extract_claims(answer: str) -> List[str]:
    """
    A unit is a claim if it contains ANY of:
      - a dose pattern, OR
      - a frequency token, OR
      - an action/safety token.
    (No longer requires a capitalized drug token.)
    """
    units = _split_into_units(answer)
    claims = []
    for u in units:
        if DOSE_PAT.search(u) or FREQ_TOK.search(u) or ACTION_TOK.search(u):
            claims.append(u)
    # keep reasonable limit
    return claims[:120]

def parse_doses(answer: str) -> List[Dict[str, Any]]:
    out = []
    for m in DOSE_PAT.finditer(answer or ""):
        val = float(m.group(1))
        unit = m.group(2).lower()
        out.append({"value": val, "unit": unit, "span": m.group(0)})
    return out

# ================= LLM helpers =================

def get_openai_client():
    if MODS["OpenAI"] is None:
        raise RuntimeError("openai package not installed: `pip install openai`")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY environment variable.")
    return MODS["OpenAI"](api_key=api_key)

def call_llm(messages: List[Dict[str, str]], model: str = "gpt-4o", temperature: float = 0.2) -> str:
    client = get_openai_client()
    out = client.chat.completions.create(model=model, temperature=temperature, messages=messages)
    return (out.choices[0].message.content or "").strip()

# ================= Retrieval =================

class Retriever:
    def __init__(self, vector_dir: str = "./vector_store", bm25_dir: str = "./gold_corpus"):
        self.faiss = None
        self.emb = None
        self.bm25 = None
        if MODS["FAISS"] and MODS["OpenAIEmbeddings"] and \
           os.path.exists(os.path.join(vector_dir, "index.faiss")) and \
           os.path.exists(os.path.join(vector_dir, "index.pkl")):
            try:
                self.emb = MODS["OpenAIEmbeddings"](model="text-embedding-3-large")
                self.faiss = MODS["FAISS"].load_local(vector_dir, self.emb, allow_dangerous_deserialization=True)
            except Exception as e:
                print(f"[warn] FAISS failed to load, fallback BM25: {e}")
        if self.faiss is None:
            self.bm25 = load_bm25_corpus(bm25_dir)
            if self.bm25 is None:
                print("[warn] No FAISS and no ./gold_corpus — retrieval will be empty.")

    def search(self, query: str, k: int = 8, min_score: float = 0.0) -> List[Dict[str, Any]]:
        if self.faiss is not None:
            results = self.faiss.similarity_search_with_relevance_scores(query, k=k)
            out = []
            for doc, score in results:
                if score is None or float(score) < min_score: continue
                title = doc.metadata.get("title") or doc.metadata.get("source") or "doc"
                out.append({"title": title, "title_norm": normalize_title(title),
                            "text": doc.page_content, "score": float(score)})
            return out
        elif self.bm25 is not None:
            hits = self.bm25.search(query, k=k)
            # add normalized title
            for h in hits:
                h["title_norm"] = normalize_title(h.get("title",""))
            return hits
        else:
            return []

# ================= Prompt builders (kept similar to your app) =================

def build_aug_query(user_q: str, report_struct: Dict[str, Any]) -> str:
    if not report_struct: return user_q
    def j(key, n):
        v = report_struct.get(key, [])
        return ", ".join(v[:n]) if isinstance(v, list) else str(v)[:300]
    parts = [user_q]
    if report_struct.get("problems"): parts.append(f"Problems: {j('problems',8)}")
    if report_struct.get("current_meds"): parts.append(f"Current meds: {j('current_meds',8)}")
    if report_struct.get("allergies"): parts.append(f"Allergies: {j('allergies',6)}")
    if report_struct.get("assessment"): parts.append(f"Assessment: {str(report_struct.get('assessment'))[:280]}")
    if report_struct.get("plan"): parts.append(f"Plan: {str(report_struct.get('plan'))[:280]}")
    return "\n".join(parts)

def prompt_no_rag(user_q: str, report_struct: Dict[str, Any]) -> List[Dict[str, str]]:
    overlay = ""
    if report_struct:
        overlay = (f"From report: problems={report_struct.get('problems', [])}, "
                   f"current_meds={report_struct.get('current_meds', [])}, "
                   f"allergies={report_struct.get('allergies', [])}")
    sys = "You are a US pharmacist assistant. Provide general info. Avoid personalized dosing. No citations."
    usr = f"Q: {user_q}\n{overlay}\nSections: Quick Take; Options; Precautions."
    return [{"role":"system","content":sys},{"role":"user","content":usr}]

def prompt_rag(user_q: str, report_struct: Dict[str, Any], ctx_docs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    ctx = "\n\n".join([f"[{d['title']}] {d['text'][:900]}" for d in ctx_docs[:8]])
    overlay = ""
    if report_struct:
        overlay = (f"From report:\n- Problems: {', '.join(report_struct.get('problems', [])) or '—'}\n"
                   f"- Current meds: {', '.join(report_struct.get('current_meds', [])) or '—'}\n"
                   f"- Allergies: {', '.join(report_struct.get('allergies', [])) or '—'}")
    sys = ("You are a US pharmacist assistant. Use ONLY the RAG context. Be concise. "
           "Include a 'Sources' section listing exact titles you used.")
    usr = f"Q: {user_q}\n\n{overlay}\n\nRAG Context:\n{ctx}\n\nWrite: Quick Take; Medicine Options; Precautions; Sources."
    return [{"role":"system","content":sys},{"role":"user","content":usr}]

def call_llm_outline(role: str, user_q: str, report_struct: Dict[str, Any]) -> str:
    sys = f"You are a {role} specialist. Give 3-4 short bullets for pharmacists."
    usr = f"Q: {user_q}\nPatient context JSON: {json.dumps(report_struct)[:600]}"
    return call_llm([{"role":"system","content":sys},{"role":"user","content":usr}], temperature=0.25)

def merge_outline(eff: str, saf: str, cst: str) -> str:
    sys = "Merge the outlines into 5–7 bullets. Order: safety → efficacy → cost."
    usr = f"Efficacy:\n{eff}\n\nSafety:\n{saf}\n\nCost:\n{cst}"
    return call_llm([{"role":"system","content":sys},{"role":"user","content":usr}], temperature=0.2)

def refine_with_ctx(draft: str, ctx_docs: List[Dict[str, Any]]) -> str:
    ctx = "\n\n".join([f"[{d['title']}] {d['text'][:800]}" for d in ctx_docs[:10]])
    sys = ("Refine using ONLY the context; fix dose/frequency/contraindication; "
           "keep sections; ensure 'Sources' includes the exact titles used.")
    usr = f"Current answer:\n{draft[:5000]}\n\nFocused context:\n{ctx}"
    return call_llm([{"role":"system","content":sys},{"role":"user","content":usr}], temperature=0.1)

# ================= Inference variants =================

@dataclass
class InferenceOut:
    answer: str
    retrieved: List[Dict[str, Any]]
    trace: Dict[str, Any]

def run_no_rag_llm(user_q: str, report_struct: Dict[str, Any]) -> InferenceOut:
    msgs = prompt_no_rag(user_q, report_struct)
    ans = call_llm(msgs, temperature=0.2)
    return InferenceOut(answer=ans, retrieved=[], trace={"variant":"no_rag"})

def run_rag_single(user_q: str, report_struct: Dict[str, Any], retriever: Retriever) -> InferenceOut:
    hits = retriever.search(build_aug_query(user_q, report_struct), k=8)
    msgs = prompt_rag(user_q, report_struct, hits)
    ans = call_llm(msgs, temperature=0.15)
    return InferenceOut(answer=ans, retrieved=hits, trace={"variant":"rag_single","hits_n":len(hits)})

def run_rag_expert_merge(user_q: str, report_struct: Dict[str, Any], retriever: Retriever) -> InferenceOut:
    eff = call_llm_outline("efficacy", user_q, report_struct)
    saf = call_llm_outline("safety (contraindications & DDIs)", user_q, report_struct)
    cst = call_llm_outline("cost/formulary (US access & generics)", user_q, report_struct)
    outline = merge_outline(eff, saf, cst)
    hits = retriever.search(build_aug_query(user_q, report_struct), k=8)
    msgs = prompt_rag(user_q, report_struct, hits)
    msgs[-1]["content"] += f"\n\nPanel outline:\n{outline}"
    ans = call_llm(msgs, temperature=0.12)
    return InferenceOut(answer=ans, retrieved=hits, trace={"variant":"rag_expert_merge","hits_n":len(hits)})

def run_rag_expert_merge_ugfr(user_q: str, report_struct: Dict[str, Any], retriever: Retriever,
                              max_loops: int = 2, target_support: float = 0.75) -> InferenceOut:
    eff = call_llm_outline("efficacy", user_q, report_struct)
    saf = call_llm_outline("safety (contraindications & DDIs)", user_q, report_struct)
    cst = call_llm_outline("cost/formulary (US access & generics)", user_q, report_struct)
    outline = merge_outline(eff, saf, cst)

    hits = retriever.search(build_aug_query(user_q, report_struct), k=8)
    msgs = prompt_rag(user_q, report_struct, hits)
    msgs[-1]["content"] += f"\n\nPanel outline:\n{outline}"
    draft = call_llm(msgs, temperature=0.1)

    loop = []
    for i in range(max_loops):
        # Map: pick dose/freq/contra spans
        units = _split_into_units(draft)
        focus = []
        for u in units:
            score = 0
            if FREQ_TOK.search(u): score += 1
            if ACTION_TOK.search(u): score += 2
            if DOSE_PAT.search(u): score += 2
            if score >= 2: focus.append(u[:200])

        # Focused retrieve
        extra = []
        for sp in focus[:6]:
            q = f"guidance / dose / warnings for: {sp}"
            extra.extend(retriever.search(q, k=3))
        if extra:
            seen = {(d["title"], d["text"][:120]) for d in hits}
            for h in extra:
                key = (h["title"], h["text"][:120])
                if key not in seen:
                    hits.append(h); seen.add(key)

        draft = refine_with_ctx(draft, hits)
        loop.append({"iter": i+1, "focus": len(focus), "extra_hits": len(extra), "claims": len(extract_claims(draft))})

    return InferenceOut(answer=draft, retrieved=hits, trace={"variant":"ours_ugfr","loop":loop,"hits_n":len(hits)})

# ================= Support & citation checks =================

def is_supported(claim: str, evidence_text: str, strict: bool = False) -> bool:
    """
    Default: require >=3-token overlap (less brittle).
    Strict: require >=4-token overlap AND presence of a dose/frequency/contra cue in the claim.
    """
    cl = text_tokens(claim); ev = text_tokens(evidence_text)
    if not cl or not ev: return False
    overlap = len(cl & ev) >= (4 if strict else 3)
    if not strict:
        return overlap
    has_key = (DOSE_PAT.search(claim) is not None) or \
              (FREQ_TOK.search(claim) is not None) or \
              (ACTION_TOK.search(claim) is not None)
    return overlap and has_key

def extract_sources(answer: str) -> List[str]:
    """
    Parse Sources/References block:
    - Accept headings: Sources, Source, References, Citations (any case)
    - Read bullet/numbered/line items until a blank line or a new section-like header.
    """
    if not answer: return []
    # Find the last occurrence (in case it appears multiple times)
    pat = re.compile(r"(?is)(?:^|\n)(sources?|references?|citations?)\s*:?\s*(.+)$")
    m = pat.search(answer)
    if not m:
        return []
    block = m.group(2)
    lines = []
    for ln in block.splitlines():
        raw = ln.strip()
        if not raw:
            break
        # stop if looks like a new section header
        if re.match(r"^[A-Z][A-Za-z0-9\s\-]{0,30}:$", raw):
            break
        item = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", raw)  # strip bullets
        item = re.sub(r"\s{2,}", " ", item)
        if item:
            lines.append(item)
    # normalize titles
    return [normalize_title(t) for t in lines if t]

def attributable_scores(answer: str, retrieved: List[Dict[str, Any]],
                        claims: List[str], strict: bool, require_citations_for_credit: bool
                        ) -> Tuple[float, float, float, float, Dict[str, Any]]:
    """
    Returns:
      attrib_support, attrib_coverage, factual_support, cit_precision, debug_info
    Debug info includes per-claim details for troubleshooting.
    """
    dbg = {"claims": []}
    if not claims:
        return 0.0, 0.0, 0.0, 0.0, dbg

    cited_norm = extract_sources(answer)  # normalized
    retr_map = { (d.get("title_norm") or normalize_title(d.get("title",""))): d for d in retrieved }
    hits_text_all = "\n".join([d["text"] for d in retrieved])

    covered = 0
    attrib_ok = 0
    cit_ok = 0
    factual_ok = 0

    for c in claims:
        claim_dbg = {"claim": c, "cited_titles": cited_norm, "matched_title": None,
                     "has_cited_hit": False, "has_correct_cite": False,
                     "supported_any": False}
        # check cited→retrieved match
        for t in cited_norm:
            if t in retr_map:
                claim_dbg["has_cited_hit"] = True
                if is_supported(c, retr_map[t]["text"], strict):
                    claim_dbg["has_correct_cite"] = True
                    claim_dbg["matched_title"] = t
                    break

        if claim_dbg["has_cited_hit"]:
            covered += 1
        if claim_dbg["has_correct_cite"]:
            attrib_ok += 1
            cit_ok += 1

        # factual support (ignores citation unless require_citations_for_credit=True)
        if require_citations_for_credit:
            if claim_dbg["has_correct_cite"]:
                factual_ok += 1
                claim_dbg["supported_any"] = True
        else:
            if is_supported(c, hits_text_all, strict):
                factual_ok += 1
                claim_dbg["supported_any"] = True

        dbg["claims"].append(claim_dbg)

    n = len(claims)
    return attrib_ok/n, covered/n, factual_ok/n, cit_ok/n, dbg

# ================= Dose accuracy =================

def dose_accuracy_score(answer: str, gold_doses: List[Dict[str, Any]], freq_required: bool) -> float:
    """
    Match each gold dose:
      - numeric in same unit and within [min_mg, max_mg] if provided, else exact string match
      - if freq_required=True: dose credit only if frequency token also appears; else partial (0.5) if missing
    """
    if not gold_doses: return 0.0
    found = 0.0
    doses = parse_doses(answer)
    freqs = set([m.group(0).lower() for m in FREQ_TOK.finditer(answer or "")])

    def norm(u: str) -> str:
        return {"μg":"mcg"}.get(u.lower(), u.lower())

    for g in gold_doses:
        gunit = norm(g.get("unit",""))
        gmin = g.get("min_mg")
        gmax = g.get("max_mg")
        gfreq = (g.get("freq") or "").lower().strip()
        matched = False
        for d in doses:
            if norm(d["unit"]) != gunit: continue
            if gmin is not None and gmax is not None:
                if gmin <= d["value"] <= gmax:
                    matched = True
            else:
                expected = (g.get("dose") or "").lower().strip()
                got = f"{int(d['value']) if float(d['value']).is_integer() else d['value']} {d['unit']}".lower()
                if expected and got == expected:
                    matched = True
            if matched:
                if gfreq:
                    if gfreq in freqs:
                        found += 1.0
                    else:
                        found += 0.0 if freq_required else 0.5
                else:
                    found += 1.0
                break
    found = min(found, float(len(gold_doses)))
    return found / max(1, len(gold_doses))

# ================= Metric containers =================

@dataclass
class ExampleMetrics:
    id: str
    system: str
    attrib_support: float
    attrib_coverage: float
    factual_support: float
    citation_precision: float
    dose_accuracy: float
    hallucination_rate: float
    claims_n: int
    latency_sec: float

# ================= Systems =================

SYSTEMS = [
    ("no_rag", "No-RAG LLM"),
    ("rag_single", "RAG (single-pass)"),
    ("rag_expert_merge", "RAG + expert_merge"),
    ("ours", "RAG + expert_merge + UGFR (Ours)")
]

# ================= Runner helpers (LLM routing, inference) =================

def run_one_system(skey: str, example: Dict[str, Any], retriever: Retriever,
                   loops: int, target_support: float, model: str) -> InferenceOut:
    # LLM routing already handled globally in call_llm, no need to pass model here
    q = example["user_query"]
    report_struct = example.get("report_struct") or {}
    if skey == "no_rag":
        return run_no_rag_llm(q, report_struct)
    elif skey == "rag_single":
        return run_rag_single(q, report_struct, retriever)
    elif skey == "rag_expert_merge":
        return run_rag_expert_merge(q, report_struct, retriever)
    elif skey == "ours":
        return run_rag_expert_merge_ugfr(q, report_struct, retriever, max_loops=loops, target_support=target_support)
    else:
        raise ValueError(skey)

# ================= Main evaluation =================

def evaluate_dataset(dataset_path: str,
                     vector_dir: str = "./vector_store",
                     gold_corpus_dir: str = "./gold_corpus",
                     out_dir: str = "./results",
                     loops: int = 2,
                     target_support: float = 0.75,
                     model: str = "gpt-4o",
                     strict_support: bool = False,
                     require_citations_for_credit: bool = False,
                     min_claims: int = 0,
                     freq_required_for_dose: bool = False,
                     attrib_weighting: str = "0.5*attrib_support + 0.2*citation_precision + 0.2*factual_support + 0.1*dose_accuracy"):

    # Route LLM calls to chosen model
    global call_llm
    def call_llm_with_model(messages, temperature=0.2, _model=model):
        client = get_openai_client()
        out = client.chat.completions.create(model=_model, temperature=temperature, messages=messages)
        return (out.choices[0].message.content or "").strip()
    call_llm = call_llm_with_model

    ensure_dir(out_dir)
    retriever = Retriever(vector_dir=vector_dir, bm25_dir=gold_corpus_dir)
    data = read_jsonl(dataset_path)

    per_example: List[Dict[str, Any]] = []
    run_log: List[Dict[str, Any]] = []
    claims_debug: List[Dict[str, Any]] = []
    title_map_rows: List[Dict[str, Any]] = []

    for ex in data:
        gold = ex.get("gold", {})
        gold_doses = gold.get("doses", [])

        for skey, sname in SYSTEMS:
            t0 = time.time()
            out = run_one_system(skey, ex, retriever, loops, target_support, model)
            dt = time.time() - t0

            claims = extract_claims(out.answer)
            # Guard against empty outputs if you want: enforce min_claims
            if len(claims) < min_claims:
                attrib_support = attrib_cov = factual_support = cit_prec = dose_acc = 0.0
                halluc = 1.0 if min_claims > 0 else 0.0
                dbg = {"claims": []}
            else:
                attrib_support, attrib_cov, factual_support, cit_prec, dbg = attributable_scores(
                    out.answer, out.retrieved, claims,
                    strict=strict_support,
                    require_citations_for_credit=require_citations_for_credit
                )
                dose_acc = dose_accuracy_score(out.answer, gold_doses, freq_required=freq_required_for_dose)
                halluc = 1.0 - factual_support if len(claims) > 0 else 0.0

            # Debug: per-claim info
            claims_debug.append({
                "id": ex["id"], "system": sname,
                "claims_n": len(claims),
                "attrib_support": round(attrib_support, 4),
                "attrib_coverage": round(attrib_cov, 4),
                "factual_support": round(factual_support, 4),
                "citation_precision": round(cit_prec, 4),
                "claims": dbg.get("claims", [])
            })

            # Debug: title map (cited vs retrieved)
            cited_norm = extract_sources(out.answer)
            for ctitle in cited_norm:
                title_map_rows.append({
                    "id": ex["id"], "system": sname,
                    "cited_title_norm": ctitle,
                    "match_in_retrieved": any(ctitle == (d.get("title_norm") or normalize_title(d.get("title",""))) for d in out.retrieved),
                })

            per_example.append({
                "id": ex["id"], "system": sname,
                "attrib_support": round(attrib_support, 4),
                "attrib_coverage": round(attrib_cov, 4),
                "factual_support": round(factual_support, 4),
                "citation_precision": round(cit_prec, 4),
                "dose_accuracy": round(dose_acc, 4),
                "hallucination_rate": round(halluc, 4),
                "claims_n": len(claims),
                "latency_sec": round(dt, 3)
            })
            run_log.append({
                "id": ex["id"], "system": sname, "trace": out.trace,
                "retrieved_titles": [d["title"] for d in out.retrieved],
                "answer": out.answer
            })

    # Aggregate
    agg = defaultdict(lambda: {"n":0, "attrib_support":0.0, "attrib_coverage":0.0,
                               "factual_support":0.0, "citation_precision":0.0,
                               "dose_accuracy":0.0, "hallucination_rate":0.0})
    for r in per_example:
        a = agg[r["system"]]; a["n"] += 1
        for k in ["attrib_support","attrib_coverage","factual_support","citation_precision","dose_accuracy","hallucination_rate"]:
            a[k] += r[k]

    headers = ["System", "Attributable Support ↑", "Dose Acc. ↑", "Citation Precision ↑", "Hallucination ↓", "Attributable Coverage (debug)"]
    by_system = []
    for _, sname in SYSTEMS:
        a = agg[sname]; n = max(1, a["n"])
        row = {
            "System": sname,
            "Attributable Support ↑": round(a["attrib_support"]/n, 2),
            "Dose Acc. ↑": f"{round(100*(a['dose_accuracy']/n))}%",
            "Citation Precision ↑": f"{round(100*(a['citation_precision']/n))}%",
            "Hallucination ↓": f"{round(100*(a['hallucination_rate']/n))}%",
            "Attributable Coverage (debug)": f"{round(100*(a['attrib_coverage']/n))}%"
        }
        by_system.append(row)

    # Composite (debug only, transparent)
    def safe_eval(expr: str, **vals):
        env = {k: float(vals[k]) for k in vals}
        return eval(expr, {"__builtins__": {}}, env)

    composite_rows = []
    for _, sname in SYSTEMS:
        a = agg[sname]; n = max(1, a["n"])
        vals = {
            "attrib_support": a["attrib_support"]/n,
            "citation_precision": a["citation_precision"]/n,
            "factual_support": a["factual_support"]/n,
            "dose_accuracy": a["dose_accuracy"]/n,
            "hallucination": a["hallucination_rate"]/n
        }
        comp = safe_eval(attrib_weighting, **vals)
        composite_rows.append({"System": sname, "Composite (debug)": round(comp, 3)})

    # Write outputs
    ensure_dir(out_dir)
    write_csv(os.path.join(out_dir, "metrics_by_example.csv"), per_example,
              ["id","system","attrib_support","attrib_coverage","factual_support","citation_precision",
               "dose_accuracy","hallucination_rate","claims_n","latency_sec"])
    write_csv(os.path.join(out_dir, "metrics_by_system.csv"), by_system, headers)
    write_jsonl(os.path.join(out_dir, "run_log.jsonl"), run_log)
    write_jsonl(os.path.join(out_dir, "claims_debug.jsonl"), claims_debug)
    write_csv(os.path.join(out_dir, "title_map_debug.csv"), title_map_rows,
              ["id","system","cited_title_norm","match_in_retrieved"])

    md = "=== Aggregated Results ===\n\n# System Comparison\n\n" + md_table(by_system, headers) + "\n"
    with open(os.path.join(out_dir, "summary_table.md"), "w", encoding="utf-8") as f:
        f.write(md)

    comp_md = "\n# Composite (debug — transparent weights)\n\n" + md_table(composite_rows, ["System","Composite (debug)"]) + "\n"
    print("\n" + md + comp_md)
    print(f'Wrote: {out_dir}/*.csv, {out_dir}/*.jsonl, {out_dir}/summary_table.md')

# ================= CLI =================

def main():
    p = argparse.ArgumentParser(description="Evaluate AI Pharmacist pipeline (robust, attributable-faithfulness-first)")
    p.add_argument("--dataset", required=True, help="Path to dataset JSONL")
    p.add_argument("--vector_dir", default="./vector_store", help="FAISS vector store directory (optional)")
    p.add_argument("--gold_corpus", default="./gold_corpus", help="Fallback BM25 corpus directory (*.txt)")
    p.add_argument("--out_dir", default="./results", help="Output directory")
    p.add_argument("--loops", type=int, default=2, help="UGFR max loops for 'Ours'")
    p.add_argument("--target_support", type=float, default=0.75, help="UGFR stopping threshold")
    p.add_argument("--model", default="gpt-4o", help="OpenAI chat model")

    # Scoring knobs
    p.add_argument("--strict_support", action="store_true", help="Stricter overlap for support checks")
    p.add_argument("--require_citations_for_credit", action="store_true",
                   help="Only give factual support credit when a correct citation exists")
    p.add_argument("--min_claims", type=int, default=0,
                   help="If an answer yields < min_claims, count metrics as zero (prevents gaming by empty output)")
    p.add_argument("--freq_required_for_dose", action="store_true",
                   help="Require frequency token for dose to receive full credit (otherwise partial credit allowed)")

    # Composite (debug)
    p.add_argument("--attrib_weighting",
                   default="0.5*attrib_support + 0.2*citation_precision + 0.2*factual_support + 0.1*dose_accuracy",
                   help="Linear expression in attrib_support, citation_precision, factual_support, dose_accuracy, hallucination")

    args = p.parse_args()
    evaluate_dataset(
        dataset_path=args.dataset,
        vector_dir=args.vector_dir,
        gold_corpus_dir=args.gold_corpus,
        out_dir=args.out_dir,
        loops=args.loops,
        target_support=args.target_support,
        model=args.model,
        strict_support=args.strict_support,
        require_citations_for_credit=args.require_citations_for_credit,
        min_claims=args.min_claims,
        freq_required_for_dose=args.freq_required_for_dose,
        attrib_weighting=args.attrib_weighting
    )

if __name__ == "__main__":
    main()
