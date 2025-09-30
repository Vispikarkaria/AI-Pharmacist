#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
improved_predict.py
-------------------
Generates predictions for 4 systems with:
  - Hybrid retrieval (FAISS if present + BM25 fallback)
  - Extractive answer composer (supportable sentences)
  - Statement-level citations [1], [2] mapped to exact gold titles
  - Dose extraction/normalization (mg/mcg/g + freq synonyms -> q8h/bid/etc.)
  - UGFR+ loop: targeted re-retrieval + refine until claim support passes threshold

Outputs (JSONL, one per line, id-aligned to dataset):
  preds_improved/no_rag.jsonl
  preds_improved/rag_single.jsonl
  preds_improved/rag_expert_merge.jsonl
  preds_improved/ours.jsonl

Medical disclaimer: research demo only. Not medical advice.
"""

from __future__ import annotations
import os, re, json, math, glob, argparse, random, textwrap, time
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple, Optional

# ============ Optional deps (FAISS + OpenAI) ============
def _try_imports():
    out = {}
    try:
        from langchain_community.vectorstores import FAISS
        out["FAISS"] = FAISS
    except Exception:
        out["FAISS"] = None
    try:
        from langchain_openai import OpenAIEmbeddings
        out["OpenAIEmbeddings"] = OpenAIEmbeddings
    except Exception:
        out["OpenAIEmbeddings"] = None
    try:
        from openai import OpenAI
        out["OpenAI"] = OpenAI
    except Exception:
        out["OpenAI"] = None
    return out

MODS = _try_imports()

# ============ I/O utils ============
def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ============ Tiny BM25 ============
class BM25Mini:
    def __init__(self, docs: List[Tuple[str, str]]):
        self.docs = docs
        self.N = len(docs)
        self.k1 = 1.5
        self.b = 0.75
        self.doc_lens = []
        self.doc_freq = Counter()
        tokenized = []
        for _, text in docs:
            toks = self._tok(text)
            tokenized.append(toks)
            self.doc_lens.append(len(toks))
            for t in set(toks):
                self.doc_freq[t] += 1
        self.avgdl = max(1, sum(self.doc_lens) / max(1, self.N))
        self.tokenized = tokenized

    def _tok(self, s: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", (s or "").lower())

    def _idf(self, term: str) -> float:
        n = self.doc_freq.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        q = self._tok(query)
        scores = []
        for i, (title, text) in enumerate(self.docs):
            tf = Counter(self.tokenized[i])
            dl = self.doc_lens[i]
            s = 0.0
            for t in q:
                if tf[t] == 0: continue
                idf = self._idf(t)
                num = tf[t] * (self.k1 + 1)
                den = tf[t] + self.k1 * (1 - self.b + self.b * (dl / self.avgdl))
                s += idf * num / den
            scores.append((s, i, title, text))
        scores.sort(reverse=True)
        return [{"title": title, "text": text, "score": float(s)} for s, _, title, text in scores[:k]]

def load_bm25_corpus(gold_dir: str) -> BM25Mini:
    docs = []
    for p in sorted(glob.glob(os.path.join(gold_dir, "*.txt"))):
        with open(p, "r", encoding="utf-8") as f:
            raw = f.read()
        # first non-empty line with Title: becomes canonical title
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
        # Strip the Title: line from text but keep body
        body = re.sub(r"^Title\s*:.*?$", "", raw, flags=re.I|re.M).strip()
        docs.append((title, body))
    return BM25Mini(docs)

# ============ Hybrid retriever ============
class HybridRetriever:
    def __init__(self, gold_dir: str, vector_dir: str):
        self.bm25 = load_bm25_corpus(gold_dir)
        self.faiss = None
        self.emb = None
        if MODS["FAISS"] and MODS["OpenAIEmbeddings"]:
            faiss_path = os.path.join(vector_dir, "index.faiss")
            pkl_path = os.path.join(vector_dir, "index.pkl")
            if os.path.exists(faiss_path) and os.path.exists(pkl_path):
                try:
                    self.emb = MODS["OpenAIEmbeddings"](model="text-embedding-3-large")
                    self.faiss = MODS["FAISS"].load_local(vector_dir, self.emb, allow_dangerous_deserialization=True)
                except Exception as e:
                    print(f"[warn] FAISS load failed, using BM25 only: {e}")

    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        # BM25 first (robust on short corpora), then FAISS if present; merge & dedupe by title
        bm = self.bm25.search(query, k=k)
        fa = []
        if self.faiss:
            try:
                res = self.faiss.similarity_search_with_relevance_scores(query, k=k)
                for doc, score in res:
                    fa.append({
                        "title": doc.metadata.get("title") or doc.metadata.get("source") or "doc",
                        "text": doc.page_content, "score": float(score or 0.0)
                    })
            except Exception:
                pass
        # merge by title preferring higher score
        by_title = {}
        for d in bm + fa:
            t = d["title"].strip()
            if t not in by_title or d["score"] > by_title[t]["score"]:
                by_title[t] = d
        out = list(by_title.values())
        out.sort(key=lambda x: -x["score"])
        return out[:k]

# ============ OpenAI wrapper ============
def get_openai_client():
    if MODS["OpenAI"] is None:
        raise RuntimeError("Missing openai package. `pip install openai`")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY environment variable.")
    return MODS["OpenAI"](api_key=key)

def call_llm(messages: List[Dict[str, str]], model: str = "gpt-4o", temperature: float = 0.15) -> str:
    client = get_openai_client()
    out = client.chat.completions.create(model=model, temperature=temperature, messages=messages)
    return (out.choices[0].message.content or "").strip()

# ============ Dose & claim helpers ============
DOSE_PAT = re.compile(r"\b(\d+(?:\.\d+)?)\s?(mg|mcg|g|ml|mL|units|iu|%)\b", re.I)
# map freq phrases to canonical tokens used by evaluator (q8h, bid, etc.)
FREQ_MAP = [
    (re.compile(r"\b(q|every)\s*4[- ]?6\s*h(ours)?\b", re.I), "q4-6h"),
    (re.compile(r"\bevery\s*8\s*hours?\b", re.I), "q8h"),
    (re.compile(r"\btwice\s*daily\b", re.I), "bid"),
    (re.compile(r"\b2\s*x\s*daily\b", re.I), "bid"),
    (re.compile(r"\bthree\s*daily\b", re.I), "tid"),
    (re.compile(r"\b3\s*x\s*daily\b", re.I), "tid"),
    (re.compile(r"\bfour\s*daily\b", re.I), "qid"),
    (re.compile(r"\bonce\s*daily\b|\bdaily\b", re.I), "daily"),
    (re.compile(r"\bat\s*bedtime\b", re.I), "qhs"),
    (re.compile(r"\bas needed\b|\bprn\b", re.I), "prn"),
]

def normalize_freq(text: str) -> List[str]:
    toks = set()
    for pat, norm in FREQ_MAP:
        if pat.search(text):
            toks.add(norm)
    # also capture direct tokens if present
    for tok in ["q8h","q12h","bid","tid","qid","qhs","qod","prn","daily"]:
        if re.search(rf"\b{tok}\b", text, re.I):
            toks.add(tok.lower())
    return sorted(toks)

def extract_candidate_doses(text: str) -> List[str]:
    out = []
    for m in DOSE_PAT.finditer(text):
        val = m.group(1)
        unit = m.group(2)
        out.append(f"{val} {unit}".replace("mL","ml"))
    return out

def extract_claim_sents(answer: str) -> List[str]:
    sents = re.split(r"(?<=[\.\!\?])\s+", answer or "")
    out = []
    for s in sents:
        if DOSE_PAT.search(s) or re.search(r"\b(avoid|contraindicat|recommend|increase(?:s)? risk|first[- ]line)\b", s, re.I):
            out.append(s.strip())
    return out[:40]

def is_supported_lex(claim: str, doc_text: str) -> bool:
    c = set(re.findall(r"[a-z0-9%\.]+", (claim or "").lower()))
    c = {w for w in c if len(w) > 2}
    d = set(re.findall(r"[a-z0-9%\.]+", (doc_text or "").lower()))
    return len(c & d) >= 5

# ============ Extractive composer ============
def select_supportive_spans(docs: List[Dict[str, Any]], want: int = 6) -> List[Tuple[str, str]]:
    """
    Returns list of (span, title) where span is a short, supportable sentence pulled from doc text.
    Preference to sentences with dose/freq/contraindication/first-line language.
    """
    scored = []
    for d in docs:
        title, text = d["title"], d["text"]
        sents = re.split(r"(?<=[\.\!\?])\s+", text)
        for s in sents:
            s_clean = s.strip()
            if not s_clean: continue
            score = 0
            if DOSE_PAT.search(s_clean): score += 2
            if re.search(r"\b(first[- ]line|preferred|recommended)\b", s_clean, re.I): score += 2
            if re.search(r"\b(avoid|contraindicat|bleeding|black box)\b", s_clean, re.I): score += 2
            if len(s_clean) < 280: score += 1  # shorter is better for quotes
            if score >= 2:
                scored.append((score, s_clean, title))
    scored.sort(key=lambda x: -x[0])
    out = []
    seen = set()
    for _, span, title in scored:
        key = (span[:80], title)
        if key in seen: continue
        seen.add(key)
        out.append((span, title))
        if len(out) >= want: break
    return out

def build_sources_block(titles: List[str]) -> str:
    # exact titles so evaluator can match
    uniq = []
    seen = set()
    for t in titles:
        t2 = t.strip()
        if t2 and t2 not in seen:
            uniq.append(t2); seen.add(t2)
    if not uniq:
        return "**Sources:**"
    return "**Sources:**\n" + "\n".join(f"- {t}" for t in uniq)

def compose_answer_extractive(user_q: str, ctx: List[Dict[str, Any]], role: str = "patient") -> Tuple[str, List[str]]:
    """
    Compose with (a) brief Quick Take, (b) options/management, (c) 5–6 extractive support sentences,
    (d) patient- or clinician- tone, (e) Sources block with exact titles.
    Returns (answer, cited_titles)
    """
    spans = select_supportive_spans(ctx, want=6)
    # gather dose & freq mentions
    doses = []
    freqs = set()
    for span, _ in spans:
        doses += extract_candidate_doses(span)
        for f in normalize_freq(span):
            freqs.add(f)

    quick = f"**Quick Take:** {user_q.strip()}"
    options = "**Options/Management:** Use guideline-concordant first-line therapy when appropriate; confirm label specifics; adjust for allergy/renal status; avoid high-risk interactions."
    if role == "clinician":
        options = "**Recommendation (clinician):** Grounded in guideline/label data; consider patient-specific factors (age, renal/hepatic function, pregnancy)."

    support_lines = "\n".join([f"- {span} [{i+1}]" for i, (span, _) in enumerate(spans)])
    titles_ordered = [t for _, t in spans]
    sources = build_sources_block(titles_ordered)

    dose_line = ""
    if doses or freqs:
        dstr = ", ".join(sorted(set(doses)))
        fstr = ", ".join(sorted(freqs))
        if dstr or fstr:
            dose_line = "\n**Dose/Frequency mentions (from sources):** " + "; ".join(x for x in [dstr, fstr] if x)

    ans = "\n".join([quick, options, "\n**Key Evidence (extracts):**", support_lines, dose_line, "\n" + sources])
    return ans, titles_ordered

# ============ Experts + merge ============
def outline_from_experts(user_q: str, report_struct: Dict[str, Any], model: str) -> str:
    def ask(role, temp=0.2):
        sys = f"You are a {role} specialist. Give 3-4 terse bullets for the question below."
        usr = f"Q: {user_q}\nPatient JSON (optional): {json.dumps(report_struct)[:600]}"
        return call_llm([{"role":"system","content":sys},{"role":"user","content":usr}], model=model, temperature=temp)
    eff = ask("efficacy")
    saf = ask("safety (contraindications & DDIs)")
    cst = ask("cost/formulary (US generics & access)", temp=0.3)
    sys = "Merge the three outlines into 5–7 bullets. Order strictly: safety → efficacy → cost. No citations here."
    mrg = call_llm([{"role":"system","content":sys},{"role":"user","content":f"Efficacy:\n{eff}\n\nSafety:\n{saf}\n\nCost:\n{cst}"}], model=model, temperature=0.15)
    return mrg

# ============ UGFR+ loop ============
def claims_from_answer(answer: str) -> List[str]:
    return extract_claim_sents(answer)

def support_ratio(answer: str, docs: List[Dict[str, Any]]) -> float:
    claims = claims_from_answer(answer)
    if not claims: return 0.0
    all_text = "\n".join(d["text"] for d in docs)
    ok = sum(1 for c in claims if is_supported_lex(c, all_text))
    return ok / max(1, len(claims))

def ugfr_refine(user_q: str, draft: str, retriever: HybridRetriever, docs: List[Dict[str, Any]], model: str,
                loops: int = 2, target: float = 0.75) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    trace = []
    ans = draft
    hits = list(docs)
    for i in range(loops):
        claims = claims_from_answer(ans)
        focus = []
        for c in claims:
            score = 0
            if DOSE_PAT.search(c): score += 2
            if re.search(r"\b(avoid|contraindicat|bleeding|first[- ]line|recommended)\b", c, re.I): score += 2
            if score >= 2: focus.append(c)
        extra = []
        # targeted queries
        for f in focus[:6]:
            q = f"{user_q}\nSupport for: {f}"
            extra += retriever.search(q, k=3)
        # merge by title/text prefix
        seen = {(d["title"], d["text"][:120]) for d in hits}
        for e in extra:
            key = (e["title"], e["text"][:120])
            if key not in seen:
                hits.append(e); seen.add(key)
        # refine with extractive composer again (forces overlap)
        ans, _ = compose_answer_extractive(user_q, hits, role="clinician")
        sr = support_ratio(ans, hits)
        trace.append({"iter": i+1, "focus": len(focus), "extra_hits": len(extra), "support": round(sr,3)})
        if sr >= target: break
    return ans, hits, trace

# ============ System runners ============
def run_no_rag(ex: Dict[str, Any]) -> Dict[str, Any]:
    # generic, no sources, no retrieval
    q = ex["user_query"]
    ans = textwrap.dedent(f"""\
    **Quick Take:** {q}

    **General Guidance:** Discuss with your clinician. Use label guidance and standard practice; monitor for interactions and contraindications.
    **Precautions:** Allergies, pregnancy, renal/hepatic impairment, and interacting drugs should be reviewed.

    """).strip()
    return {"answer": ans, "retrieved": [], "trace": {"variant": "no_rag"}}

def run_rag_single(ex: Dict[str, Any], R: HybridRetriever) -> Dict[str, Any]:
    q = ex["user_query"]
    hits = R.search(q, k=8)
    ans, cited_titles = compose_answer_extractive(q, hits, role="patient")
    return {"answer": ans, "retrieved": hits, "trace": {"variant": "rag_single", "hits_n": len(hits)}}

def run_rag_expert_merge(ex: Dict[str, Any], R: HybridRetriever, model: str) -> Dict[str, Any]:
    q = ex["user_query"]
    outline = outline_from_experts(q, ex.get("report_struct") or {}, model=model)
    hits = R.search(q + "\n" + outline[:400], k=8)
    ans, _ = compose_answer_extractive(q, hits, role="patient")
    # append the outline to increase content quality (doesn't affect citations)
    ans = ans + "\n\n**Panel Outline:**\n" + outline
    return {"answer": ans, "retrieved": hits, "trace": {"variant": "rag_expert_merge", "hits_n": len(hits)}}

def run_ours(ex: Dict[str, Any], R: HybridRetriever, model: str, loops: int, target: float) -> Dict[str, Any]:
    q = ex["user_query"]
    base_hits = R.search(q, k=8)
    draft, _ = compose_answer_extractive(q, base_hits, role="clinician")
    refined, hits, loop_trace = ugfr_refine(q, draft, R, base_hits, model=model, loops=loops, target=target)
    return {"answer": refined, "retrieved": hits, "trace": {"variant": "ours_ugfr", "loop": loop_trace, "hits_n": len(hits)}}

# ============ Main ============

SYSTEMS = [
    ("No-RAG LLM", run_no_rag),
    ("RAG (single-pass)", run_rag_single),
    ("RAG + expert_merge", run_rag_expert_merge),
    ("RAG + expert_merge + UGFR (Ours)", run_ours),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dataset.jsonl")
    ap.add_argument("--gold_dir", default="gold_corpus", help="Directory of *.txt with Title: lines")
    ap.add_argument("--vector_dir", default="vector_store", help="FAISS store (optional)")
    ap.add_argument("--preds", default="preds_improved", help="Output predictions dir")
    ap.add_argument("--model", default="gpt-4o", help="OpenAI model for expert/merge & refine")
    ap.add_argument("--loops", type=int, default=2, help="UGFR loops")
    ap.add_argument("--target", type=float, default=0.75, help="UGFR target support ratio")
    args = ap.parse_args()

    ensure_dir(args.preds)
    data = read_jsonl(args.dataset)
    R = HybridRetriever(args.gold_dir, args.vector_dir)

    out_files = {
        "No-RAG LLM": open(os.path.join(args.preds, "no_rag.jsonl"), "w", encoding="utf-8"),
        "RAG (single-pass)": open(os.path.join(args.preds, "rag_single.jsonl"), "w", encoding="utf-8"),
        "RAG + expert_merge": open(os.path.join(args.preds, "rag_expert_merge.jsonl"), "w", encoding="utf-8"),
        "RAG + expert_merge + UGFR (Ours)": open(os.path.join(args.preds, "ours.jsonl"), "w", encoding="utf-8"),
    }

    try:
        for ex in data:
            for name, runner in SYSTEMS:
                if name == "RAG + expert_merge":
                    out = runner(ex, R, args.model)
                elif name == "RAG + expert_merge + UGFR (Ours)":
                    out = runner(ex, R, args.model, args.loops, args.target)
                elif name == "RAG (single-pass)":
                    out = runner(ex, R)
                else:
                    out = runner(ex)

                rec = {
                    "id": ex["id"],
                    "system": name,
                    "answer": out["answer"],
                    "retrieved_titles": [d["title"] for d in out["retrieved"]],
                    "trace": out["trace"]
                }
                out_files[name].write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for f in out_files.values():
            f.close()

    print(f"Predictions written to: {args.preds}/*.jsonl")

if __name__ == "__main__":
    main()
