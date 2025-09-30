# paper_template/utils/support.py
import re
from typing import List, Dict

TOKEN_RE = re.compile(r"[a-z0-9%\.]+")

def tokenize(s: str) -> List[str]:
    return [w for w in TOKEN_RE.findall((s or "").lower()) if len(w) > 2]

def is_supported(claim: str, hits_text: str, min_overlap_tokens: int = 4) -> bool:
    c = set(tokenize(claim))
    h = set(tokenize(hits_text))
    return len(c & h) >= min_overlap_tokens

def best_evidence_sentences(text: str, want: int = 5) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[\.!?])\\s+", text or "") if s.strip()]
    scored = []
    for s in sents:
        sc = 0
        if re.search(r"\b(recommend|first[- ]line|avoid|contraindicat|dose|q\d+h|bid|tid|q12h)\b", s, re.I): sc += 2
        if len(s) < 260: sc += 1
        if sc >= 2:
            scored.append((sc, s))
    scored.sort(key=lambda x: -x[0])
    out = []
    seen = set()
    for _, s in scored:
        k = s[:100]
        if k in seen: continue
        seen.add(k)
        out.append(s)
        if len(out) >= want: break
    return out
