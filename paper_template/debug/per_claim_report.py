# paper_template/debug/per_claim_report.py
from __future__ import annotations
import re
from typing import List, Tuple

TOK = re.compile(r"[a-z0-9%\.]+")

def overlap_tokens(a: str, b: str) -> Tuple[int, List[str]]:
    aa = {w for w in TOK.findall((a or "").lower()) if len(w) > 2}
    bb = {w for w in TOK.findall((b or "").lower()) if len(w) > 2}
    inter = sorted(aa & bb)
    return len(inter), inter

def explain_mismatch(claim: str, text: str, min_tokens: int = 4) -> str:
    n, inter = overlap_tokens(claim, text)
    if n >= min_tokens:
        return f"OK ({n} common: {', '.join(inter[:6])}...)"
    return f"LOW OVERLAP ({n}) — add more extractive phrasing or quote sentences containing: {', '.join(sorted(set(TOK.findall(claim.lower())))[:8])}"
