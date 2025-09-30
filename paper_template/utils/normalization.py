# paper_template/utils/normalization.py
import re
from typing import List, Dict

def normalize_title_exact(t: str) -> str:
    # We keep titles exact—just trim spaces.
    return (t or "").strip()

def canonical_freq_tokens(text: str, freq_aliases: Dict[str, str]) -> List[str]:
    s = (text or "").lower()
    out = set()
    # direct aliases
    for k, v in freq_aliases.items():
        if k in s:
            out.add(v)
    # direct canonical tokens
    for tok in ["q8h","q12h","bid","tid","qid","daily","qhs","prn","qod","q4-6h"]:
        if re.search(rf"\\b{tok}\\b", s):
            out.add(tok)
    # heuristic: "every X hours"
    m = re.search(r"every\\s+(\\d{1,2})\\s*hours?", s)
    if m:
        n = m.group(1)
        out.add(f"q{n}h")
    return sorted(out)
