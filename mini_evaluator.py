#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
mini_evaluator.py
-----------------
A fresh, dependency-light evaluator for the new test set.

Inputs:
  --dataset dataset.jsonl
  --gold_dir gold_corpus
  --preds    preds/            # folder containing *.jsonl with model outputs (one file per system or mixed)
  --out_dir  results_paper

Each preds JSON line must include:
  id: string
  system: one of
    - "No-RAG LLM"
    - "RAG (single-pass)"
    - "RAG + expert_merge"
    - "RAG + expert_merge + UGFR (Ours)"
  answer: string
  retrieved_titles: [optional list of titles used to attribute]

Outputs:
  - results_paper/metrics_by_system.csv
  - results_paper/metrics_by_example.csv
  - results_paper/summary_table.tex
  - results_paper/summary.json
"""

from __future__ import annotations
import os, re, json, glob, csv, argparse
from typing import Dict, Any, List, Tuple
from collections import defaultdict, Counter

SYSTEMS = [
    "No-RAG LLM",
    "RAG (single-pass)",
    "RAG + expert_merge",
    "RAG + expert_merge + UGFR (Ours)",
]

DOSE_VAL = re.compile(r"\b(\d+(?:\.\d+)?)\s?(mg|mcg|g|ml|mL|iu|units|%)\b", re.I)
FREQ = re.compile(r"\b(q\d{1,2}h|qhs|qid|tid|bid|qod|q4-6h|prn|daily|once daily|twice daily|every\s+\d+\s*hours?)\b", re.I)

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            out.append(json.loads(s))
    return out

def load_dataset(path: str) -> Dict[str, Dict[str, Any]]:
    items = {}
    for row in read_jsonl(path):
        items[row["id"]] = row
    return items

def load_preds(preds_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    by_id = defaultdict(list)
    for p in glob.glob(os.path.join(preds_dir, "*.jsonl")):
        rows = read_jsonl(p)
        for r in rows:
            if "id" in r and "system" in r and "answer" in r:
                by_id[r["id"]].append(r)
    return by_id

def tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())

def overlap_support(text: str, claim: str, k: int = 4) -> bool:
    a = set(t for t in tokenize(text) if len(t) > 2)
    c = set(t for t in tokenize(claim) if len(t) > 2)
    return len(a & c) >= k

def extract_sources(answer: str) -> List[str]:
    # read titles after heading "Sources" or "References"
    m = re.search(r"(?si)(?:^|\n)(?:sources?|references?)\s*:\s*(.+)$", answer)
    if not m:
        return []
    block = m.group(1)
    lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", ln.strip()) for ln in block.splitlines() if ln.strip()]
    out = []
    for ln in lines:
        if re.match(r"^[A-Z][A-Za-z0-9\s\-]{0,30}:$", ln): break
        out.append(re.sub(r"[\[\]]", "", ln))
    return [t.strip()[:120] for t in out if t.strip()]

def parse_doses(answer: str) -> Tuple[List[Tuple[float,str]], List[str]]:
    doses = []
    for m in DOSE_VAL.finditer(answer or ""):
        doses.append((float(m.group(1)), m.group(2).lower()))
    freqs = [m.group(0).lower() for m in FREQ.finditer(answer or "")]
    return doses, freqs

def dose_accuracy(answer: str, gold_doses: List[Dict[str, Any]]) -> float:
    if not gold_doses: return 0.0
    doses, freqs = parse_doses(answer)
    matched = 0.0
    for g in gold_doses:
        gmin = g.get("min_mg"); gmax = g.get("max_mg")
        gunit = (g.get("unit") or "").lower()
        gfreq = (g.get("freq") or "").lower()
        ok = False
        for val, unit in doses:
            if unit != gunit: continue
            # if range provided, use it; else try exact integer match
            if gmin is not None and gmax is not None:
                if gmin <= val <= gmax:
                    ok = True
                    break
            else:
                dose_str = f"{int(val) if float(val).is_integer() else val} {unit}"
                if dose_str.lower() == (g.get("dose") or "").lower():
                    ok = True
                    break
        if ok:
            if gfreq:
                matched += 1.0 if gfreq in freqs else 0.5
            else:
                matched += 1.0
    matched = min(matched, float(len(gold_doses)))
    return matched / max(1, len(gold_doses))

def citation_metrics(answer: str, retrieved_titles: List[str], target_titles: List[str], claims: List[str]) -> Tuple[float, float]:
    """Returns (precision, coverage)."""
    cited = [t.lower() for t in extract_sources(answer)]
    retrieved = set((t or "").lower() for t in retrieved_titles or [])
    target = set((t or "").lower() for t in target_titles or [])

    if not claims:
        return (0.0, 0.0)

    good = 0
    covered = 0
    # A claim is precise if any cited title is in retrieved AND in the target set (strict).
    for c in claims:
        claim_good = False
        for t in cited:
            if t in retrieved and t in target:
                claim_good = True
                break
        if claim_good:
            good += 1
        # Coverage: did they cite at least one target source somewhere?
        if any((t in target) for t in cited):
            covered += 1
    precision = good / max(1, len(claims))
    coverage = covered / max(1, len(claims))
    return (precision, coverage)

def extract_claims(answer: str) -> List[str]:
    sents = re.split(r"(?<=[\.\!\?])\s+", answer or "")
    claims = []
    for s in sents:
        if any(k in s.lower() for k in ["recommend", "avoid", "contraindicat", "dose", "every", "mg", "hold breath", "take with", "monitor", "risk"]):
            claims.append(s.strip())
    return claims[:40]

def evaluate(dataset_path: str, gold_dir: str, preds_dir: str, out_dir: str):
    ensure_dir(out_dir)
    data = load_dataset(dataset_path)
    preds_by_id = load_preds(preds_dir)

    per_ex = []
    agg = defaultdict(lambda: {"n":0, "support":0.0, "dose":0.0, "cit_p":0.0, "cit_c":0.0, "halluc":0.0})

    for ex_id, ex in data.items():
        gold = ex.get("gold", {})
        target_titles = gold.get("target_sources", [])
        gold_doses = gold.get("doses", [])
        # Gather all system predictions for this id
        for pred in preds_by_id.get(ex_id, []):
            sysname = pred.get("system")
            if sysname not in SYSTEMS:
                continue
            ans = pred.get("answer", "")
            ret_titles = pred.get("retrieved_titles") or []
            claims = extract_claims(ans)

            # Support: lexical overlap between any target file text and each claim
            # Load all gold texts once per system (small data)
            gold_text = ""
            # Accumulate all corpus files that match any target title
            for fname in os.listdir(gold_dir):
                if not fname.endswith(".txt"): continue
                with open(os.path.join(gold_dir, fname), "r", encoding="utf-8") as f:
                    txt = f.read()
                # compare title line
                m = re.search(r"^Title:\s*(.+)$", txt, flags=re.M)
                title = (m.group(1).strip() if m else "").lower()
                if title in [t.lower() for t in target_titles]:
                    gold_text += "\n" + txt

            supported = 0
            for c in claims:
                if overlap_support(gold_text, c, k=4):
                    supported += 1
            support_ratio = (supported / max(1, len(claims))) if claims else 0.0

            # Hallucination = fraction of claims not supported
            halluc = 0.0 if not claims else (1.0 - support_ratio)

            # Dose
            dacc = dose_accuracy(ans, gold_doses)

            # Citations
            cit_p, cit_c = citation_metrics(ans, ret_titles, target_titles, claims)

            per_ex.append({
                "id": ex_id,
                "system": sysname,
                "support_ratio": round(support_ratio, 4),
                "dose_accuracy": round(dacc, 4),
                "citation_precision": round(cit_p, 4),
                "citation_coverage": round(cit_c, 4),
                "hallucination_rate": round(halluc, 4),
                "claims_n": len(claims)
            })

            a = agg[sysname]
            a["n"] += 1
            a["support"] += support_ratio
            a["dose"] += dacc
            a["cit_p"] += cit_p
            a["cit_c"] += cit_c
            a["halluc"] += halluc

    # Aggregate
    header_sys = ["System","Support Ratio ↑","Dose Acc. ↑","Citation Precision ↑","Hallucination ↓","Citation Coverage (debug)"]
    rows_sys = []
    for s in SYSTEMS:
        a = agg[s]
        n = max(1, a["n"])
        rows_sys.append({
            "System": s,
            "Support Ratio ↑": round(a["support"]/n, 2),
            "Dose Acc. ↑": f"{round(100*(a['dose']/n))}%",
            "Citation Precision ↑": f"{round(100*(a['cit_p']/n))}%",
            "Hallucination ↓": f"{round(100*(a['halluc']/n))}%",
            "Citation Coverage (debug)": f"{round(100*(a['cit_c']/n))}%"
        })

    # Write CSVs
    with open(os.path.join(out_dir, "metrics_by_example.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_ex[0].keys()) if per_ex else
                           ["id","system","support_ratio","dose_accuracy","citation_precision","citation_coverage","hallucination_rate","claims_n"])
        w.writeheader()
        for r in per_ex:
            w.writerow(r)

    with open(os.path.join(out_dir, "metrics_by_system.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header_sys)
        w.writeheader()
        for r in rows_sys:
            w.writerow(r)

    # LaTeX table (paper)
    latex = []
    latex.append("\\begin{table}[ht]\\centering")
    latex.append("\\caption{Evaluation on the new pharmacy test set.}")
    latex.append("\\label{tab:new_results}")
    latex.append("\\begin{tabular}{lcccc}")
    latex.append("\\toprule")
    latex.append("\\textbf{System} & \\textbf{Factual (proxy)} & \\textbf{Dose Acc.} & \\textbf{Citation Prec.} & \\textbf{Halluc.} \\\\")
    latex.append("\\midrule")
    for r in rows_sys:
        # Factual proxy = Support Ratio ↑ (already 0..1) × 100%
        fp = f"{round(100*float(r['Support Ratio ↑']))}\\%"
        latex.append(f"{r['System']} & {fp} & {r['Dose Acc. ↑']} & {r['Citation Precision ↑']} & {r['Hallucination ↓']} \\\\")
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    with open(os.path.join(out_dir, "summary_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(latex) + "\n")

    # JSON
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"by_system": rows_sys, "by_example": per_ex}, f, indent=2, ensure_ascii=False)

    print("\n=== Done ===")
    print(f"Wrote: {os.path.join(out_dir, 'metrics_by_example.csv')}")
    print(f"Wrote: {os.path.join(out_dir, 'metrics_by_system.csv')}")
    print(f"Wrote: {os.path.join(out_dir, 'summary_table.tex')}")
    print(f"Wrote: {os.path.join(out_dir, 'summary.json')}")
    if not per_ex:
        print("NOTE: No predictions were found that matched dataset IDs. Create JSONLs under --preds and re-run.")

def main():
    ap = argparse.ArgumentParser(description="Evaluate new pharmacy test set")
    ap.add_argument("--dataset", required=True, help="dataset.jsonl from make_paper_testset.py")
    ap.add_argument("--gold_dir", required=True, help="gold_corpus directory")
    ap.add_argument("--preds", required=True, help="folder with *.jsonl predictions")
    ap.add_argument("--out_dir", default="results_paper", help="output folder")
    args = ap.parse_args()
    evaluate(args.dataset, args.gold_dir, args.preds, args.out_dir)

if __name__ == "__main__":
    main()
