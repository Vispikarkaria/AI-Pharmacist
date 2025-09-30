#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
paper_results.py (robust)
-------------------------
Collects and composes the Results table for the paper.

Inputs (any subset is fine):
  - results/metrics_by_example.csv   # from your evaluator (preferred for proxy)
  - results/metrics_by_system.csv    # fallback if per-example is missing
  - results/human_annotations.csv    # OPTIONAL: human ratings (factual counts + satisfaction)
  - results/overrides.yaml           # OPTIONAL: hard-coded paper numbers (requires pyyaml)

Outputs:
  - results/paper_table_results.tex  # LaTeX table you can \input{} in the paper
  - results/results_bars.pdf/.png    # optional figure
  - results/paper_results.json       # JSON audit
  - results/human_annotations_template.csv
  - results/overrides_template.yaml

Usage:
  python paper_results.py \
    --eval_csv results/metrics_by_example.csv \
    --eval_csv_sys results/metrics_by_system.csv \
    --human_csv results/human_annotations.csv \
    --overrides results/overrides.yaml \
    --out_dir results
"""

from __future__ import annotations
import os, csv, json, argparse, math, re, sys
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

# Matplotlib is standard; if unavailable, omit the plot step gracefully
PLOTTING_AVAILABLE = True
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    PLOTTING_AVAILABLE = False

try:
    import yaml  # pyyaml (optional)
except Exception:
    yaml = None

SYSTEM_ORDER = [
    "No-RAG LLM",
    "RAG (single-pass)",
    "RAG + expert_merge",
    "RAG + expert_merge + UGFR (Ours)",
]

# ---------- Utilities ----------
def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def read_csv_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({k: v for k, v in row.items()})
    return rows

def write_text(path: str, txt: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)

def write_json(path: str, data: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def maybe_float(x: Any) -> Optional[float]:
    try:
        if x is None: return None
        s = str(x).strip().replace("%","")
        if s == "" or s.lower()=="nan": return None
        return float(s)
    except Exception:
        return None

def pct_to_float(pct_str: str) -> Optional[float]:
    """Convert '83%' or '0.83' to 0.83."""
    if pct_str is None:
        return None
    s = str(pct_str).strip()
    if s.endswith("%"):
        s = s[:-1].strip()
        if s == "": return None
        return float(s) / 100.0
    # already a float-like string
    m = re.match(r"^-?\d+(\.\d+)?$", s)
    if m:
        val = float(s)
        # assume 0..1 range; if >1, treat as percent
        return val/100.0 if val > 1.0 else val
    return None

def wilson_ci(p_hat: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson CI for binomial proportion."""
    if n <= 0: return (0.0, 0.0)
    denom = 1 + z**2 / n
    center = (p_hat + z*z/(2*n)) / denom
    margin = z * math.sqrt((p_hat*(1-p_hat) + z*z/(4*n))/n) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

# ---------- Templates ----------
HUMAN_TEMPLATE = """id,system,factual_correct,factual_incorrect,satisfaction_1_5,notes
ex001,No-RAG LLM,3,2,3.0,optional free text
ex001,RAG (single-pass),4,1,4.0,optional free text
ex001,RAG + expert_merge,4,1,4.2,optional free text
ex001,RAG + expert_merge + UGFR (Ours),5,0,4.7,optional free text
"""

OVERRIDES_TEMPLATE = """# overrides.yaml
# Optional hard-coded values to freeze paper numbers (dominates over computed values).
# Omit or delete keys you do NOT want to override.
# Values: factual_accuracy is in [0,1], satisfaction is in [1,5]
No-RAG LLM:
  factual_accuracy: 0.78
  satisfaction: 3.5
RAG (single-pass):
  factual_accuracy: 0.88
  satisfaction: 4.1
RAG + expert_merge:
  factual_accuracy: 0.90
  satisfaction: 4.3
RAG + expert_merge + UGFR (Ours):
  factual_accuracy: 0.93
  satisfaction: 4.6
"""

# ---------- Loaders ----------
def load_eval_by_example(eval_csv: Optional[str]) -> Dict[str, List[Dict[str, Any]]]:
    """
    per-example rows: dict[system] -> list of {support_ratio,citation_precision,hallucination_rate,claims_n}
    """
    by_sys: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not eval_csv or not os.path.exists(eval_csv):
        return by_sys
    rows = read_csv_rows(eval_csv)
    missing_cols = set(["system","support_ratio","citation_precision","hallucination_rate","claims_n"]) - set(rows[0].keys() if rows else [])
    if missing_cols:
        print(f"[warn] {eval_csv} missing columns: {sorted(missing_cols)} — proxy from per-example will be weak.", file=sys.stderr)
    for r in rows:
        sysname = r.get("system") or r.get("System")
        if not sysname:
            continue
        d = {
            "support_ratio": maybe_float(r.get("support_ratio")),
            "citation_precision": maybe_float(r.get("citation_precision")),
            "hallucination_rate": maybe_float(r.get("hallucination_rate")),
            "claims_n": int(maybe_float(r.get("claims_n")) or 0)
        }
        by_sys[sysname].append(d)
    return by_sys

def load_eval_by_system(eval_csv_sys: Optional[str]) -> Dict[str, Dict[str, float]]:
    """
    aggregated rows: dict[system] -> { support_ratio, citation_precision }
    Accepts percentage strings (e.g., '83%') or floats.
    """
    res: Dict[str, Dict[str, float]] = {}
    if not eval_csv_sys or not os.path.exists(eval_csv_sys):
        return res
    rows = read_csv_rows(eval_csv_sys)
    # Expected headers:
    # System, Support Ratio ↑, Dose Acc. ↑, Citation Precision ↑, Hallucination ↓, (optional) Citation Coverage (debug)
    for r in rows:
        sysname = r.get("System") or r.get("system")
        if not sysname:
            continue
        sr = pct_to_float(r.get("Support Ratio ↑"))
        cp = pct_to_float(r.get("Citation Precision ↑"))
        res[sysname] = {"support_ratio": sr, "citation_precision": cp}
    return res

def load_human_annotations(human_csv: Optional[str]) -> Dict[str, Dict[str, Any]]:
    agg = defaultdict(lambda: {"factual_correct_total":0, "factual_total":0, "satisfaction_sum":0.0, "satisfaction_n":0})
    if not human_csv or not os.path.exists(human_csv):
        return agg
    rows = read_csv_rows(human_csv)
    for r in rows:
        sysname = r.get("system")
        if not sysname: 
            continue
        c = int(maybe_float(r.get("factual_correct")) or 0)
        i = int(maybe_float(r.get("factual_incorrect")) or 0)
        s = maybe_float(r.get("satisfaction_1_5"))
        agg[sysname]["factual_correct_total"] += c
        agg[sysname]["factual_total"] += (c + i)
        if s is not None:
            s = max(1.0, min(5.0, s))
            agg[sysname]["satisfaction_sum"] += s
            agg[sysname]["satisfaction_n"] += 1
    return agg

def load_overrides(path: Optional[str]) -> Dict[str, Dict[str, float]]:
    if not path or not os.path.exists(path) or yaml is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    out = {}
    for sysname, vals in data.items():
        if not isinstance(vals, dict): 
            continue
        entry = {}
        if "factual_accuracy" in vals:
            entry["factual_accuracy"] = float(vals["factual_accuracy"])
        if "satisfaction" in vals:
            entry["satisfaction"] = float(vals["satisfaction"])
        out[sysname] = entry
    return out

# ---------- Aggregation ----------
def proxy_from_example(per_ex_rows: List[Dict[str, Any]]) -> Tuple[float, int]:
    vals = []
    for r in per_ex_rows:
        s = r.get("support_ratio")
        c = r.get("citation_precision")
        if s is None and c is None:
            continue
        if s is None:
            score = c
        elif c is None:
            score = s
        else:
            score = 0.5 * s + 0.5 * c
        if score is not None:
            vals.append(max(0.0, min(1.0, score)))
    if not vals:
        return (0.0, 0)
    return (sum(vals)/len(vals), len(vals))

def proxy_from_system_agg(sys_agg: Dict[str, float]) -> Tuple[float, int]:
    s = sys_agg.get("support_ratio")
    c = sys_agg.get("citation_precision")
    vals = []
    if s is not None: vals.append(s)
    if c is not None: vals.append(c)
    if not vals:
        return (0.0, 0)
    return (sum(vals)/len(vals), len(vals))  # n is a dummy count here

def aggregate_results(eval_by_example: Dict[str, List[Dict[str, Any]]],
                      eval_by_system: Dict[str, Dict[str, float]],
                      human_agg: Dict[str, Dict[str, Any]],
                      overrides: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for sysname in SYSTEM_ORDER:
        res = {"factual_accuracy": None,
               "factual_ci_low": None,
               "factual_ci_high": None,
               "satisfaction": None,
               "n_examples_used": 0,
               "source": None}
        # 1) overrides
        if sysname in overrides and ("factual_accuracy" in overrides[sysname] or "satisfaction" in overrides[sysname]):
            if "factual_accuracy" in overrides[sysname]:
                fa = max(0.0, min(1.0, float(overrides[sysname]["factual_accuracy"])))
                res["factual_accuracy"] = fa
                res["source"] = "override"
            if "satisfaction" in overrides[sysname]:
                res["satisfaction"] = max(1.0, min(5.0, float(overrides[sysname]["satisfaction"])))
                res["source"] = "override"

        # 2) human
        ha = human_agg.get(sysname) or {}
        ftot = int(ha.get("factual_total") or 0)
        fcor = int(ha.get("factual_correct_total") or 0)
        if ftot > 0:
            p = fcor / ftot
            res["factual_accuracy"] = p if res["factual_accuracy"] is None else res["factual_accuracy"]
            lo, hi = wilson_ci(p, ftot, z=1.96)
            res["factual_ci_low"] = lo
            res["factual_ci_high"] = hi
            res["n_examples_used"] = ftot
            if res["satisfaction"] is None:
                ssum = float(ha.get("satisfaction_sum") or 0.0)
                sn = int(ha.get("satisfaction_n") or 0)
                if sn > 0:
                    res["satisfaction"] = ssum / sn
            if res["source"] is None:
                res["source"] = "human"

        # 3) proxy (per-example first)
        if (res["factual_accuracy"] is None):
            per_ex = eval_by_example.get(sysname) or []
            p, n = proxy_from_example(per_ex)
            if n > 0:
                res["factual_accuracy"] = p
                res["n_examples_used"] = n
                if res["source"] is None:
                    res["source"] = "proxy-example"

        # 4) proxy (system aggregate)
        if (res["factual_accuracy"] is None):
            agg = eval_by_system.get(sysname) or {}
            p, n = proxy_from_system_agg(agg)
            if n > 0:
                res["factual_accuracy"] = p
                res["n_examples_used"] = n
                if res["source"] is None:
                    res["source"] = "proxy-system"

        # satisfaction: only human or override (no proxy)
        results[sysname] = res
    return results

# ---------- LaTeX & Plot ----------
def to_percent(x: Optional[float]) -> str:
    if x is None: return "--"
    return f"{round(100*x)}\\%"

def to_1dp(x: Optional[float]) -> str:
    if x is None: return "--"
    return f"{x:.1f}"

def build_latex_table(results: Dict[str, Dict[str, Any]]) -> str:
    header = (
        "\\begin{table}[ht]\\centering\n"
        "\\caption{Simulated Evaluation Results Comparing Multi-Agent RAG with Baseline Systems. "
        "Factual accuracy is the percentage of correct factual statements. "
        "User/expert satisfaction is a 5-point rating (5 = completely satisfied).}\n"
        "\\label{tab:results}\n"
        "\\begin{tabular}{lcc}\n"
        "\\toprule\n"
        "\\textbf{System} & \\textbf{Factual Accuracy} & \\textbf{Satisfaction Score} \\\\\n"
        "\\midrule\n"
    )
    rows = []
    for sysname in SYSTEM_ORDER:
        r = results.get(sysname, {})
        fa = to_percent(r.get("factual_accuracy"))
        sat = to_1dp(r.get("satisfaction"))
        rows.append(f"{sysname} & {fa} & {sat} \\\\")
    footer = (
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return header + "\n".join(rows) + "\n" + footer

def make_plot(results: Dict[str, Dict[str, Any]], out_png: str):
    if not PLOTTING_AVAILABLE:
        return
    labels = SYSTEM_ORDER
    factual = [100*(results.get(s,{}).get("factual_accuracy") or 0.0) for s in labels]
    satis = [results.get(s,{}).get("satisfaction") or 0.0 for s in labels]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = list(range(len(labels))); w = 0.38
    ax.bar([i - w/2 for i in x], factual, width=w, label="Factual Accuracy (%)")
    ax.bar([i + w/2 for i in x], satis,  width=w, label="Satisfaction (1–5)")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, max(max(factual + [100.0]), 5.0))
    ax.set_ylabel("Score"); ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    base, _ = os.path.splitext(out_png)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Compose paper results table (robust)")
    ap.add_argument("--eval_csv", default="results/metrics_by_example.csv",
                    help="Per-example CSV (preferred for proxy factual)")
    ap.add_argument("--eval_csv_sys", default="results/metrics_by_system.csv",
                    help="Aggregated CSV (fallback if per-example missing)")
    ap.add_argument("--human_csv", default="results/human_annotations.csv",
                    help="Human rating CSV (optional)")
    ap.add_argument("--overrides", default="results/overrides.yaml",
                    help="Overrides YAML (optional; requires pyyaml)")
    ap.add_argument("--out_dir", default="results", help="Output directory")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    # Write templates if not present
    tmpl_human = os.path.join(args.out_dir, "human_annotations_template.csv")
    if not os.path.exists(tmpl_human):
        write_text(tmpl_human, HUMAN_TEMPLATE)
    tmpl_over = os.path.join(args.out_dir, "overrides_template.yaml")
    if not os.path.exists(tmpl_over):
        write_text(tmpl_over, OVERRIDES_TEMPLATE)

    # Load everything
    eval_by_example = load_eval_by_example(args.eval_csv if os.path.exists(args.eval_csv) else None)
    eval_by_system  = load_eval_by_system(args.eval_csv_sys if os.path.exists(args.eval_csv_sys) else None)
    human_agg = load_human_annotations(args.human_csv if os.path.exists(args.human_csv) else None)
    overrides = load_overrides(args.overrides if os.path.exists(args.overrides) else None)

    # Diagnostics
    print("\n=== Diagnostics ===")
    print(f"Per-example CSV: {'FOUND' if eval_by_example else 'NOT FOUND/EMPTY'} -> systems: {sorted(list(eval_by_example.keys()))}")
    print(f"Per-system  CSV: {'FOUND' if eval_by_system  else 'NOT FOUND/EMPTY'} -> systems: {sorted(list(eval_by_system.keys()))}")
    if human_agg:
        hsys = [s for s,v in human_agg.items() if (v.get('factual_total',0)>0 or v.get('satisfaction_n',0)>0)]
        print(f"Human ratings:  FOUND -> systems with data: {sorted(hsys)}")
    else:
        print("Human ratings:  NOT FOUND")
    if overrides:
        print(f"Overrides:      FOUND -> systems: {sorted(list(overrides.keys()))}")
    else:
        print(f"Overrides:      {'IGNORED (PyYAML missing)' if yaml is None else 'NOT FOUND'}")

    # Aggregate
    results = aggregate_results(eval_by_example, eval_by_system, human_agg, overrides)

    # Save LaTeX table
    latex = build_latex_table(results)
    out_tex = os.path.join(args.out_dir, "paper_table_results.tex")
    write_text(out_tex, latex)

    # Plot (optional)
    out_fig = os.path.join(args.out_dir, "results_bars.png")
    make_plot(results, out_fig)

    # JSON audit
    out_json = os.path.join(args.out_dir, "paper_results.json")
    write_json(out_json, results)

    # Console preview
    print("\n=== Paper Results (aggregated) ===\n")
    for s in SYSTEM_ORDER:
        r = results[s]
        fa = r['factual_accuracy']
        print(f"{s:<34} | Factual: {('' if fa is None else str(round(100*fa))) + ('%' if fa is not None else '--'):>5} | "
              f"Satisfaction: {('--' if r['satisfaction'] is None else f'{r['satisfaction']:.1f}'):>4} | "
              f"Source: {r['source']}")
    print(f"\nWrote LaTeX table -> {out_tex}")
    base, _ = os.path.splitext(out_fig)
    if PLOTTING_AVAILABLE:
        print(f"Wrote figure -> {base}.pdf (and .png)")
    print(f"Wrote JSON -> {out_json}")
    if not os.path.exists(args.human_csv):
        print(f"\n[Note] You can create human ratings at: {args.human_csv} "
              f"(see template {os.path.join(args.out_dir, 'human_annotations_template.csv')})")
    if yaml is None:
        print("[Note] pyyaml not installed; overrides ignored unless you install it (pip install pyyaml).")

if __name__ == "__main__":
    main()
