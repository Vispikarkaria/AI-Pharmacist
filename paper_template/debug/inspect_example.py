#!/usr/bin/env python3
# paper_template/debug/inspect_example.py
from __future__ import annotations
import os, json, argparse, glob, re
from typing import Dict, Any, List
from ..utils.dose import dose_accuracy_debug
from ..utils.support import is_supported

def read_jsonl(p): return [json.loads(l) for l in open(p,"r",encoding="utf-8") if l.strip()]

def load_preds(preds_dir: str, ex_id: str) -> List[Dict[str,Any]]:
    out = []
    for p in glob.glob(os.path.join(preds_dir, "*.jsonl")):
        for r in read_jsonl(p):
            if r["id"] == ex_id:
                out.append(r)
    return out

def load_gold(gold_dir: str) -> Dict[str,str]:
    idx = {}
    for p in glob.glob(os.path.join(gold_dir, "*.txt")):
        with open(p,"r",encoding="utf-8") as f:
            idx[os.path.splitext(os.path.basename(p))[0]] = f.read()
    return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--preds_dir", required=True)
    ap.add_argument("--gold_dir", required=True)
    ap.add_argument("--id", required=True)
    args = ap.parse_args()

    dataset = [json.loads(x) for x in open(args.dataset,"r",encoding="utf-8") if x.strip()]
    gold_map = {}
    for p in glob.glob(os.path.join(args.gold_dir, "*.txt")):
        body = open(p,"r",encoding="utf-8").read()
        gold_map[os.path.splitext(os.path.basename(p))[0]] = body

    ex = next(r for r in dataset if r["id"] == args.id)
    gold = ex.get("gold", {})
    preds = load_preds(args.preds_dir, args.id)
    print(f"Example: {ex['id']} — {ex['user_query']}\n")
    for pr in preds:
        print("="*80)
        print(pr["system"])
        print("-"*80)
        print(pr["answer"])
        print("-"*80)
        # support check (rough): join all retrieved texts
        hits_text = ""
        for t in (pr.get("retrieved_titles") or []):
            # try title stem as key
            stem = t
            if stem in gold_map:
                hits_text += gold_map[stem] + "\n"
        # naive claim split: bullet lines
        claims = [ln.strip("- ").strip() for ln in pr["answer"].splitlines() if ln.strip().startswith("- ")]
        supported = sum(is_supported(c, hits_text) for c in claims)
        print(f"Support debug: {supported}/{len(claims)} supported\n")
        # dose debug
        dbg = dose_accuracy_debug(pr["answer"], gold.get("doses") or [], {"every 12 hours":"q12h","twice daily":"bid","q12h":"q12h","bid":"bid","q8h":"q8h"})
        for row in dbg:
            print("Dose check:", row)
        print()

if __name__ == "__main__":
    main()
