#!/usr/bin/env python3
# paper_template/debug/eval_wrapper.py
from __future__ import annotations
import os, json, csv, argparse

def read_csv(p):
    rows = []
    with open(p,"r",encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_csv", required=True, help="results_tuned/metrics_by_example.csv")
    ap.add_argument("--runlog", required=False, help="optional run log (summary.json)")
    ap.add_argument("--out_dir", default="results_tuned")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_csv(args.eval_csv)
    # Simple rollup per system with counts
    sys_map = {}
    for r in rows:
        sys_map.setdefault(r["system"], {"n":0, "support_sum":0.0, "dose_sum":0.0, "cit_sum":0.0})
        sys_map[r["system"]]["n"] += 1
        sys_map[r["system"]]["support_sum"] += float(r.get("support_ratio", 0.0) or 0.0)
        sys_map[r["system"]]["dose_sum"] += float(r.get("dose_accuracy", 0.0) or 0.0)
        sys_map[r["system"]]["cit_sum"] += float(r.get("citation_precision", 0.0) or 0.0)

    print("\n=== Post-Eval Diagnostics ===\n")
    for s, v in sys_map.items():
        n = max(1, v["n"])
        print(f"{s:35} support={v['support_sum']/n:.2f} dose={v['dose_sum']/n:.2f} cit={v['cit_sum']/n:.2f}")

    # Optionally copy runlog
    if args.runlog and os.path.exists(args.runlog):
        with open(args.runlog, "r", encoding="utf-8") as f:
            _ = json.load(f)
        print("\nRunlog loaded.")

if __name__ == "__main__":
    main()
