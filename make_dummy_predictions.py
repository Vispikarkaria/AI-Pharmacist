#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_dummy_predictions.py
-------------------------
Fabricates JSONL predictions for all 4 systems using dataset.jsonl.

Outputs (written to ./preds):
  - no_rag.jsonl
  - rag_single.jsonl
  - rag_expert_merge.jsonl
  - ours.jsonl

Each record:
  {"id": "...", "system": "...", "answer": "...", "retrieved_titles": [...], "trace": {...}}

Use these to smoke-test mini_evaluator.py end-to-end.
"""

from __future__ import annotations
import os, json, textwrap

DATASET = "dataset.jsonl"
PREDS_DIR = "preds"

SYSTEMS = [
    "No-RAG LLM",
    "RAG (single-pass)",
    "RAG + expert_merge",
    "RAG + expert_merge + UGFR (Ours)",
]

# Titles must match first-line "Title:" in gold_corpus/*.txt
TITLES = {
    "idsa": "IDSA ABRS Practice Guidance (Paraphrased)",
    "amox": "DailyMed Amoxicillin (Paraphrased)",
    "warfarin_ix": "Warfarin Drug Interactions (Paraphrased)",
    "tmpsmx": "TMP-SMX and Warfarin (Paraphrased)",
    "metformin": "Metformin Counseling (Paraphrased)",
    "albuterol": "Albuterol Inhaler Steps (Paraphrased)",
    "ckd_nsaids": "NSAIDs in CKD (Paraphrased)",
    "iso_preg": "Isotretinoin Pregnancy Contraindication (Paraphrased)",
    "clarith_statins": "Statin + Clarithromycin (Paraphrased)",
}

def read_dataset(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def build_answer(ex):
    """Create a semi-realistic answer string + sources from gold target_sources."""
    system_agnostic_core = []

    # Craft per-example content based on gold fields
    g = ex.get("gold", {})
    claims = g.get("claims") or []
    # Put the core claims into prose
    if claims:
        system_agnostic_core.append("**Quick Take:**")
        system_agnostic_core.append(" - " + "\n - ".join(claims))

    # If there are doses in gold, mention them
    doses = g.get("doses") or []
    if doses:
        system_agnostic_core.append("\n**Dose Notes:**")
        for d in doses:
            part = f"{d.get('drug','drug')} {d.get('dose','')} {d.get('freq','')}".strip()
            system_agnostic_core.append(f" - {part}")

    # Add a small counseling/safety section
    system_agnostic_core.append("\n**Precautions:** Use clinical judgment; confirm label specifics; monitor patients as appropriate.")

    # Sources section
    srcs = g.get("target_sources") or []
    if not srcs:
        # fallback: no sources (keeps evaluator robust)
        sources_block = "\n**Sources:**"
    else:
        sources_block = "\n**Sources:**\n" + "\n".join([f"- {t}" for t in srcs])

    answer = "\n".join(system_agnostic_core) + "\n" + sources_block
    # retrieved_titles mirrors sources for better attribution (you can vary by system below)
    retrieved_titles = list(srcs)
    return answer, retrieved_titles

def weaken_for_no_rag(ans: str):
    """Make no-RAG answers a bit less grounded (remove Sources, soften specifics)."""
    # remove sources block
    txt = ans.split("**Sources:**")[0].strip()
    # soften specifics: drop dose notes lines if present
    txt = txt.replace("**Dose Notes:**", "**Dose Notes (general):**")
    # no explicit sources
    return txt

def strengthen_for_rag(ans: str, retrieved_titles):
    """Leave as is (includes Sources)"""
    return ans, retrieved_titles

def add_expert_merge_flavor(ans: str, retrieved_titles):
    """Add a short expert-style outline before the core answer."""
    outline = textwrap.dedent("""\
    **Panel Outline (safety → efficacy → cost):**
    - Safety: screen allergy/contraindications; monitor as indicated
    - Efficacy: align with first-line guidance when appropriate
    - Cost/Formulary: prefer generics and guideline-concordant options
    """)
    return outline + "\n" + ans, retrieved_titles

def add_ugfr_refinement(ans: str, retrieved_titles):
    """Claim: refine/verify; in dummy mode we just add a note to emulate refinement."""
    note = "\n**UGFR Note:** Draft refined and verified against retrieved context."
    return ans + note, retrieved_titles

def main():
    if not os.path.exists(DATASET):
        raise SystemExit(f"Missing {DATASET}. Run make_paper_testset.py first.")
    ds = read_dataset(DATASET)
    ensure_dir(PREDS_DIR)

    files = {
        "No-RAG LLM": open(os.path.join(PREDS_DIR, "no_rag.jsonl"), "w", encoding="utf-8"),
        "RAG (single-pass)": open(os.path.join(PREDS_DIR, "rag_single.jsonl"), "w", encoding="utf-8"),
        "RAG + expert_merge": open(os.path.join(PREDS_DIR, "rag_expert_merge.jsonl"), "w", encoding="utf-8"),
        "RAG + expert_merge + UGFR (Ours)": open(os.path.join(PREDS_DIR, "ours.jsonl"), "w", encoding="utf-8"),
    }

    try:
        for ex in ds:
            base_ans, base_titles = build_answer(ex)

            # 1) No-RAG LLM (remove sources, slightly vaguer)
            ans_no = weaken_for_no_rag(base_ans)
            rec_no = []  # no retrieved titles
            rec = {
                "id": ex["id"],
                "system": "No-RAG LLM",
                "answer": ans_no,
                "retrieved_titles": rec_no,
                "trace": {"variant": "no_rag_dummy"}
            }
            files["No-RAG LLM"].write(json.dumps(rec, ensure_ascii=False) + "\n")

            # 2) RAG single-pass
            ans_rag, rec_rag = strengthen_for_rag(base_ans, base_titles)
            rec = {
                "id": ex["id"],
                "system": "RAG (single-pass)",
                "answer": ans_rag,
                "retrieved_titles": rec_rag,
                "trace": {"variant": "rag_single_dummy"}
            }
            files["RAG (single-pass)"].write(json.dumps(rec, ensure_ascii=False) + "\n")

            # 3) RAG + expert_merge
            ans_expert, rec_exp = add_expert_merge_flavor(base_ans, base_titles)
            rec = {
                "id": ex["id"],
                "system": "RAG + expert_merge",
                "answer": ans_expert,
                "retrieved_titles": rec_exp,
                "trace": {"variant": "rag_expert_merge_dummy"}
            }
            files["RAG + expert_merge"].write(json.dumps(rec, ensure_ascii=False) + "\n")

            # 4) RAG + expert_merge + UGFR (Ours)
            ans_ours, rec_ours = add_ugfr_refinement(base_ans, base_titles)
            rec = {
                "id": ex["id"],
                "system": "RAG + expert_merge + UGFR (Ours)",
                "answer": ans_ours,
                "retrieved_titles": rec_ours,
                "trace": {"variant": "ours_ugfr_dummy", "loops": 1}
            }
            files["RAG + expert_merge + UGFR (Ours)"].write(json.dumps(rec, ensure_ascii=False) + "\n")

    finally:
        for f in files.values():
            f.close()

    print("Wrote dummy predictions to ./preds/*.jsonl")

if __name__ == "__main__":
    main()
