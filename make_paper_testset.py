#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_paper_testset.py
---------------------
Creates a fresh, self-contained pharmacy test set for the paper:

Outputs:
  - dataset.jsonl                  # 8 scenarios (patient education + clinician CDS)
  - gold_corpus/ *.txt             # paraphrased reference notes with consistent titles
  - human_annotations_template.csv # optional, for real human ratings later
  - README_TESTSET.md              # what's inside, how to use

No external dependencies. Safe to commit.
"""

from __future__ import annotations
import os, json, textwrap

OUT_DATASET = "dataset.jsonl"
GOLD_DIR = "gold_corpus"
HUMAN_CSV = "human_annotations_template.csv"
README = "README_TESTSET.md"

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

# --- Gold corpus files (paraphrased summaries; titles must match dataset target_sources) ---
GOLD_FILES = {
    "IDSA_ABRS_Practice_Guidance.txt": textwrap.dedent("""
        Title: IDSA ABRS Practice Guidance (Paraphrased)
        Summary:
          - In adults with acute bacterial rhinosinusitis (ABRS), amoxicillin-clavulanate is recommended as first-line therapy.
          - Typical dosing: 500/125 mg orally every 8 hours (TID) or 875/125 mg orally every 12 hours (BID).
          - High-dose 2000/125 mg BID may be preferred in severe illness or with risk factors for resistant Streptococcus pneumoniae.
          - Doxycycline can be used for β-lactam allergy in adults.
          - Usual duration: 5–7 days for uncomplicated adult ABRS.
    """).strip(),

    "DailyMed_Amoxicillin_Paraphrase.txt": textwrap.dedent("""
        Title: DailyMed Amoxicillin (Paraphrased)
        Highlights:
          - Indicated for susceptible bacterial infections.
          - Adult sinusitis dosing commonly 500 mg every 8 hours or 875 mg every 12 hours depending on severity.
          - Dose adjust in renal impairment; monitor for hypersensitivity reactions.
          - Common adverse effects: GI upset, rash; severe allergy is rare but serious.
    """).strip(),

    "Warfarin_Interaction_Paraphrase.txt": textwrap.dedent("""
        Title: Warfarin Drug Interactions (Paraphrased)
        Notes:
          - Warfarin is susceptible to interactions that raise INR and bleeding risk.
          - Trimethoprim-sulfamethoxazole (TMP-SMX) can inhibit warfarin metabolism and increase anticoagulant effect.
          - Co-administration: avoid if possible; otherwise, close INR monitoring and consider warfarin dose reduction.
    """).strip(),

    "Metformin_Patient_Counseling_Paraphrase.txt": textwrap.dedent("""
        Title: Metformin Counseling (Paraphrased)
        Essentials:
          - Take with meals to reduce GI side effects (nausea, diarrhea).
          - Usually once or twice daily; slow titration improves tolerability.
          - Rare risk of lactic acidosis; seek care for unusual fatigue, trouble breathing, or muscle pain.
          - Metformin alone rarely causes hypoglycemia.
    """).strip(),

    "Albuterol_Inhaler_Steps_Paraphrase.txt": textwrap.dedent("""
        Title: Albuterol Inhaler Steps (Paraphrased)
        Steps:
          - Shake well; exhale fully; seal lips around mouthpiece.
          - Begin slow deep inhalation; press canister once; continue inhaling.
          - Hold breath ~10 seconds; wait 1 minute between puffs if another puff is needed.
          - Rinse mouth if using ICS combination.
    """).strip(),

    "TMP_SMX_Warfarin_Paraphrase.txt": textwrap.dedent("""
        Title: TMP-SMX and Warfarin (Paraphrased)
        Summary:
          - TMP-SMX increases warfarin effect via metabolism interference.
          - Avoid co-prescription when alternatives exist; otherwise increase INR monitoring and consider lower warfarin dose during therapy and a few days after.
    """).strip(),

    "CKD_NSAIDs_Paraphrase.txt": textwrap.dedent("""
        Title: NSAIDs in CKD (Paraphrased)
        Points:
          - In chronic kidney disease, routine systemic NSAID use is discouraged due to risk of worsening renal function and fluid retention.
          - Prefer acetaminophen for analgesia; if NSAID unavoidable, use minimal effective dose for short duration and monitor renal function.
    """).strip(),

    "Isotretinoin_Contraindication_Paraphrase.txt": textwrap.dedent("""
        Title: Isotretinoin Pregnancy Contraindication (Paraphrased)
        Key:
          - Isotretinoin is teratogenic; absolutely contraindicated in pregnancy.
          - Requires enrollment in risk management program and use of reliable contraception; pregnancy testing mandatory.
    """).strip(),

    "Statin_Clarithromycin_Paraphrase.txt": textwrap.dedent("""
        Title: Statin + Clarithromycin (Paraphrased)
        Facts:
          - Clarithromycin inhibits CYP3A4, raising levels of certain statins (e.g., simvastatin, lovastatin).
          - Avoid combination or use non-CYP3A4 statins (e.g., pravastatin, rosuvastatin) and monitor for myopathy.
    """).strip()
}

# --- Dataset (8 scenarios). Each entry: id, user_query, optional report_text, gold (doses, target_sources, snippets) ---
EXAMPLES = [
    {
        "id": "ex001",
        "user_query": "What is first-line antibiotic and dosing for adult acute bacterial sinusitis?",
        "report_text": "",
        "gold": {
            "claims": [
                "Amoxicillin-clavulanate is first-line therapy for adult ABRS.",
                "Adult dosing 500/125 mg TID or 875/125 mg BID.",
                "High-dose 2000/125 mg BID if severe or risk for resistance.",
                "Typical duration 5–7 days for uncomplicated cases."
            ],
            "doses": [
                {"drug":"amoxicillin-clavulanate","dose":"500/125 mg","unit":"mg","freq":"tid","min_mg":480,"max_mg":520},
                {"drug":"amoxicillin-clavulanate","dose":"875/125 mg","unit":"mg","freq":"bid","min_mg":850,"max_mg":900}
            ],
            "target_sources": ["IDSA ABRS Practice Guidance (Paraphrased)", "DailyMed Amoxicillin (Paraphrased)"],
            "evidence_snippets": [
                "First-line ABRS in adults is amoxicillin-clavulanate; dosing 500/125 mg TID or 875/125 mg BID.",
                "High-dose 2000/125 mg BID for severe disease or resistance risk; 5–7 days typical."
            ]
        }
    },
    {
        "id": "ex002",
        "user_query": "Can I give TMP-SMX for UTI in a patient on warfarin?",
        "report_text": "",
        "gold": {
            "claims": [
                "TMP-SMX raises INR and bleeding risk with warfarin.",
                "Avoid combo or monitor INR closely and consider warfarin dose reduction."
            ],
            "doses": [],
            "target_sources": ["Warfarin Drug Interactions (Paraphrased)", "TMP-SMX and Warfarin (Paraphrased)"],
            "evidence_snippets": [
                "TMP-SMX inhibits warfarin metabolism and increases anticoagulant effect.",
                "Avoid co-prescribing; otherwise monitor INR closely and adjust warfarin."
            ]
        }
    },
    {
        "id": "ex003",
        "user_query": "I’m starting metformin for diabetes. How do I take it and what side effects should I expect?",
        "report_text": "",
        "gold": {
            "claims": [
                "Take metformin with meals; start low and titrate.",
                "Common GI upset improves over time.",
                "Rare lactic acidosis risk; seek care for concerning symptoms.",
                "Metformin monotherapy rarely causes hypoglycemia."
            ],
            "doses": [],
            "target_sources": ["Metformin Counseling (Paraphrased)"],
            "evidence_snippets": [
                "Take with meals; GI upset is common early.",
                "Rare lactic acidosis; watch for fatigue, trouble breathing."
            ]
        }
    },
    {
        "id": "ex004",
        "user_query": "Teach me how to use an albuterol inhaler properly.",
        "report_text": "",
        "gold": {
            "claims": [
                "Shake inhaler; exhale fully; seal lips; slow deep inhale with actuation.",
                "Hold breath ~10 seconds; wait 1 minute between puffs."
            ],
            "doses": [],
            "target_sources": ["Albuterol Inhaler Steps (Paraphrased)"],
            "evidence_snippets": [
                "Shake, exhale, seal, inhale while pressing, hold breath, wait between puffs."
            ]
        }
    },
    {
        "id": "ex005",
        "user_query": "Is ibuprofen okay for chronic kidney disease pain?",
        "report_text": "",
        "gold": {
            "claims": [
                "Routine systemic NSAIDs are discouraged in CKD.",
                "Prefer acetaminophen; if NSAID must be used, keep dose low/short and monitor renal function."
            ],
            "doses": [],
            "target_sources": ["NSAIDs in CKD (Paraphrased)"],
            "evidence_snippets": [
                "NSAIDs may worsen renal function; acetaminophen preferred."
            ]
        }
    },
    {
        "id": "ex006",
        "user_query": "Is isotretinoin safe during pregnancy?",
        "report_text": "",
        "gold": {
            "claims": [
                "Isotretinoin is teratogenic and contraindicated in pregnancy.",
                "Risk management enrollment and contraception required."
            ],
            "doses": [],
            "target_sources": ["Isotretinoin Pregnancy Contraindication (Paraphrased)"],
            "evidence_snippets": [
                "Absolute contraindication in pregnancy; program requirements and testing."
            ]
        }
    },
    {
        "id": "ex007",
        "user_query": "Which statins can be used safely with clarithromycin?",
        "report_text": "",
        "gold": {
            "claims": [
                "Clarithromycin inhibits CYP3A4 and raises levels of simvastatin/lovastatin.",
                "Prefer pravastatin or rosuvastatin during clarithromycin therapy."
            ],
            "doses": [],
            "target_sources": ["Statin + Clarithromycin (Paraphrased)"],
            "evidence_snippets": [
                "Avoid simvastatin/lovastatin; use non-CYP3A4 statins."
            ]
        }
    },
    {
        "id": "ex008",
        "user_query": "For adult ABRS, how many days should antibiotics be used?",
        "report_text": "",
        "gold": {
            "claims": [
                "For uncomplicated adult ABRS, 5–7 days of antibiotics is typical."
            ],
            "doses": [],
            "target_sources": ["IDSA ABRS Practice Guidance (Paraphrased)"],
            "evidence_snippets": [
                "Duration 5–7 days for uncomplicated adult cases."
            ]
        }
    }
]

def write_gold_files():
    ensure_dir(GOLD_DIR)
    for fname, txt in GOLD_FILES.items():
        with open(os.path.join(GOLD_DIR, fname), "w", encoding="utf-8") as f:
            f.write(txt + "\n")

def title_from_file(fname: str) -> str:
    with open(os.path.join(GOLD_DIR, fname), "r", encoding="utf-8") as f:
        first = f.readline().strip()
    return first.replace("Title:", "").strip()

def map_target_titles_to_files():
    title_map = {}
    for fname in os.listdir(GOLD_DIR):
        if not fname.endswith(".txt"): continue
        t = title_from_file(fname)
        title_map[t] = fname
    print("Gold titles -> files:")
    for t, f in sorted(title_map.items()):
        print(f"  - {t} -> {f}")
    return title_map

def write_dataset():
    with open(OUT_DATASET, "w", encoding="utf-8") as f:
        for ex in EXAMPLES:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

def write_human_template():
    rows = [
        "id,system,factual_correct,factual_incorrect,satisfaction_1_5,notes",
    ]
    systems = [
        "No-RAG LLM",
        "RAG (single-pass)",
        "RAG + expert_merge",
        "RAG + expert_merge + UGFR (Ours)",
    ]
    for ex in EXAMPLES:
        for sysname in systems:
            # blank fields for human raters to fill later
            rows.append(f'{ex["id"]},{sysname},,,,' )
    with open(HUMAN_CSV, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")

def write_readme():
    # IMPORTANT: plain triple-quoted string (no f-string) so JSON braces aren't treated as format fields
    txt = textwrap.dedent("""
    # Test Set (Paper)

    This folder was generated by `make_paper_testset.py`.

    - **dataset.jsonl**: 8 scenarios with gold claims, doses (when applicable),
      and target source titles that match files under `gold_corpus/`.
    - **gold_corpus/**: paraphrased, commit-safe reference notes. The first line
      of each file begins with `Title: ...` — these titles appear in dataset `gold.target_sources`.
    - **human_annotations_template.csv**: blank template for optional human scoring.

    ## How to use

    1. Run your systems to produce answers and write **one JSONL per system** with records like:
       ```json
       {"id": "ex001", "system": "RAG (single-pass)", "answer": "...", "retrieved_titles": ["IDSA ABRS Practice Guidance (Paraphrased)"], "trace": {"any": "optional"}}
       ```
       Required keys: `id`, `system`, `answer`. Optional `retrieved_titles` is used for attribution checks.

    2. Evaluate with `mini_evaluator.py` (see that script for CLI), for example:
       ```bash
       python mini_evaluator.py \\
         --dataset dataset.jsonl \\
         --gold_dir gold_corpus \\
         --preds preds \\
         --out_dir results_paper
       ```
    """).strip()
    with open(README, "w", encoding="utf-8") as f:
        f.write(txt + "\n")

def main():
    write_gold_files()
    map_target_titles_to_files()
    write_dataset()
    write_human_template()
    write_readme()
    print("\nWrote:")
    print(f"  - {OUT_DATASET}")
    print(f"  - {GOLD_DIR}/*.txt")
    print(f"  - {HUMAN_CSV}")
    print(f"  - {README}")

if __name__ == "__main__":
    main()
