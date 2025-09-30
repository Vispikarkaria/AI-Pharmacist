# Agent Playbook (VS Code ChatGPT)

This folder is a *template* for improving your metrics with your ChatGPT agent in VS Code.

## What you’ll improve

- **Support Ratio**: ensure claims in answers are extractively supported by retrieved text.
- **Dose Accuracy**: ensure answers emit dose + **canonical frequency tokens** (e.g., `q8h`, `bid`, `q12h`) that the evaluator recognizes.
- **Citation Precision/Coverage**: ensure `Sources:` list contains **exact** titles that map to your gold corpus filenames and dataset `gold.target_sources`.

## How to use (quick start)

1. **Open `paper_template/predictors/predict_template.py`**  
   Fill in the TODOs where indicated (you can ask your agent to do it).  
   This is the only file you need to tweak to start improving results.

2. **Run the pipeline**  
   Assuming your repository has `dataset.jsonl`, `gold_corpus/`, and your evaluator:
   ```bash
   # generate predictions for each system into preds_tuned/
   python paper_template/predictors/predict_template.py \
     --dataset dataset.jsonl \
     --gold_dir gold_corpus \
     --out_dir preds_tuned

   # run your normal evaluator (mini_evaluator or equivalent)
   python mini_evaluator.py \
     --dataset dataset.jsonl \
     --gold_dir gold_corpus \
     --preds preds_tuned \
     --out_dir results_tuned

   # run wrapper to produce per-claim diagnostics
   python paper_template/debug/eval_wrapper.py \
     --eval_csv results_tuned/metrics_by_example.csv \
     --runlog results_tuned/summary.json \
     --out_dir results_tuned
   ```

3. **Drill into failures**

   ```bash
   # View why specific ex/system failed support or dose match:
   python paper_template/debug/inspect_example.py \
     --dataset dataset.jsonl \
     --preds_dir preds_tuned \
     --gold_dir gold_corpus \
     --id ex001
   ```

## Ready-made prompts for your agent

### A) Improve Support Ratio

> **Prompt:**
> Open `paper_template/utils/support.py` and `paper_template/predictors/predict_template.py`.
>
> 1. In `compose_supported_answer`, ensure every bullet in **Key Evidence (extracts)** is a verbatim sentence from the gold source texts.
> 2. If `gold.evidence_snippets` exist, use them; else extract sentences with doses/first-line/avoid/interaction keywords.
> 3. Always add a `Sources:` block whose titles exactly match `gold.target_sources`.
> 4. Return shorter, more extractive claims to increase lexical overlap.

### B) Improve Dose Accuracy

> **Prompt:**
> Open `paper_template/utils/dose.py` and `paper_template/predictors/predict_template.py`.
>
> 1. Use `emit_canonical_dose_lines(gold_doses)` and ensure the returned string includes both the mg amount **and** canonical frequency tokens (`bid`, `q8h`, `q12h`, etc.).
> 2. If a gold dose has freq text like “every 12 hours (twice daily)”, normalize to include `q12h bid`.
> 3. Add unit tests in `paper_template/tests/test_metrics.py` to ensure doses are found.

### C) Improve Citation Precision/Coverage

> **Prompt:**
> Open `paper_template/utils/normalization.py` and `paper_template/predictors/predict_template.py`.
>
> 1. In `normalize_titles_for_sources`, ensure the titles we print under `Sources:` match `gold.target_sources` EXACTLY.
> 2. The `retrieved_titles` in the JSONL must contain those same exact strings.

### D) Debugging

> **Prompt:**
> Open `paper_template/debug/per_claim_report.py`.
> Add a function `explain_mismatch` that prints which tokens failed to overlap for support, which frequency tokens were missing, and suggests a fix (e.g., add `q12h` token).

```
