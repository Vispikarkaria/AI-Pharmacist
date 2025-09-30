# Evaluation Workflow

This guide documents the end-to-end workflow that produced the tuned metrics in `results_tuned/`.

## 1. Prepare the Dataset

1. Ensure `gold_corpus/` contains the curated guideline summaries (each with a `Title:` header).
2. Run `make_paper_testset.py` if you need to regenerate `dataset.jsonl` from updated annotations.

```bash
python make_paper_testset.py \
  --annotations human_annotations_template.csv \
  --gold-dir gold_corpus \
  --out dataset.jsonl
```

The resulting JSONL contains fields such as `id`, `user_query`, and `gold` metadata (`claims`, `doses`, `evidence_snippets`, `target_sources`).

## 2. Generate Predictions

Use the unified predictor to emit all four system variants:

```bash
python paper_template/predictors/predict_template.py \
  --dataset dataset.jsonl \
  --gold_dir gold_corpus \
  --out_dir preds_tuned
```

Outputs:
- `preds_tuned/no_rag.jsonl`
- `preds_tuned/rag_single.jsonl`
- `preds_tuned/rag_expert_merge.jsonl`
- `preds_tuned/ours.jsonl`

Each line includes `id`, `system`, `answer`, `retrieved_titles`, and a trace payload.

## 3. Run the Evaluator

```bash
python mini_evaluator.py \
  --dataset dataset.jsonl \
  --gold_dir gold_corpus \
  --preds preds_tuned \
  --out_dir results_tuned
```

Key outputs:
- `metrics_by_example.csv`: Per-example support, dose accuracy, citation metrics, hallucination rate.
- `metrics_by_system.csv`: Aggregated metrics per system.
- `summary_table.tex`: LaTeX table for papers or slide decks.
- `summary.json`: Machine-readable summary.

## 4. Inspect Diagnostics

### Quick Roll-Up

```bash
python paper_template/debug/eval_wrapper.py \
  --eval_csv results_tuned/metrics_by_example.csv \
  --runlog results_tuned/summary.json \
  --out_dir results_tuned
```

### Per-Example Debugging

```bash
python paper_template/debug/inspect_example.py \
  --dataset dataset.jsonl \
  --preds_dir preds_tuned \
  --gold_dir gold_corpus \
  --id ex001
```

This prints the system answers, an overlap-based support check, and the dose matching diagnostics for each gold dose annotation.

## 5. Update the Streamlit Demo (Optional)

If you want the Streamlit apps to surface the latest tuned logic, ensure the vector store is up to date:

```bash
python build_index.py --gold_dir gold_corpus --out vector_store
```

Then run the desired app:

```bash
streamlit run app_ai_pharmacist_v2.py
```

## 6. Regression Testing

```bash
python -m pytest -q paper_template/tests/test_metrics.py
```

Add additional tests as you expand functionality (e.g., verifying support overlap for new claim templates).

---

## Troubleshooting

| Issue | Likely Cause | Fix |
| ----- | ------------ | --- |
| `ModuleNotFoundError: No module named 'yaml'` | `pyyaml` not installed | `pip install pyyaml` or rely on predictor’s built-in defaults |
| Dose accuracy stuck at 0% | Answers missing canonical `bid`/`tid` tokens | Ensure `emit_canonical_dose_lines` is used and frequency aliases include the relevant strings |
| Support ratio low | Answers paraphrase rather than quote evidence | Rerun predictor after curating `gold.evidence_snippets` or tweak `paper_template/utils/support.py` heuristics |

---

Following these steps should reproduce the metrics published in `results_tuned/metrics_by_system.csv`.

