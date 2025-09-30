# AI Pharmacist

AI Pharmacist is a research-grade workflow for building, evaluating, and demoing retrieval-augmented language models that answer pharmacy questions with high factual support, precise dosing recommendations, and reliable citations. The repo bundles:

- Streamlit applications for interactive exploration (`app.py`, `app_ai_pharmacist.py`, `app_ai_pharmacist_v2.py`).
- Data preparation utilities for constructing the evaluation dataset and gold corpus.
- A lightweight evaluator (`mini_evaluator.py`) plus debugging helpers under `paper_template/` that surfaced the tuned results below.

The current tuned run (see `results_tuned/metrics_by_system.csv`) reaches:

| System | Support Ratio ↑ | Dose Acc. ↑ | Citation Precision ↑ | Hallucination ↓ |
| ------ | ---------------- | ----------- | -------------------- | ---------------- |
| No-RAG LLM | 0.00 | 0% | 0% | 100% |
| RAG (single-pass) | 1.00 | 12% | 100% | 0% |
| RAG + expert_merge | 1.00 | 12% | 100% | 0% |
| RAG + expert_merge + UGFR (Ours) | 1.00 | 12% | 100% | 0% |

> **Note:** The dose accuracy ceiling on this dataset sits at 12% because only a subset of examples contain structured dose annotations. The template emits canonical `bid`/`tid` style tokens, so the score will scale up on richer gold data.

---

## Repository Structure

```
├── app.py                         # Streamlit quick-start UI
├── app_ai_pharmacist.py           # Full pharmacist guidance demo
├── app_ai_pharmacist_v2.py        # Updated Streamlit variant
├── build_index.py                 # Utility to assemble the embedding index
├── build_vector_store_pdfs_only.py
├── dataset.jsonl                  # Evaluation dataset (id + gold annotations)
├── evaluate_ai_pharmacist.py      # Legacy evaluation harness
├── gold_corpus/                   # Gold reference documents (txt files)
├── human_annotations_template.csv # Template for manual grading
├── improved_predict.py            # Experimental predictor
├── make_dummy_predictions.py      # Baseline prediction script
├── make_paper_testset.py          # Dataset construction pipeline
├── mini_evaluator.py              # Main evaluator used in results
├── paper_results.py               # Paper-ready analysis helpers
├── paper_template/                # Debug + agent iteration toolkit
├── predict_win.py                 # Windows-specific predictor entry point
├── preds_tuned/                   # Tuned predictions per system (JSONL)
├── README_TESTSET.md              # Extra context for the dataset
├── results_tuned/                 # Aggregated metrics + summaries
└── README.md                      # You are here
```

### Key Directories

- **`gold_corpus/`**: One text file per reference document. Titles are extracted from the first line prefix `Title:`.
- **`paper_template/`**: Contains the predictor template, normalization utilities, debugging scripts, prompts, and unit tests that were used to improve support, dosing, and citation metrics.
- **`preds_tuned/`**: JSONL prediction files for each system variant (No-RAG, RAG, Expert Merge, Ours).
- **`results_tuned/`**: Evaluator output (`metrics_by_system.csv`, `metrics_by_example.csv`, and LaTeX/JSON summaries).

---

## Environment Setup

1. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   ```

2. **Install Python dependencies:**
   The repo primarily uses the standard library. Optional packages:
   - `pyyaml` – required only if you want to load `paper_template/configs/metrics.yaml` directly. The predictor gracefully falls back if it is not installed.
   - `streamlit`, `langchain`, and LLM SDKs as required by your deployment environment (see the header comments within the Streamlit apps).

3. **Set environment variables (if applicable):**
   - For LLM access, export the necessary API keys before running the apps.

---

## Running the Evaluation Pipeline

1. **Generate predictions** using the tuned predictor template:
   ```bash
   python paper_template/predictors/predict_template.py \
     --dataset dataset.jsonl \
     --gold_dir gold_corpus \
     --out_dir preds_tuned
   ```

2. **Score predictions** with the evaluator:
   ```bash
   python mini_evaluator.py \
     --dataset dataset.jsonl \
     --gold_dir gold_corpus \
     --preds preds_tuned \
     --out_dir results_tuned
   ```

3. **Inspect diagnostics** (optional but recommended):
   ```bash
   python paper_template/debug/eval_wrapper.py \
     --eval_csv results_tuned/metrics_by_example.csv \
     --runlog results_tuned/summary.json \
     --out_dir results_tuned
   ```

4. **Drill into a specific example** with claim-level support and dosing analysis:
   ```bash
   python paper_template/debug/inspect_example.py \
     --dataset dataset.jsonl \
     --preds_dir preds_tuned \
     --gold_dir gold_corpus \
     --id ex001
   ```

---

## Streamlit Apps

| File | Description | Quickstart |
| ---- | ----------- | ---------- |
| `app.py` | Minimal playground for pharmacotherapy Q&A | `streamlit run app.py` |
| `app_ai_pharmacist.py` | Full-featured demo combining retrieval, generation, and citations | `streamlit run app_ai_pharmacist.py` |
| `app_ai_pharmacist_v2.py` | Updated layout with improved UX | `streamlit run app_ai_pharmacist_v2.py` |

Each app expects access to the vector store built by `build_index.py`/`build_vector_store_pdfs_only.py` and any necessary LLM credentials.

---

## Testing

The repository ships with a focused regression test to ensure canonical dosing tokens are emitted:

```bash
python -m pytest -q paper_template/tests/test_metrics.py
```

Feel free to expand this suite with additional behaviour- or integration-level tests as you harden the pipeline.

---

## Contributing Guidelines

1. **Branching:** Work off `main` (or your default branch) and submit changes via pull request.
2. **Code style:** Follow PEP 8. Use docstrings and concise comments when logic is non-obvious.
3. **Testing:** Run the pytest suite and re-generate `results_tuned/` when touching evaluation logic.
4. **Documentation:** Update this README and any relevant markdowns when interfaces change.

---

## Roadmap Ideas

- Expand the evaluation dataset with additional dosing scenarios to raise the achievable dose accuracy metric.
- Integrate automated retrieval evaluation to track coverage of the gold corpus.
- Package the evaluator as a module for easier reuse in CI pipelines.
- Add CI workflows (GitHub Actions) to run the predictor on dummy data and smoke-test the Streamlit apps.

---

## License

Add your preferred license (e.g., MIT) before making the repository public.

