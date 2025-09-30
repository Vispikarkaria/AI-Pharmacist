# Code Overview

This document provides a narrative explanation of the major Python entry points in **AI Pharmacist**. Use it as a companion to the in-line docstrings and README for quicker onboarding.

## Streamlit Applications

### `app.py`
- Minimal Streamlit scaffold that exposes a single text box for pharmacist queries.
- Delegates retrieval and generation to the shared backend helpers in `improved_predict.py`.
- Ideal for smoke testing LLM credentials or showcasing the tuned answers.

### `app_ai_pharmacist.py`
- Richer workflow that guides the user through patient information capture, retrieval, generation, and citation presentation.
- Integrates guardrails for unsafe requests (e.g., pregnancy contraindications) by routing through `evaluate_ai_pharmacist.py`.
- Produces a per-claim evidence panel to highlight which sentences support each recommendation.

### `app_ai_pharmacist_v2.py`
- Iteration of the main app with layout improvements (sidebar controls, collapsible evidence sections).
- Shares most of its backend logic with `app_ai_pharmacist.py`, but cleans up the UI code paths for multi-turn conversations.

## Data & Index Utilities

### `build_index.py`
- Reads the `gold_corpus/` text files, embeds them with the configured vector store, and persists the index expected by the Streamlit apps.
- Supports incremental rebuilds; uses filename timestamps to avoid redundant work.

### `build_vector_store_pdfs_only.py`
- Specialized variant focused on PDF ingestion (for teams that maintain a separate PDF knowledge base).
- Handles PDF → text extraction before invoking the shared indexing routines.

### `make_paper_testset.py`
- Primary data preparation script that assembles `dataset.jsonl` from raw annotations.
- Normalizes source titles, canonicalizes dose information, and enforces schema validation.

### `make_dummy_predictions.py`
- Produces baseline JSONL predictions using heuristic answers.
- Useful for regression testing the evaluator when LLM access is offline.

## Prediction & Evaluation

### `improved_predict.py`
- Core helper for composing answers from retrieved documents.
- Implements the “UGFR” (Ungrounded Findings Reduction) heuristics that boost support ratio and citation precision.

### `predict_win.py`
- Windows-friendly wrapper around the prediction flow; primarily adjusts file path handling and CLI defaults.

### `mini_evaluator.py`
- Lightweight evaluator that computes support ratio, dose accuracy, citation precision, citation coverage, and hallucination rate per system.
- Comparable to the paper’s evaluation harness but stripped of heavy dependencies.

### `paper_template/`
- `predictors/predict_template.py`: Template predictor that emits all four system variants in a single pass. Designed for co-development with an LLM coding agent.
- `utils/normalization.py`, `utils/dose.py`, `utils/support.py`: Shared helpers for canonicalizing titles, extracting doses, aligning frequency tokens, and scoring lexical overlap.
- `debug/inspect_example.py`: Per-example debugger that prints answers, support status, and dose-matching diagnostics.
- `debug/eval_wrapper.py`: Post-processing script to aggregate evaluator outputs and print quick roll-ups.
- `tests/test_metrics.py`: Pytest regression covering the canonical dose emission helper.

## Legacy & Paper Artifacts

### `evaluate_ai_pharmacist.py`
- Earlier evaluation stack retained for reproducibility. Maintained as a reference implementation alongside the new mini evaluator.

### `paper_results.py`
- Scripts used to generate paper-ready tables and plots from evaluation outputs.

## Directory Assets

| Directory | Purpose |
| --------- | ------- |
| `gold_corpus/` | Authoritative excerpts used for evidence alignment and citation checking. |
| `preds_tuned/` | JSONL predictions that produced the metrics in `results_tuned/`. |
| `results_tuned/` | Aggregated metrics and LaTeX/JSON summaries from the latest tuned run. |
| `docs/` | Markdown documentation (this overview, any future design notes, contribution guidelines, etc.). |

---

For deeper dives into individual modules, consult the inline docstrings (especially in `paper_template/utils/`) or trace the CLI entry points listed above.

