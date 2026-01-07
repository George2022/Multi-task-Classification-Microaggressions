# Multi-task-Classification-Microaggressions

This repository implements single-task and multi-task classifiers for microaggression detection and severity/type classification. It includes simple explainable baselines, a Hugging Face Trainer single-task pipeline, a custom multi-task PyTorch trainer (shared encoder + two heads), evaluation utilities, experiment orchestration, and plotting tools.

This README documents what was implemented, design choices, how to run things, known issues discovered during development, and recommended next steps so a teammate or an automated agent can pick up work and reproduce experiments.

## High-level goal
- Compare single-task (type or severity) and multi-task (shared encoder + type and severity heads) approaches for microaggression tasks.
- Provide fast explainable baselines (TF‑IDF + LogisticRegression) and reproducible training/evaluation experiments.

## What we implemented
- Data preprocessing improvements for robust reading of `data/processed/*.parquet` (SBF and Biasly).
- Baselines: `src/baselines.py` — TF‑IDF / CountVectorizer + LogisticRegression / LinearSVC pipelines, confusion matrices, and CSV outputs.
- Single-task training: `src/train_single.py` — Hugging Face Trainer workflow with compatibility shims, resume-from-checkpoint support, and CSV logging.
- Multi-task training: `src/train_multitask.py` — custom PyTorch loop using `AutoModel` encoder + two linear heads, mixed-batch sampling (SBF + Biasly), masked class-weighted losses, checkpointing, and an optional dynamic uncertainty-based task weighting scheme.
- Evaluation: `src/eval.py` — load a saved model, compute accuracy & macro-F1, save confusion matrices, and append results to CSV.
- Experiments & plotting: `src/experiments.py` and `src/plot_experiments.py` — grid-run orchestration (α/β and mix-ratio) and visualization utilities.
- Utilities: `src/utils.py` — run metadata helpers and small utilities (loss moving average, uncertainty weighting).

## Files of interest
- `src/data_prep.py` — robust parsing and selection of text/label columns for SBF/Biasly.
- `src/label_schemes.py` — label lists used by scripts.
- `src/baselines.py` — simple baselines and evaluation artifacts.
- `src/train_single.py` — single-task Trainer pipeline (type, severity).
- `src/train_multitask.py` — multi-task training loop (mixing, dynamic weighting).
- `src/eval.py` — evaluation script for saved models.
- `src/utils.py` — helper functions (moving average, uncertainty weights, run metadata).
- `src/experiments.py` — grid search runner for α/β and mix-ratio.
- `src/plot_experiments.py` — plotting utilities for experiment CSVs.

## Data expectations
- Processed parquet files are expected under `data/processed/`:
	- `sbf_train.parquet`, `sbf_dev.parquet`, `sbf_test.parquet`
	- `biasly_train.parquet`, `biasly_dev.parquet`, `biasly_test.parquet`
- Columns:
	- `text` (string)
	- SBF: `type_id` (0..n_types-1) and optionally `severity_id`
	- Biasly: `severity_id` (0..2)
- Important caveats found during development:
	- Some processed SBF splits had an incorrect text column (numeric). The code coerces text to string and drops empty entries.
	- SBF severity labels in current processed files were degenerate (e.g., all zeros). Do not rely on SBF-only severity evaluation without verifying label distributions.


## Outputs & conventions
- Checkpoints:
	- `outputs/<run>/checkpoint-<step>/pytorch_model.bin` and tokenizer files.
	- Final model: `outputs/<run>/final/`.
- Tables and metrics:
	- `reports/tables/train_single_results.csv` (single-task runs)
	- `reports/tables/eval_results.csv` (eval runs)
	- `reports/tables/experiments.csv` (experiments grid)
	- `outputs/multitask/reports_multitask_results.csv` (per MTL run summary)
- Figures: `reports/figs/` (confusion matrices, experiment plots)

## Design notes & implementation details
- `train_single.py` uses Hugging Face `Trainer`. It filters `TrainingArguments` kwargs for compatibility across transformers versions and only enables `load_best_model_at_end` when `evaluation_strategy` and `save_strategy` match.
- `train_multitask.py` uses `AutoModel` as the encoder and two linear heads. It constructs mixed mini-batches by concatenating SBF and Biasly samples per `--mix-ratio`. Missing labels are marked -100 and masked out of losses. Class weights are computed from training splits.
- Dynamic task weighting (`dynamic_uncertainty`) uses running averages of per-task losses and converts them into normalized weights each step.

## Known issues & caveats
- SBF severity labels may be degenerate in existing processed files; verify label distributions before trusting severity results.
- `train_multitask.py` previously had an indentation/import bug which was fixed; resume-from-checkpoint for multi-task is not yet implemented.


## Progress since the midterm
Highlights:
- Performed a reweighting experiment and a full retrain; produced per-example predictions and paired comparisons (files in `reports/tables/` and figures in `reports/figs/`).
- Built an evaluation pipeline that writes per-example prediction CSVs and aggregate metrics; added a prediction wrapper (`src/predict_from_wrapper.py`) to generate reproducible outputs without changing training code.
- Added analysis tools: paired comparison (paired-bootstrap + McNemar) and visualization scripts to produce confusion matrices and CSVs, plus `final_findings.md` that summarizes experiment results and artifacts in `reports/`.



