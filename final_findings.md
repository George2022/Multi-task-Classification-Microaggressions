# Final findings — multi-task microaggression experiments

This document summarizes the baseline and multi-task experiments we ran, the interventions (resampling and loss reweighting), and the key quantitative results. It also points to visual artifacts (confusion matrices) and paired comparisons between runs. Use this as the results section for the report; numbers and artifacts are reproducible from the `reports/` folder.

## Short summary
- Baseline (multi-task default training): severity macro-F1 ≈ 0.4861; type macro-F1 ≈ 0.8228 (see `reports/tables/reports_multitask_results.csv`).
- Reweight experiment (oversample + adjusted α/β during training): severity macro-F1 ≈ 0.5624; this improved severity detection relative to baseline.
- Retrain (full retrain with the same reweighting choices plus safe-saving fixes): severity macro-F1 ≈ 0.5760; small additional improvement over the original reweight run.

Key takeaways
- We achieved a notable improvement in severity macro-F1 over the baseline (≈ +0.09). The paired comparison (paired bootstrap) yields a mean delta ≈ +0.087 with a 95% CI that (in our run) barely excludes 0: [0.004, 0.166]. This suggests the retrain likely improved severity detection over baseline, though effect size is modest.
- Comparing retrain vs the original reweight run shows only a small delta (+0.013) with a CI that includes zero ([-0.05, +0.08]) — i.e., the retrain did not produce a reliably different result from the earlier reweight run.

Files produced (important ones)
- Per-example predictions
  - `reports/tables/multitask_predictions.csv` (baseline predictions)
  - `reports/tables/multitask_predictions_reweight.csv` (reweight predictions)
  - `reports/tables/multitask_predictions_reweight_retrain.csv` (retrain predictions)
- Aggregate metrics
  - `reports/tables/metrics_reweight/` (per-source/per-class metrics for reweight)
  - `reports/tables/metrics_reweight_retrain/` (for retrain)
- Paired comparisons
  - `reports/tables/mcnemar_results.txt` (original reweight vs baseline McNemar)
  - `reports/tables/comparison_retrain_vs_reweight.txt`
  - `reports/tables/comparison_retrain_vs_baseline.txt`

## Experiment descriptions

Baseline
- Multi-task model: shared encoder (AutoModel) + two linear heads (type, severity). Trained on mixed batches using SBF (type data) and Biasly (severity data) with default class weights.

Reweight experiment
- Oversampled severity examples (WeightedRandomSampler) in the Biasly stream.
- Adjusted multi-task loss weighting (α, β) to emphasize severity (config used in the run is recorded in the run metadata and `outputs/` folder).

Retrain
- Full retrain run using the reweight settings and additional training robustness fixes (atomic checkpoint saves, permissive checkpoint loading for head re-use). Completed successfully and evaluated on SBF/Biasly test splits.

## Numeric results (selected)

From `reports/tables/reports_multitask_results.csv` and the paired comparison outputs:

- Baseline (multi-task default):
  - test severity macro-F1 = 0.486122
  - test type macro-F1 = 0.822811

- Reweight (original run):
  - test severity macro-F1 = 0.562383

- Retrain (reweight retrain):
  - test severity macro-F1 = 0.576035
  - test type macro-F1 (SBF) = 0.812589 (see `reports/tables/metrics_reweight_retrain/metrics_by_source.csv`)

Paired comparison highlights (see comparison files)

- Reweight vs baseline (previously computed):
  - McNemar p ≈ 0.594 (no strong per-example disagreement evidence)
  - Severity macro-F1: new=0.5624, base=0.4861, delta ≈ +0.0763

- Retrain vs reweight (current comparison):
  - McNemar p ≈ 0.374
  - Severity macro-F1: retrain=0.5760, reweight=0.5624, delta ≈ +0.0137 (95% CI includes 0)

- Retrain vs baseline (current comparison):
  - McNemar p ≈ 0.832
  - Severity macro-F1: retrain=0.5760, baseline=0.4861, delta ≈ +0.0899 (paired-bootstrap 95% CI: [0.004, 0.166])

Notes on interpretation
- Severity labels are imbalanced (supports: low >> med >> high). See `reports/tables/metrics_reweight_retrain/metrics_per_severity.csv` for per-class supports and F1. Small support for medium/high classes increases uncertainty.
- McNemar and bootstrapped F1 test different hypotheses. McNemar tests whether the models differ on individual examples (binary correctness), while paired bootstrap estimates the distribution of the macro-F1 difference. It's possible for one to look non-significant while the other suggests an effect due to differences in sensitivity.

## Visuals (confusion matrices)
Confusion matrices (raw and normalized) for severity and type were generated for the main runs; these make class-specific behavior and confusions easy to inspect.

- Baseline
  - `reports/figs/baseline_confusion_severity.png`
  - `reports/figs/baseline_confusion_severity_norm.png`
  - `reports/figs/baseline_confusion_type.png`
  - `reports/figs/baseline_confusion_type_norm.png`

- Reweight
  - `reports/figs/reweight_confusion_severity.png`
  - `reports/figs/reweight_confusion_severity_norm.png`
  - `reports/figs/reweight_confusion_type.png`
  - `reports/figs/reweight_confusion_type_norm.png`

- Retrain
  - `reports/figs/retrain_confusion_severity.png`
  - `reports/figs/retrain_confusion_severity_norm.png`
  - `reports/figs/retrain_confusion_type.png`
  - `reports/figs/retrain_confusion_type_norm.png`

CSV versions of the confusion matrices are also in `reports/tables/` with filenames like `retrain_cm_severity.csv` and `retrain_cm_type.csv`.

## Limitations & next steps
- We did not exhaustively search α/β or oversampling hyperparameters; a small grid search could find a sweet spot that improves severity without harming type.
- Class imbalance for severity (particularly `high`) limits power. Consider data augmentation, external severity-labeled datasets, or stronger class-weighting schemes.
- For stronger claims about significance, we would need to re-run paired-bootstrap with more iterations (≥2000) and consider permutation tests as an alternative.
- Optionally perform qualitative error analysis using `reports/tables/high_confidence_errors_reweight.csv` and the confusion matrices to surface common failure modes.
