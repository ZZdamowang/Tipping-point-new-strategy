[README.md](https://github.com/user-attachments/files/28436309/README.md)
# Tipping-point-new-strategy# GPU-Accelerated Outcome-Missingness Tipping-Point Analysis

This document describes the reproducible workflow used to evaluate whether unmeasured PHQ-9 and GAD-7 outcomes in controls could alter the MK-7 association signal.

No row-level study data are included in this public package. The scripts expect a private workbook matching `E_C_*.xlsx` in the repository root; this file is excluded by `.gitignore`.

## Purpose

The control group did not have measured PHQ-9 or GAD-7 score categories. This creates structural outcome missingness: the outcomes are absent by design rather than missing at random. The goal of this workflow is not to impute the true control-group symptom distribution. Instead, it asks a robustness question:

> Under alternative assumed control-group outcome assignments, how often does the MK-7 association remain statistically significant and directionally consistent?

The analysis is therefore an outcome-missingness tipping-point analysis.

## Why GPU Acceleration Is Used

The computational bottleneck is not data loading or plotting, but repeated model fitting across a very large number of hypothetical control-outcome assignments. For example, exact enumeration at K = 4 requires fitting the same logistic model across 4,598,126 assignments, and the tipping-point scans evaluate up to 1,000,000 assignments per K value.

The scripts therefore represent outcome assignments and model matrices as PyTorch tensors and fit many independent assignment-specific models in batches. This maps naturally to GPU computation because the same linear algebra operations are repeated across thousands of assignments at once. CPU execution is supported through `--device cpu` for small tests and debugging, but full-scale exact enumeration and grid scans are expected to be substantially slower on CPU.

For reproducibility and benchmarking, the main scripts write elapsed time and throughput fields to their run logs, including `elapsed_seconds`, `elapsed_minutes`, `samples_per_second`, `combinations_per_second`, or `assignments_per_second` depending on the script. These timing fields can be used to document the practical speed gain from GPU execution on a given machine.

## Analysis Set

- Study frame: participants aged 12-50 years.
- Cases: 162 in the Table 1 frame.
- Controls: 104 in the Table 1 frame.
- Sensitivity models: 161 cases with measured PHQ-9/GAD-7 categories and 104 controls with assigned hypothetical outcomes.
- Exposures: MK-4 and MK-7, natural-log transformed and standardized.
- Covariates in the assignment models: standardized age and male sex indicator.
- Group covariate: not included. The purpose is to assess sensitivity to unmeasured control outcomes, not to estimate an independent case-control group effect.

## Score Coding

Binary analysis:

```text
01  = original categories 0 or 1
234 = original categories 2, 3, or 4
```

Three-category analysis:

```text
0  = original category 0
12 = original categories 1 or 2
34 = original categories 3 or 4
```

These are analytical category codes and should not be interpreted as standard PHQ-9 or GAD-7 total-score cutoffs.

## Binary Exact Enumeration

At K = 4, approximately 4% of controls were assigned to the higher-symptom category. All possible assignments of 4 events among 104 controls were exactly enumerated:

```text
C(104, 4) = 4,598,126 assignments
```

Example commands:

```powershell
.venv_cuda\Scripts\python.exe scripts\10_phq_gpu_exact_combinations.py --device cuda --tag exact_age12_50_choose4 --c-events 4
.venv_cuda\Scripts\python.exe scripts\13_gad_gpu_exact_combinations.py --device cuda --tag exact_age12_50_choose4 --c-events 4
```

Primary outputs:

```text
analysis_output/phq_gpu_exact/exact_age12_50_choose4/summary_terms.csv
analysis_output/gad_gpu_exact/exact_age12_50_choose4/summary_terms.csv
analysis_output/phq_gpu_exact/exact_age12_50_choose4/run_log.json
analysis_output/gad_gpu_exact/exact_age12_50_choose4/run_log.json
```

Key MK-7 exact-enumeration results:

| Outcome | K | Assignments | MK-7 median OR | OR 2.5%-97.5% | Median P | P < 0.05 rate |
|---|---:|---:|---:|---:|---:|---:|
| PHQ-9 01 vs 234 | 4 | 4,598,126 | 0.6236 | 0.580-0.683 | 0.00531 | 99.94% |
| GAD-7 01 vs 234 | 4 | 4,598,126 | 0.5757 | 0.531-0.637 | 0.00203 | 99.999% |

## Binary Tipping-Point Scan

To identify the control event rate at which the MK-7 signal loses assignment-level stability, K was scanned from 4 to 35. For each K, 1,000,000 fixed-event-count assignments were sampled and the following logistic regression model was fitted:

```text
Outcome_01_vs_234 ~ logMK4_z + logMK7_z + age_z + male
```

Example commands:

```powershell
.venv_cuda\Scripts\python.exe scripts\11_phq_tipping_point_gpu.py --samples 1000000 --tag tipping_age12_50_1m --low 4 --high 35
.venv_cuda\Scripts\python.exe scripts\14_gad_tipping_point_gpu.py --samples 1000000 --tag tipping_age12_50_1m --low 4 --high 35
python scripts\12_plot_phq_tipping_point.py --tag tipping_age12_50_1m
python scripts\15_plot_gad_tipping_point.py --tag tipping_age12_50_1m
```

Primary outputs:

```text
analysis_output/phq_tipping_point/tipping_age12_50_1m/tipping_point_k_terms.csv
analysis_output/phq_tipping_point/tipping_age12_50_1m/tipping_points.csv
analysis_output/phq_tipping_point/tipping_age12_50_1m/k_run_log.csv
analysis_output/gad_tipping_point/tipping_age12_50_1m/tipping_point_k_terms.csv
analysis_output/gad_tipping_point/tipping_age12_50_1m/tipping_points.csv
analysis_output/gad_tipping_point/tipping_age12_50_1m/k_run_log.csv
```

Tipping-point definitions:

- 95% stability threshold: the smallest K at which fewer than 95% of assignments yield P < 0.05 for MK-7.
- 50% majority-significance threshold: the smallest K at which fewer than 50% of assignments yield P < 0.05 for MK-7.

Observed tipping points:

| Outcome | P < 0.05 rate falls below 95% | Control event rate | P < 0.05 rate falls below 50% | Control event rate |
|---|---:|---:|---:|---:|
| PHQ-9 01 vs 234 | K = 9 | 8.65% | K = 18 | 17.31% |
| GAD-7 01 vs 234 | K = 12 | 11.54% | K = 23 | 22.12% |

## Three-Category Double-Intersection Analysis

The three-category extension assigns controls to categories 0, 12, and 34. For each quota pair (k12, k34), the model is:

```text
Outcome_3cat ~ logMK4_z + logMK7_z + age_z + male
```

The multinomial baseline category is 0. The key heatmap metric is:

```text
both_sig_negative_rate =
P(12 vs 0 P < 0.05 and beta < 0, and 34 vs 0 P < 0.05 and beta < 0)
```

This is a stricter criterion than using only one contrast or a global test, because MK-7 must be significant and directionally consistent for both non-reference symptom categories.

Example command for the full 40 by 40 interpretation window:

```powershell
.venv_cuda\Scripts\python.exe scripts\24_tri_window_intersection_sampling.py --max-k12 40 --max-k34 40 --samples-per-cell 10000 --device cuda
```

Primary outputs:

```text
analysis_output/tri_multinomial_grid_sampling/window_k12_40_k34_40_10k/window_k12_40_k34_40_mk7_intersection_summary.csv
analysis_output/tri_multinomial_grid_sampling/window_k12_40_k34_40_10k/window_k12_40_k34_40_mk7_metric_summary.csv
analysis_output/tri_multinomial_grid_sampling/window_k12_40_k34_40_10k/run_logs.json
```

Manuscript Figure 2 heatmaps can be regenerated from the aggregate summary tables. The manuscript-specific composite-figure assembly scripts were kept outside this minimal computational package because they depend on local figure-layout folders. They are not required to reproduce the numerical results.

Displayed heatmap summaries:

| Window | Outcome | k12 range | k34 range | Cells | Mean rate | Median rate | Min-max |
|---|---|---:|---:|---:|---:|---:|---:|
| wide | PHQ-9 | 0-20 | 0-10 | 231 | 69.8% | 69.5% | 28.7-100.0% |
| axis30 | GAD-7 | 0-30 | 0-30 | 961 | 67.2% | 69.3% | 14.0-100.0% |

## Interpretation Guardrails

- Do not describe assigned control outcomes as observed, reported, or measured.
- Do not interpret heatmap colors as true control-group prevalence.
- Do not describe all K values as exhaustively enumerated. K = 4 was exact; tipping-point scans used Monte Carlo assignment sampling.
- Do not call the Figure 2 models fully adjusted unless a script explicitly includes batch, thyroid function, and hematological covariates.
- This analysis evaluates robustness to unmeasured control outcomes. It does not estimate causal effects and does not replace a design in which controls receive the same psychological scales as cases.

## Files to Include in a Public Repository

Minimum reproducible code:

```text
scripts/10_phq_gpu_exact_combinations.py
scripts/11_phq_tipping_point_gpu.py
scripts/12_plot_phq_tipping_point.py
scripts/13_gad_gpu_exact_combinations.py
scripts/14_gad_tipping_point_gpu.py
scripts/15_plot_gad_tipping_point.py
scripts/24_tri_window_intersection_sampling.py
```

Recommended documentation:

```text
README.md
DATA_PRIVACY.md
environment.yml or requirements.txt
data_dictionary.md
example_run_commands.md
```

Recommended summary outputs:

```text
analysis_output/phq_gpu_exact/exact_age12_50_choose4/summary_terms.csv
analysis_output/gad_gpu_exact/exact_age12_50_choose4/summary_terms.csv
analysis_output/phq_tipping_point/tipping_age12_50_1m/tipping_points.csv
analysis_output/gad_tipping_point/tipping_age12_50_1m/tipping_points.csv
analysis_output/tri_multinomial_grid_sampling/window_k12_40_k34_40_10k/window_k12_40_k34_40_mk7_metric_summary.csv
```

Large raw per-assignment arrays are not required for the manuscript-level reproducibility package if the scripts, input schema, run logs, and summary outputs are provided.
