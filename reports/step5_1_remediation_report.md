# Step 5.1: Remediation Report

**Project:** Credit Risk Analytics & Prediction  
**Date:** 2026-12-07  
**Reference Audit:** [`reports/step5_final_independent_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_final_independent_audit.md) (Verdict: CONDITIONAL PASS)  
**Preservation Status:** All original Step 4 and Step 5 models, datasets, reports, templates, and charts remain intact and unmodified.

---

## 1. Issues Identified in Step 5 Audit & Corrections Applied

| # | Area | Original Issue Identified | Remediation Completed | Deliverable |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Optimization Report Prose** | Hardcoded `ROC-AUC = 0.7687`, `PR-AUC = 0.2588`, wrong ablation deltas (`0.0000` to `-0.0004`), wrong winning hyperparameters under candidate names, wrong CV std (`+/- 0.0031`), and stale Step 4 holdout counts (`TP=3,375`, `TN=40,793`, `\$174.12M`) in Section 4. | Created corrected report bound strictly to saved Step 5 models, JSON/CSV outputs, and chart [`16_feature_ablation_comparison.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/16_feature_ablation_comparison.png). Added `Random_Forest_Ablated` verified metrics and removed overbroad ECOA compliance claims. | [`reports/step5_model_optimization_report_corrected.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_report_corrected.md) |
| **2** | **Fairness Audit Report** | Omitted `2` `XNA` records (`61,501` vs `61,503`); contradictory AIR formula (`95.64%` vs `83.73%`); wrong TPR/FPR gaps (`2.48 pp` vs actual `10.08 pp` TPR / `9.94 pp` FPR); wrong age prose (`66.8%`/`76.5%` vs `48.85%`/`77.97%`); missing `62+` elderly analysis; undisclosed `NAME_FAMILY_STATUS_TE` usage. | Created corrected fairness report with all `61,503` borrowers (`F`, `M`, `XNA`), corrected `AIR = 83.73%`, true TPR/FPR disparities, dedicated `62+` analysis (`N = 4,810`, `84.66%` approval), marital-status subgroup outcomes, and explicit compliance disclaimer. | [`reports/step5_fairness_audit_corrected.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit_corrected.md) |
| **3** | **Threshold Analysis Report** | Overstated SR 11-7 compliance claim and did not disclose that Step 5 raw OOF arrays were not saved to disk. | Created corrected threshold report documenting exact holdout losses (`\$175.31M` LGB, `\$174.56M` XGB), code/chart/validation-divergence provenance for `0.47`, and explicit non-reproducibility notice for original Step 5 OOF arrays. | [`reports/step5_threshold_analysis_corrected.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_threshold_analysis_corrected.md) |
| **4** | **Protected Feature Governance** | `NAME_FAMILY_STATUS_TE` (marital status, rank #25) and unconstrained age variables (`DAYS_BIRTH` #12, `EMPLOYED_TO_AGE_RATIO` #13, `AGE_YEARS` #15) were not evaluated for removal/remediation. | Executed empirical feature-importance, proxy-correlation, and subgroup impact analysis, plus controlled retraining of Candidate B (no marital status) and Candidate C (no marital status & no age features). | [`reports/step5_1_feature_governance_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_1_feature_governance_report.md) |
| **5** | **Reproducibility Trail** | Step 5 did not persist OOF predictions or validation prediction arrays. | Saved validation predictions for Candidate A, and saved full `246,008`-row training OOF predictions, `61,503`-row validation predictions, feature lists, seeds, and library versions for Candidates B and C in `models/step5_1/`. | [`models/step5_1/step5_1_metadata.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5_1/step5_1_metadata.json) |

---

## 2. Original vs. Corrected Step 5 Metrics Reconciliation (`61,503` Holdout Records)

| Metric (Champion LightGBM Step 5) | Original Incorrect Report Text | Corrected & Verified Value | Source of Truth |
| :--- | :---: | :---: | :--- |
| **Validation ROC-AUC** | `0.7687` (Sec. 1 prose) | **`0.7674`** (`0.767376`) | [`step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json) / saved `.joblib` |
| **Validation PR-AUC** | `0.2588` (Sec. 1 prose) | **`0.2566`** (`0.256647`) | [`step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json) / saved `.joblib` |
| **Gender Ablation Delta (LGB)** | `-0.0003` (Sec. 1 & 2 prose) | **`-0.0018`** (baseline) / **`-0.0016`** (tuned) | [`16_feature_ablation_comparison.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/16_feature_ablation_comparison.png) & CSV |
| **Winning LGB CV Std** | `+/- 0.0031` (Sec. 3 prose) | **`+/- 0.0013`** | [`step5_cross_validation_results.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_cross_validation_results.csv) |
| **Winning LGB Params** | Candidate 3 params (`num_leaves=38`) | **Candidate 1** (`num_leaves=31, max_depth=6, lr=0.03`) | [`best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json) |
| **Winning XGB Params** | Candidate 1 params (`max_depth=5`) | **Candidate 3** (`max_depth=6, min_child_weight=8`) | [`best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json) |
| **Holdout TP / TN / Recall (`p*=0.47`)** | `TP=3,375` / `TN=40,793` / `67.98%` (Sec. 4 prose) | **`TP=3,548`** / **`TN=38,481`** / **`71.46%`** | [`step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json) |
| **Holdout Expected Loss (`p*=0.47`)** | `\$174.12M` (Sec. 4 prose) | **`\$175.31M`** (`\$175,305,000`) | Recalculated: `1,417 x \$60k + 18,057 x \$5k` |
| **Gender Counts (`F` / `M` / `XNA`)** | `40,561` / `20,940` (`XNA` omitted) | **`40,561` / `20,940` / `2`** (`61,503` total) | `val_target.parquet` $\bowtie$ `application_train.csv` |
| **Gender Approval Rates (`F` / `M`)** | `72.93%` / `69.75%` (Sec. 2.1 prose) | **`68.68%` / `57.50%`** (`50.00%` `XNA`) | Saved `.joblib` inference |
| **Gender AIR (`Male / Female`)** | `95.64%` in formula vs `83.73%` in verdict | **`83.73%`** (`0.837290`, Female ref) | `57.5024% / 68.6768%` |
| **Gender TPR Gap (`M` vs `F`)** | `69.31%` vs `66.83%` (`2.48 pp`) | **`77.22%` vs `67.14%` (`10.08 pp`)** | Saved `.joblib` inference |
| **Gender FPR Gap (`M` vs `F`)** | `30.20%` vs `26.60%` (`3.60 pp`) | **`38.57%` vs `28.63%` (`9.94 pp`)** | Saved `.joblib` inference |
| **Age Approval (`<35` / `50+` / `62+`)** | `66.8%` / `76.5%` / Not reported | **`48.85%` / `77.97%` / `84.66%`** | Saved `.joblib` inference |

---

## 3. Controlled Step 5.1 Candidate Comparison Summary

All candidates were trained/evaluated using identical `LGBM_Candidate_1_ConservativeReg` hyperparameters (`random_state=42`) and illustrative loss parameters (`FN=\$60,000`, `FP=\$5,000`). Thresholds for Candidates B and C were calibrated strictly on `246,008`-row training OOF predictions (persisted in `models/step5_1/`). Full metrics are saved in [`reports/step5_1_candidate_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_1_candidate_comparison.csv).

| Candidate | Features | OOF Threshold ($p^*$) | CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Recall | Precision | Expected Loss | Gender AIR (M/F) | Age 62+ Approval | Marital Spread (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate A** (Step 5 LightGBM) | 181 | 0.47 *(OOF not saved)* | 0.7628 | 0.7674 | **0.2566** | 71.46% | **16.42%** | **\$175.305M** | 83.73% | **84.66%** | 21.78 pp |
| **Candidate B** (No `NAME_FAMILY_STATUS_TE`) | 180 | **0.47** *(OOF saved)* | 0.7625 | **0.7681** | 0.2559 | 71.50% | 16.40% | \$175.405M | **83.99%** | 84.43% | **16.09 pp** |
| **Candidate C** (No Marital + No Age) | 177 | **0.46** *(OOF saved)* | 0.7604 | 0.7660 | 0.2551 | **72.95%** | 16.05% | \$175.340M | 83.38% | 83.24% | 17.60 pp |

### Key Remediation Conclusions
- **Candidate B (`models/step5_1/lightgbm_candidate_b_no_marital.joblib`)** eliminates direct marital-status input (`NAME_FAMILY_STATUS_TE`), reduces marital approval spread from `21.78 pp` to `16.09 pp`, improves validation ROC-AUC (`0.7681` vs `0.7674`) and Gender AIR (`83.99%` vs `83.73%`), and preserves full OOF and validation reproducibility at virtually identical expected loss (`+\$100k` / `+0.057%`).
- **Candidate C (`models/step5_1/lightgbm_candidate_c_no_marital_no_age.joblib`)** demonstrates that removing all age-related features (`AGE_YEARS`, `DAYS_BIRTH`, `EMPLOYED_TO_AGE_RATIO`) plus marital status shifts the OOF threshold to `0.46`, drops validation ROC-AUC by `-0.0021` vs Candidate B (`0.7660`), slightly lowers Gender AIR (`83.38%`), and increases elderly (`62+`) FPR from `14.21%` to `15.41%`.
