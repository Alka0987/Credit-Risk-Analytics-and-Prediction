# Step 5: Final Independent Audit Report

**Project:** Credit Risk Analytics & Prediction  
**Audit Subject:** Step 5 Model Optimization, Fair Lending Remediation, Threshold Calibration & Reporting  
**Audit Date:** 2026-12-07  
**Overall Audit Status:** **CONDITIONAL PASS** (Saved models and numerical metrics in JSON/CSV/charts are reproducible and verified; markdown reports contain material template discrepancies, OOF prediction arrays were not persisted, and fair-lending/compliance governance gaps require remediation)  
**Recommendation on Step 6:** **HOLD — Resolve critical documentation discrepancies and fair-lending feature governance findings (specifically `NAME_FAMILY_STATUS_TE` and `62+` age treatment) before starting Step 6.**

---

## 1. Audit Scope & Methodology

This independent audit evaluated all Step 5 deliverables, serialized models, configuration files, datasets, and reports without retraining any model, without modifying or overwriting any existing Step 4 or Step 5 artifact, and without generating synthetic or dummy data.

### Verification Principles & Approach
1. **No Retraining / Non-Destructive Inspection:** All Step 4 and Step 5 files were inspected read-only. Because raw prediction arrays were not persisted to disk, validation probabilities were generated strictly by loading the saved Step 5 `.joblib` models (`models/step5/`) and scoring `data/processed/val_processed.parquet` (with the exact column sanitization `re.sub(r'[^A-Za-z0-9_]+', '_', col)` and removal of `CODE_GENDER_M` used at inference).
2. **Primary-Key & Split Integrity:** Verified exact record counts, default rates, and `SK_ID_CURR` disjointness across `train_processed.parquet`, `val_processed.parquet`, `train_target.parquet`, `val_target.parquet`, and raw demographic labels in `home-credit-default-risk/application_train.csv`.
3. **Mathematical & Economic Reconciliation:** Independently recalculated confusion matrices, precision, recall, F1, ROC-AUC, PR-AUC, Gini ($2 \times \text{ROC-AUC} - 1$), and expected monetary loss:
   $$\text{Expected Loss} = (\text{FN} \times \$60{,}000) + (\text{FP} \times \$5{,}000)$$
   and reconciled results against JSON/CSV outputs and markdown reports.
4. **Fairness & Regulatory Review:** Recomputed subgroup metrics and Adverse Impact Ratios (AIR) across gender (`F`, `M`, `XNA`) and age buckets, added a dedicated analysis for elderly applicants aged `62+` (`12 CFR § 1002.6(b)(2)`), and audited all legal/regulatory compliance claims.

---

## 2. Files and Artifacts Verified

### 2.1 Step 5 Model Binaries & Machine-Readable Metadata (`models/step5/`)
| Artifact | Size (Bytes) | Last Modified | Audit Check |
| :--- | :---: | :---: | :--- |
| [`models/step5/lightgbm_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/lightgbm_tuned.joblib) | 1,583,204 | 2026-11-29 23:13:17 | **VERIFIED** — `LGBMClassifier`, 181 features, no gender features, params match `LGBM_Candidate_1_ConservativeReg` |
| [`models/step5/xgboost_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/xgboost_tuned.joblib) | 1,547,285 | 2026-11-29 23:13:17 | **VERIFIED** — `XGBClassifier`, 181 features, no gender features, params match `XGB_Candidate_3_BalancedDepth6` |
| [`models/step5/logistic_regression_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/logistic_regression_ablated.joblib) | 2,335 | 2026-11-29 23:13:17 | **VERIFIED** — 181 features, exact match to `step5_metrics.json` |
| [`models/step5/random_forest_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/random_forest_ablated.joblib) | 24,277,305 | 2026-11-29 23:13:17 | **VERIFIED (Incomplete Reporting)** — Loads & scores 181 features cleanly, but omitted from `step5_metrics.json` and `step5_model_comparison.csv` |
| [`models/step5/scaler_step5.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/scaler_step5.joblib) | 10,239 | 2026-11-29 23:13:17 | **VERIFIED** — `StandardScaler`, 181 features |
| [`models/step5/best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json) | 1,035 | 2026-11-29 23:13:17 | **VERIFIED** — Matches saved LightGBM/XGBoost model params and threshold `0.4699999999999999` (`0.47`) |
| [`models/step5/step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json) | 1,650 | 2026-11-29 23:13:17 | **VERIFIED** — Reproduces `0.00e+00` error against saved LightGBM, XGBoost, and Logistic Regression models |

### 2.2 Step 5 CSVs, Reports, Templates, Scripts & Charts
| Artifact | Audit Check |
| :--- | :--- |
| [`reports/step5_cross_validation_results.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_cross_validation_results.csv) | **VERIFIED** — 6 CV candidates (3 LightGBM, 3 XGBoost); winning candidates and params match `best_hyperparameters.json` |
| [`reports/step5_model_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_comparison.csv) | **VERIFIED** — Matches Step 4 `model_metrics.json` and Step 5 `step5_metrics.json` |
| [`reports/step5_model_optimization_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_report.md) | **DISCREPANCIES FOUND** — Dynamic tables match CSV/JSON, but hardcoded template prose contains wrong ROC/PR, wrong ablation deltas, wrong winning hyperparameters, and Step 4 holdout TP/TN/loss numbers |
| [`reports/step5_fairness_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit.md) | **DISCREPANCIES FOUND** — Dynamic table matches Gender (`F`/`M`) and Age (`<35`, `35-50`, `50+`), but omits 2 `XNA` records, states wrong AIR formula (`95.64%` vs `83.73%`), wrong TPR/FPR gaps, wrong age prose, and omits `62+` analysis |
| [`reports/step5_threshold_analysis.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_threshold_analysis.md) | **VERIFIED WITH GOVERNANCE NOTE** — Loss numbers (`\$175.31M`, `\$174.56M`) reconcile with `step5_metrics.json`; SR 11-7 claim is overstated |
| [`reports/figures/16_feature_ablation_comparison.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/16_feature_ablation_comparison.png) | **VERIFIED** — Visual inspection confirms deltas `-0.0018`, `-0.0018`, `-0.0015`, `-0.0018` (contradicting report prose) |
| [`reports/figures/17_cv_hyperparameter_tuning.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/17_cv_hyperparameter_tuning.png) | **VERIFIED** — Visual inspection matches `step5_cross_validation_results.csv` |
| [`reports/figures/18_oof_threshold_calibration.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/18_oof_threshold_calibration.png) | **VERIFIED** — Shows OOF training loss curves (~`\$705M` minimum on 246,008 training rows) peaking/bottoming at `p* = 0.47` |
| [`reports/figures/19_fairness_demographic_parity.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/19_fairness_demographic_parity.png) | **VERIFIED** — Visual inspection shows `AIR = 83.73%` and bars matching recalculated table |
| [`scripts/step5_optimization.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step5_optimization.py) | **VERIFIED** — Static inspection confirms zero validation leakage in CV and OOF threshold selection |

### 2.3 Missing / Unpersisted Artifacts & Step 4 Preservation
- **Missing Saved Validation Predictions:** Raw validation probability/prediction files (e.g., `val_predictions.parquet`) were **not saved to disk**. Metrics were independently recomputed directly from the saved `.joblib` models on `val_processed.parquet` without retraining.
- **Missing Saved OOF Predictions (`NOT VERIFIED` Independently):** Raw 246,008-row OOF training prediction arrays (`best_lgb_oof_probs`, `best_xgb_oof_probs`) were **not saved to disk**. Without retraining 5-fold CV (prohibited by audit rules), the OOF threshold selection (`0.47`) cannot be arithmetically re-derived from saved OOF probabilities.
- **Step 4 Preservation:** Verified Step 4 models ([`models/lightgbm_model.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/lightgbm_model.joblib), [`models/xgboost_model.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/xgboost_model.joblib), etc. with 182 features including `CODE_GENDER_M`), [`models/model_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/model_metrics.json), [`reports/model_evaluation_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/model_evaluation_report.md), [`reports/step4_independent_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step4_independent_audit.md), and Step 4 figures (`10`–`15`) remain intact and unmodified.

---

## 3. Recalculated Metrics, Expected Losses & Threshold Audit

### 3.1 Dataset Size & Gender Group Reconciliation (Task 1)
- **Training Dataset (`train_processed.parquet` / `train_target.parquet`):** `246,008` rows, `182` raw features, `19,860` defaults (`8.0729%`).
- **Validation Dataset (`val_processed.parquet` / `val_target.parquet`):** **`61,503` rows**, `182` raw features (`181` post-ablation after removing `CODE_GENDER_M`), `4,965` defaults (`8.0728%`), `56,538` non-defaults (`91.9272%`).
- **Train/Validation `SK_ID_CURR` Overlap:** **`0` records** (100% disjoint).
- **Gender Reconciliation on Validation (`61,503` matched to `application_train.csv`):**
  - `F` (Female): **`40,561`** (`65.9496%`) | Defaults: `2,836` (`6.9919%`)
  - `M` (Male): **`20,940`** (`34.0471%`) | Defaults: `2,129` (`10.1671%`)
  - `XNA` (Not Specified): **`2`** (`0.0033%`) | Defaults: `0` (`0.0000%`)
  - **Total:** `40,561 + 20,940 + 2 = 61,503` (**Reconciled 100%**). Note: `step5_fairness_audit.md` omitted the 2 `XNA` applicants (`40,561 + 20,940 = 61,501`).

### 3.2 Recalculated Classification Metrics & Expected Loss (Tasks 2, 3 & 4)
Using the saved Step 5 models scored on `val_processed.parquet` (`181` features, `CODE_GENDER_M` removed), predictions were evaluated at `p* = 0.47` (`0.4699999999999999` in `best_hyperparameters.json` — verified identical results at exact `0.47` and `0.4699999999999999`) and at baseline `0.50`:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
$$\text{Expected Loss} = (\text{FN} \times \$60{,}000) + (\text{FP} \times \$5{,}000)$$

| Model (Saved `.joblib`) | Cutoff | ROC-AUC | PR-AUC | Gini | TN | FP | FN | TP | Precision | Recall | F1 | Expected Loss | `step5_metrics.json` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM_Tuned_Step5** | **0.47** | **0.7674** | **0.2566** | **0.5348** | **38,481** | **18,057** | **1,417** | **3,548** | **16.42%** | **71.46%** | **26.71%** | **\$175,305,000 (\$175.305M)** | **Exact Match (`0.00e+00`)** |
| **LightGBM_Tuned_Step5** | 0.50 | 0.7674 | 0.2566 | 0.5348 | 40,663 | 15,875 | 1,616 | 3,349 | 17.42% | 67.45% | 27.69% | \$176,335,000 (\$176.335M) | Exact Match (`Loss_at_0.50_M`) |
| **XGBoost_Tuned_Step5** | **0.47** | **0.7667** | **0.2554** | **0.5334** | **38,978** | **17,560** | **1,446** | **3,519** | **16.69%** | **70.88%** | **27.02%** | **\$174,560,000 (\$174.560M)** | **Exact Match (`0.00e+00`)** |
| **XGBoost_Tuned_Step5** | 0.50 | 0.7667 | 0.2554 | 0.5334 | 41,125 | 15,413 | 1,666 | 3,299 | 17.63% | 66.45% | 27.87% | \$177,025,000 (\$177.025M) | Exact Match (`Loss_at_0.50_M`) |
| **Logistic_Regression_Ablated_Step5** | 0.50 | 0.7492 | 0.2325 | 0.4985 | 39,028 | 17,510 | 1,584 | 3,381 | 16.18% | 68.10% | 26.15% | \$182,590,000 (\$182.590M) | Exact Match (`0.00e+00`) |
| **Random_Forest_Ablated_Step5** | 0.50 | 0.7462 | 0.2252 | 0.4925 | 43,458 | 13,080 | 2,053 | 2,912 | 18.21% | 58.65% | 27.79% | \$188,580,000 (\$188.580M) | Omitted from JSON/CSV |

- **Loss Calculation Verification:**
  - LightGBM (`0.47`): $(1{,}417 \times \$60{,}000) + (18{,}057 \times \$5{,}000) = \$85{,}020{,}000 + \$90{,}285{,}000 = \$175{,}305{,}000$ (`\$175.31M` rounded).
  - XGBoost (`0.47`): $(1{,}446 \times \$60{,}000) + (17{,}560 \times \$5{,}000) = \$86{,}760{,}000 + \$87{,}800{,}000 = \$174{,}560{,}000$ (`\$174.56M`).
  - **Economic Observation:** On holdout validation, Challenger `XGBoost_Tuned_Step5` achieves **`\$745,000` lower expected loss** (`\$174.560M` vs `\$175.305M`) than Champion `LightGBM_Tuned_Step5`, despite slightly lower ROC-AUC (`0.7667` vs `0.7674`).

### 3.3 OOF Threshold Selection & Model Version Verification (Tasks 5 & 6)
- **Threshold `0.47` Isolation (Task 5):**
  - **Verified by Code Inspection & Validation Divergence:** In [`scripts/step5_optimization.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step5_optimization.py), `compute_cost_curve` in Phase 3 is called strictly on `(y_train, best_lgb_oof_probs)` and `(y_train, best_xgb_oof_probs)` (`246,008` training rows). Chart [`18_oof_threshold_calibration.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/18_oof_threshold_calibration.png) shows training OOF expected losses bottoming around `~\$705M` at `p* = 0.47`. Furthermore, a diagnostic check on `val` confirms that validation loss actually minimizes at `0.46` (`\$175.085M`) for LightGBM and `0.45` (`\$174.300M`) for XGBoost—confirming `0.47` was not fitted to validation labels.
  - **NOT VERIFIED Independently:** Because raw OOF prediction arrays were not saved to disk, the OOF cost curve cannot be arithmetically recomputed without retraining 5-fold CV.
- **Model Version Consistency (Task 6):**
  - **Verified across serialized artifacts:** `lightgbm_tuned.joblib`, `xgboost_tuned.joblib`, `best_hyperparameters.json`, `step5_metrics.json`, `step5_cross_validation_results.csv`, and `step5_model_comparison.csv` all correspond to the exact same 2026-11-29 23:13 run, 181-feature schema, winning hyperparameters (`LGBM_Candidate_1_ConservativeReg` and `XGB_Candidate_3_BalancedDepth6`), and `0.47` cutoff.
  - **Broken in Markdown Report:** [`reports/step5_model_optimization_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_report.md) mixes hardcoded template values from other candidates/Step 4 with Step 5 table outputs (detailed in Section 5).

---

## 4. Recalculated Fairness Metrics (Tasks 7 & 8)

All fairness metrics below were recalculated directly from Champion `LightGBM_Tuned_Step5` predictions on the `61,503` holdout validation records at `p* = 0.47` (decision `y_pred = 1` means declined/flagged default; `approved = (y_pred == 0)` means approved).

### 4.1 Gender Fairness & Adverse Impact Ratio (Task 7)
- **Reference Group:** **Female (`F`)** — highest approval rate (`68.68%`).
- **Comparison Group:** **Male (`M`)** — lower approval rate (`57.50%`).
- **Unreported Group in Original Audit:** **`XNA`** (`N = 2`).

| Subgroup | Role | Count | Share | Actual Default Rate | Approved (`y_pred=0`) | Approval Rate (Selection Rate) | TN | FP | FN | TP | Default Recall (TPR) | Creditworthy Rejection (FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Female (`F`)** | **Reference** | 40,561 | 65.95% | 6.99% (2,836) | 27,856 | **68.68%** (68.6768%) | 26,924 | 10,801 | 932 | 1,904 | **67.14%** | **28.63%** |
| **Male (`M`)** | **Comparison** | 20,940 | 34.05% | 10.17% (2,129) | 12,041 | **57.50%** (57.5024%) | 11,556 | 7,255 | 485 | 1,644 | **77.22%** | **38.57%** |
| **`XNA`** | Omitted in report | 2 | 0.003% | 0.00% (0) | 1 | 50.00% | 1 | 1 | 0 | 0 | N/A (0 defaults) | 50.00% |

$$\text{AIR}_{\text{Gender (Male vs Female)}} = \frac{\text{Approval Rate}_{\text{Male}}}{\text{Approval Rate}_{\text{Female}}} = \frac{57.5024\%}{68.6768\%} = \mathbf{0.837290} \quad (\mathbf{83.73\%})$$

- **Four-Fifths Rule Assessment:** `83.73% >= 80.00%`, passing the 80% screening threshold by `3.73` percentage points (not `15.64` percentage points as erroneously implied by the `95.64%` equation in the report). For Challenger `XGBoost_Tuned_Step5` at `0.47`, Gender AIR is `58.61% / 69.40% = 84.44%`.
- **Error-Rate Disparity:** Male default recall (`77.22%`) exceeds Female recall (`67.14%`) by **`10.08` percentage points**, and Male creditworthy rejection rate (`38.57%`) exceeds Female FPR (`28.63%`) by **`9.94` percentage points**.

### 4.2 Separate Elderly Fairness Analysis: Age 62+ (Task 8)
Using `age_years = -DAYS_BIRTH / 365.25` (range `21.03` to `69.00` years), validation contains **`4,810` applicants aged 62+** (`7.82%` of validation; `236` defaults), providing ample statistical sample size. (Using `365.0` yields `4,847` applicants and nearly identical rates: `84.65%` approval, `4.91%` default rate.)

| Age Cohort | Count | Share | Actual Default Rate | Approved (`y_pred=0`) | Approval Rate | TN | FP | FN | TP | Default Recall (TPR) | Creditworthy Rejection (FPR) | Precision | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age `62+` (Elderly)** | **4,810** | 7.82% | **4.91%** (236) | 4,072 | **84.66%** | 3,935 | 639 | 137 | 99 | **41.95%** | **13.97%** | 13.41% | 20.33% |
| **Age `< 62` (Non-Elderly)** | **56,693** | 92.18% | **8.34%** (4,729) | 35,826 | **63.19%** | 34,546 | 17,418 | 1,280 | 3,449 | **72.93%** | **33.52%** | 16.53% | 26.95% |

- **Granular 4-Tier Age Breakdown (LightGBM Tuned @ 0.47):**
  - `< 35`: `N = 16,760` (`27.25%`), Default Rate `10.70%`, Approval **`48.85%`**, TPR `82.71%`, FPR `47.37%`
  - `35–50`: `N = 23,935` (`38.92%`), Default Rate `8.15%`, Approval **`64.70%`**, TPR `72.78%`, FPR `31.97%`
  - `50–62`: `N = 15,998` (`26.01%`), Default Rate `6.16%`, Approval **`75.97%`**, TPR `55.43%`, FPR `21.97%`
  - `62+`: `N = 4,810` (`7.82%`), Default Rate `4.91%`, Approval **`84.66%`**, TPR `41.95%`, FPR `13.97%`
  - Within `62+`: ages `[62, 65)` (`N = 3,160`) have `81.36%` approval (`5.60%` default rate) vs `[65, 70)` (`N = 1,650`) with `90.97%` approval (`3.58%` default rate); correlation between `AGE_YEARS` and predicted PD within `62+` is `r = -0.2217`. (XGBoost Tuned @ 0.47 shows a consistent pattern: `62+` approval `85.45%` vs `<62` `64.05%`.)
- **AIR & ECOA / Reg B `12 CFR § 1002.6(b)(2)` Caveat:**
  - Elderly applicants (`62+`) receive the highest approval rate (`84.66%`, `+21.46 pp` above `< 62`) and lowest FPR (`13.97%`). Conversely, comparing `< 62` to `62+` as reference yields $\text{AIR}_{<62 / 62+} = 63.19\% / 84.66\% = \mathbf{74.65\%}$ (`< 80%`), driven by the strong age-risk gradient in the data.
  - Because `DAYS_BIRTH` (gain rank #12), `EMPLOYED_TO_AGE_RATIO` (gain rank #13), and `AGE_YEARS` (gain rank #15) are active inputs in an unconstrained gradient-boosted tree model, favorable group averages **do not guarantee** that no individual `62+` applicant receives a negative age split/interaction under `12 CFR § 1002.6(b)(2)`.

---

## 5. Discrepancies Found (Tasks 4, 6, 7, 8, 9 & 10)

### 5.1 Discrepancies in [`reports/step5_model_optimization_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_report.md)
1. **Hardcoded Executive Summary Metrics (Line 22):** Claims Champion LightGBM achieved `ROC-AUC = 0.7687`, `PR-AUC = 0.2588`, and `Delta ROC = -0.0003`. Actual `LightGBM_Tuned_Step5` metrics are **`ROC-AUC = 0.7674`**, **`PR-AUC = 0.2566`**, and **`Delta ROC = -0.0016`** (vs Step 4 `0.7690`; ablated baseline `0.7672` has `Delta ROC = -0.0018`).
2. **Hardcoded Ablation Bullet Values (Lines 32–35):** States LR `0.7510 -> 0.7510 (0.0000)`, RF `0.7480 -> 0.7479 (-0.0001)`, XGB `0.7683 -> 0.7679 (-0.0004)`, LGB `0.7690 -> 0.7687 (-0.0003)`. Actual chart [`16_feature_ablation_comparison.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/16_feature_ablation_comparison.png) and saved models show **`-0.0018` (LR)**, **`-0.0018` (RF)**, **`-0.0015` (XGB)**, and **`-0.0018` (LGB)**.
3. **Mismatched Winning Hyperparameters & CV Std (Lines 54–58):**
   - Under `LGBM_Candidate_1_ConservativeReg`, prints Candidate 3's hyperparameters (`num_leaves=38, max_depth=7, learning_rate=0.02, min_child_samples=40, reg_alpha=0.2, reg_lambda=1.5`) instead of Candidate 1's actual saved parameters (`num_leaves=31, max_depth=6, learning_rate=0.03, colsample_bytree=0.70, subsample=0.80, min_child_samples=50, reg_alpha=1.0, reg_lambda=5.0`), and prints CV std `+/- 0.0031` instead of `+/- 0.0013`.
   - Under `XGB_Candidate_3_BalancedDepth6`, prints Candidate 1's hyperparameters (`max_depth=5, learning_rate=0.03, colsample_bytree=0.70, min_child_weight=5, reg_alpha=1.0, reg_lambda=3.0`) instead of Candidate 3's actual saved parameters (`max_depth=6, learning_rate=0.03, colsample_bytree=0.75, subsample=0.80, min_child_weight=8, reg_alpha=1.5, reg_lambda=5.0`).
4. **Stale Step 4 Holdout Numbers in Section 4 (Lines 71–74):** Reports `TP = 3,375 (67.98% Default Recall)`, `TN = 40,793`, and `Net Portfolio Loss = $174.12 Million`. Those are **Step 4** LightGBM numbers (`p = 0.50`, with gender), whereas actual Step 5 Champion LightGBM (`p* = 0.47`) achieved **`TP = 3,548` (`71.46%` Recall)**, **`TN = 38,481`**, **`FP = 18,057`**, **`FN = 1,417`**, and **Expected Loss = `\$175.31M` (`\$175,305,000`)**.

### 5.2 Discrepancies in [`reports/step5_fairness_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit.md)
1. **Omitted `XNA` Gender Records (Lines 17–18):** Female (`40,561`) + Male (`20,940`) = `61,501`, omitting `2` `XNA` applicants (`61,503` total).
2. **Contradictory & Incorrect AIR Formula (Lines 31–34):** Line 31 prints `69.75% / 72.93% = 95.64% (0.9564)`, while line 33 prints `AIR = 83.73%`. Line 34 repeats `72.93%` vs `69.75%` and `7.00%` vs `10.15%`. Actual rates are **`57.50% / 68.68% = 83.73%`** (default rates `6.99%` F vs `10.17%` M).
3. **Incorrect TPR & FPR Disparities (Lines 38–43):** Claims Female TPR `66.83%`, Male TPR `69.31%` (`2.48 pp` difference), Female FPR `26.60%`, Male FPR `30.20%`. Actual values are **Female TPR `67.14%` vs Male TPR `77.22%` (`10.08 pp` difference)** and **Female FPR `28.63%` vs Male FPR `38.57%` (`9.94 pp` difference)**.
4. **Incorrect Age Approval Prose & Missing `62+` Analysis (Line 57):** Claims Young (`<35`) approval is `66.8%` and Senior (`50+`) is `76.5%` (actual table values: **`48.85%`** and **`77.97%`**), and does not report the `62+` subgroup (`N = 4,810`, `84.66%` approval).

### 5.3 Regulatory, Fair-Lending & Pipeline Governance Findings (Task 10)
1. **Overstated Compliance Claims:**
   - `step5_model_optimization_report.md` claims *"full ECOA sex-based compliance"* and labels models *"Remediated (Gender Excluded + Tuned)"* under *"Fair Lending Compliance"*. **Removing a protected variable (`CODE_GENDER_M`) is necessary to prevent overt sex-based disparate treatment, but does NOT establish legal or regulatory compliance under ECOA / Regulation B**, nor does `AIR = 83.73% >= 80%` eliminate disparate impact, proxy discrimination, or error-rate disparity (`+10.08 pp` TPR / `+9.94 pp` FPR) risks.
   - `step5_fairness_audit.md` claims *"fully complying with statutory age requirements"* without testing `62+` or proving non-negative tree weighting on `AGE_YEARS` / `DAYS_BIRTH` under `12 CFR § 1002.6(b)(2)`.
   - `step5_threshold_analysis.md` claims OOF calibration *"achieves the exact same operational efficiency... satisfying SR 11-7 model risk management standards."* This overstates compliance: SR 11-7 encompasses full lifecycle governance, persisted audit trails (OOF arrays are missing), sensitivity analysis on real heterogeneous `EAD`/`LGD`/`NIM` (currently fixed illustrative `\$100k`/`60%`/`5%` proxies), and accurate documentation.
2. **Active Protected-Attribute Feature (`NAME_FAMILY_STATUS_TE`) Not Disclosed:**
   - Inspection of the 181-feature schema in `lightgbm_tuned.joblib` and `xgboost_tuned.joblib` confirms **`NAME_FAMILY_STATUS_TE`** (target-encoded marital status) remains an active model input (LightGBM gain rank #25). Using marital status directly in underwriting violates ECOA / Regulation B (`12 CFR § 1002.6(b)(8)` unless strictly within a permitted statutory exception), contradicting the report's implication that protected attributes were remediated.
3. **Other Proxy Features Present:** `OCCUPATION_TYPE_TE` (gain rank #5), `ORGANIZATION_TYPE_TE` (#9), `NAME_EDUCATION_TYPE_ORDINAL` (#10), `DAYS_BIRTH` (#12), `EMPLOYED_TO_AGE_RATIO` (#13), `AGE_YEARS` (#15), `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, and regional/housing indicators remain in the 181-feature set and require formal business-necessity justification and proxy/disparate-impact testing.
4. **Incomplete Artifact Persistence & Reporting:** `Random_Forest_Ablated_Step5` is saved in `models/step5/` but omitted from `step5_metrics.json` and `step5_model_comparison.csv`; raw OOF and validation prediction arrays were not saved.

---

## 6. Correction Recommendations

1. **Fix Report Templates & Regenerate Step 5 Markdown Reports (High Priority):**
   - Remove all hardcoded metrics from [`reports/step5_model_optimization_template.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_template.md) and [`reports/step5_fairness_audit_template.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit_template.md) and bind all numbers dynamically from actual CV, holdout, and fairness outputs.
   - Correct LightGBM/XGBoost winning hyperparameters, ablation deltas, Section 4 holdout metrics (`TP=3,548`, `TN=38,481`, `\$175.31M`), Gender AIR formula (`57.50% / 68.68% = 83.73%`), TPR/FPR gaps (`10.08 pp` / `9.94 pp`), `XNA` row (`N=2`), and `62+` age metrics (`N=4,810`, `84.66%` approval).
2. **Remediate Protected & Proxy Features Before Deployment (High Priority):**
   - Evaluate and strongly consider ablating **`NAME_FAMILY_STATUS_TE`** (marital status) to eliminate direct protected-attribute usage under ECOA / Regulation B.
   - Verify or enforce non-negative age treatment for `62+` applicants on `AGE_YEARS` / `DAYS_BIRTH` / `EMPLOYED_TO_AGE_RATIO` (e.g., via monotonic constraints, scorecard binning, or SHAP dependence verification across all splits) to substantiate `12 CFR § 1002.6(b)(2)` governance.
   - Document business-necessity justification and proxy testing for `OCCUPATION_TYPE_TE`, `ORGANIZATION_TYPE_TE`, `NAME_EDUCATION_TYPE_ORDINAL`, and regional variables.
3. **Persist Audit Trail Predictions & Complete Metrics Inventory (Medium Priority):**
   - On the next controlled re-run (if approved), save validation probability predictions, 246,008-row OOF probability predictions, and the OOF cost-sweep table to disk, and include `Random_Forest_Ablated_Step5` in `step5_metrics.json`.
4. **Revise Regulatory & Economic Disclaimers (Medium Priority):**
   - Replace claims of "full ECOA compliance" / "satisfying SR 11-7" with accurate governance language (e.g., *"reduces direct sex-based disparate treatment risk; formal ECOA/Reg B compliance requires legal review, proxy testing, and marital/age feature remediation"*).
   - Continue documenting `\$100,000` EAD, `60%` LGD, and `5%` NIM as illustrative baseline assumptions, and evaluate `XGBoost_Tuned_Step5` (`\$174.560M` validation loss, Gender AIR `84.44%`) alongside `LightGBM_Tuned_Step5` (`\$175.305M`, Gender AIR `83.73%`) in final champion selection.

---

## 7. Final Audit Verdict & Step 6 Recommendation

- **Audit Verdict:** **CONDITIONAL PASS**
  - **Passed:** Validation split isolation (`0` overlap, `61,503` rows), removal of `CODE_GENDER_M` (`181` features), exact numerical reproducibility (`0.00e+00` error) of `lightgbm_tuned.joblib`, `xgboost_tuned.joblib`, and `logistic_regression_ablated.joblib` against `step5_metrics.json` and `step5_model_comparison.csv`, exact expected-loss math, and leak-free OOF threshold code structure (`p* = 0.47`).
  - **Failed / Incomplete:** Narrative accuracy of `step5_model_optimization_report.md` and `step5_fairness_audit.md` (material hardcoded discrepancies), unpersisted OOF prediction arrays (preventing independent arithmetic verification of the OOF loss curve without retraining), unaddressed presence of `NAME_FAMILY_STATUS_TE` (marital status) and unconstrained age variables, and overstated legal/regulatory compliance claims.
- **Recommendation on Starting Step 6:** **DO NOT START STEP 6 YET.** Complete the mandatory report corrections and resolve the `NAME_FAMILY_STATUS_TE` / `62+` age governance review first so that Step 6 (policy rules, explainability/adverse-action codes, or deployment packaging) is built on accurate documentation and a fair-lending-vetted feature set.
