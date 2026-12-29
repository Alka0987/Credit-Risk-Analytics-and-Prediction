# Step 5: Model Optimization, Fair Lending Remediation & Threshold Calibration Report (Corrected)

**Project:** Credit Risk Analytics & Prediction  
**Source of Truth:** [`models/step5/step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json), [`models/step5/best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json), [`reports/step5_cross_validation_results.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_cross_validation_results.csv), [`reports/step5_model_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_comparison.csv), saved `.joblib` models, and [`reports/step5_final_independent_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_final_independent_audit.md)  
**Original Report Timestamp:** 2026-11-29 23:13:18 | **Correction Date:** 2026-12-07  
**Governance Note:** Supersedes narrative discrepancies in [`reports/step5_model_optimization_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_optimization_report.md) (preserved unmodified).

---

## 1. Executive Summary & Verified Model Benchmark

Step 5 removed the direct sex attribute `CODE_GENDER_M` (reducing features from 182 to 181), tuned LightGBM and XGBoost via Stratified 5-Fold Cross-Validation strictly on the `246,008`-row training split, calibrated decision cutoffs on out-of-fold (OOF) training predictions, and evaluated final models on the disjoint `61,503`-row holdout validation set (`4,965` defaults, `8.0728%` default rate).

### Verified Holdout Validation Performance Matrix (`61,503` Records)
| Model Architecture | Stage / Features | ROC-AUC | PR-AUC | Gini | Cutoff | TN | FP | FN | TP | Default Recall | Default Precision | F1 | Expected Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Step 4)** | Step 4 Original (182 feat, incl. Gender) | **0.7690** | **0.2591** | **0.5380** | 0.50 | 40,793 | 15,745 | 1,590 | 3,375 | 67.98% | 17.65% | 28.03% | **\$174.13M** (\$174,125,000) |
| **LightGBM (Ablated Baseline)** | Step 5 Baseline (181 feat, no Gender) | **0.7672** | **0.2557** | **0.5344** | 0.50 | — | — | — | — | 67.61% | 17.54% | — | **\$176.34M** (\$176,335,000) |
| **LightGBM (Tuned Step 5)** | Step 5 Champion (181 feat, no Gender) | **0.7674** | **0.2566** | **0.5348** | **0.47** | **38,481** | **18,057** | **1,417** | **3,548** | **71.46%** | **16.42%** | **26.71%** | **\$175.31M** (\$175,305,000) |
| **XGBoost (Tuned Step 5)** | Step 5 Challenger (181 feat, no Gender) | **0.7667** | **0.2554** | **0.5334** | **0.47** | **38,978** | **17,560** | **1,446** | **3,519** | **70.88%** | **16.69%** | **27.02%** | **\$174.56M** (\$174,560,000) |
| **Logistic Regression (Ablated)** | Step 5 Baseline (181 feat, no Gender) | **0.7492** | **0.2325** | **0.4985** | 0.50 | 39,028 | 17,510 | 1,584 | 3,381 | 68.10% | 16.18% | 26.15% | **\$182.59M** (\$182,590,000) |
| **Random Forest (Ablated)** | Step 5 Baseline (181 feat, no Gender) | **0.7462** | **0.2252** | **0.4925** | 0.50 | 43,458 | 13,080 | 2,053 | 2,912 | 58.65% | 18.21% | 27.79% | **\$188.58M** (\$188,580,000) |

> **Verified Summary & Governance Clarification:** Removing `CODE_GENDER_M` reduced LightGBM ROC-AUC from `0.7690` to `0.7672` (`-0.0018`) before tuning and `0.7674` (`-0.0016` vs Step 4) and PR-AUC `0.2566` (`-0.0024` vs Step 4) after tuning. Removing `CODE_GENDER_M` eliminates direct use of that binary gender feature, **but does not by itself establish full ECOA or fair-lending compliance** (see [`reports/step5_fairness_audit_corrected.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit_corrected.md) and Step 5.1 feature governance).

---

## 2. Phase 1: Fair Lending Feature Ablation (`CODE_GENDER_M` Removed)

![Feature Ablation](figures/16_feature_ablation_comparison.png)

1. **Ablation Methodology:** `CODE_GENDER_M` was dropped from the `182`-feature matrix, leaving `181` features.
2. **Verified Empirical Discrimination Impact (Step 4 -> Step 5 Ablated Baseline):**
   - **Logistic Regression:** ROC-AUC `0.7510` -> `0.7492` (**`Delta = -0.0018`**; verified via [`logistic_regression_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/logistic_regression_ablated.joblib))
   - **Random Forest:** ROC-AUC `0.7480` -> `0.7462` (**`Delta = -0.0018`**; verified via [`random_forest_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/random_forest_ablated.joblib))
   - **XGBoost (Ablated Baseline):** Step 4 `0.7683` -> **`Delta = -0.0015`** (observed directly from [`16_feature_ablation_comparison.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/16_feature_ablation_comparison.png); un-tuned ablated XGBoost `.joblib` was not separately serialized)
   - **LightGBM (Ablated Baseline):** ROC-AUC `0.7690` -> `0.7672` (**`Delta = -0.0018`**; verified via [`step5_model_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_comparison.csv) and chart)

---

## 3. Phase 2: Stratified 5-Fold Cross-Validation Tuning (Training Set Only)

![Cross Validation Tuning](figures/17_cv_hyperparameter_tuning.png)

| Candidate Architecture | Model Family | Mean CV ROC-AUC | CV ROC Std | Mean CV PR-AUC | CV Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LGBM_Candidate_1_ConservativeReg`** (Selected) | LightGBM | **0.7628** | +/- 0.0013 | **0.2465** | 58.4s |
| `LGBM_Candidate_2_DeepInteractions` | LightGBM | **0.7622** | +/- 0.0018 | **0.2460** | 65.5s |
| `LGBM_Candidate_3_FineGrained` | LightGBM | **0.7623** | +/- 0.0014 | **0.2462** | 81.5s |
| `XGB_Candidate_1_Regularized` | XGBoost | **0.7607** | +/- 0.0013 | **0.2442** | 58.0s |
| `XGB_Candidate_2_ShallowRobust` | XGBoost | **0.7612** | +/- 0.0016 | **0.2438** | 55.6s |
| **`XGB_Candidate_3_BalancedDepth6`** (Selected) | XGBoost | **0.7613** | +/- 0.0016 | **0.2446** | 66.5s |

### Verified Winning Hyperparameters ([`best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json))
- **Winning LightGBM (`LGBM_Candidate_1_ConservativeReg`):** `n_estimators=450`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.03`, `colsample_bytree=0.70`, `subsample=0.80`, `min_child_samples=50`, `reg_alpha=1.0`, `reg_lambda=5.0`, `scale_pos_weight=11.3871`, `random_state=42`. Mean CV ROC-AUC = `0.7628 +/- 0.0013`.
- **Winning XGBoost (`XGB_Candidate_3_BalancedDepth6`):** `n_estimators=350`, `max_depth=6`, `learning_rate=0.03`, `colsample_bytree=0.75`, `subsample=0.80`, `min_child_weight=8`, `reg_alpha=1.5`, `reg_lambda=5.0`, `scale_pos_weight=11.3871`, `eval_metric="auc"`, `random_state=42`. Mean CV ROC-AUC = `0.7613 +/- 0.0016`.

---

## 4. Phase 3 & 4: Threshold Calibration & Verified Holdout Results

![Threshold Calibration](figures/18_oof_threshold_calibration.png)

- **Illustrative Loss Parameters:** $\text{Cost}_{\text{FN}} = \$60{,}000$ (`EAD \$100k x 60% LGD`), $\text{Cost}_{\text{FP}} = \$5{,}000$ (`EAD \$100k x 5% NIM`), asymmetry ratio `12:1`.
- **OOF Calibration Provenance:** [`scripts/step5_optimization.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step5_optimization.py) derived `p* = 0.47` (`0.4699999999999999`) for both LightGBM and XGBoost on `246,008` training OOF predictions without validation labels. *Audit transparency note:* raw Step 5 OOF prediction arrays were not persisted to disk, so the OOF curve could not be arithmetically recomputed without retraining.
- **Verified Holdout Validation Results (`61,503` records at `p* = 0.47`):**
  - **Tuned LightGBM (`lightgbm_tuned.joblib`):** `TP = 3,548` (`71.46%` Default Recall), `TN = 38,481`, `FP = 18,057`, `FN = 1,417`, Precision `16.42%`, F1 `26.71%`, Expected Loss = **`\$175,305,000` (`\$175.31M`)**. (At `0.50`: `TP = 3,349`, `TN = 40,663`, Expected Loss = `\$176.34M`.)
  - **Tuned XGBoost (`xgboost_tuned.joblib`):** `TP = 3,519` (`70.88%` Default Recall), `TN = 38,978`, `FP = 17,560`, `FN = 1,446`, Precision `16.69%`, F1 `27.02%`, Expected Loss = **`\$174,560,000` (`\$174.56M`)** — `\$745,000` lower validation expected loss than Tuned LightGBM.

---

## 5. Saved Step 5 Artifacts

1. [`models/step5/lightgbm_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/lightgbm_tuned.joblib)
2. [`models/step5/xgboost_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/xgboost_tuned.joblib)
3. [`models/step5/logistic_regression_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/logistic_regression_ablated.joblib)
4. [`models/step5/random_forest_ablated.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/random_forest_ablated.joblib) (note: omitted from `step5_metrics.json`)
5. [`models/step5/scaler_step5.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/scaler_step5.joblib)
6. [`models/step5/best_hyperparameters.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/best_hyperparameters.json)
7. [`models/step5/step5_metrics.json`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/step5_metrics.json)
8. [`reports/step5_model_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_model_comparison.csv)
9. [`reports/step5_cross_validation_results.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_cross_validation_results.csv)
