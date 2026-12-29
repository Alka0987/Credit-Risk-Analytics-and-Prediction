# Step 5: Cost-Sensitive Threshold Calibration & Economic Loss Analysis (Corrected)

**Models Evaluated:** `LightGBM_Tuned_Step5` ([`models/step5/lightgbm_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/lightgbm_tuned.joblib)) and `XGBoost_Tuned_Step5` ([`models/step5/xgboost_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/xgboost_tuned.joblib))  
**Original Report Timestamp:** 2026-11-29 23:13:18 | **Correction Date:** 2026-12-07  
**Governance Note:** Supersedes [`reports/step5_threshold_analysis.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_threshold_analysis.md) (preserved unmodified).

---

## 1. Methodology & Provenance of Threshold `0.47`

In [`scripts/step5_optimization.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step5_optimization.py), decision thresholds were swept across a `91`-point grid (`0.05` to `0.95` in `0.01` steps) strictly on `246,008` training out-of-fold (OOF) probability predictions using **illustrative baseline underwriting loss assumptions**:

- **Cost of a False Negative ($\text{Cost}_{\text{FN}}$):** `\$60,000` (illustrative `\$100,000` EAD $\times$ `60%` LGD)
- **Cost of a False Positive ($\text{Cost}_{\text{FP}}$):** `\$5,000` (illustrative `\$100,000` EAD $\times$ `5%` forfeited NIM)
- **Loss Equation:** $\text{Expected Loss} = (\text{FN} \times \$60{,}000) + (\text{FP} \times \$5{,}000)$ (`12:1` cost ratio)

### Verification Status of OOF Calibration
- **Verified by Code Inspection & Validation Divergence:** `step5_optimization.py` passes `(y_train, best_lgb_oof_probs)` and `(y_train, best_xgb_oof_probs)` to `compute_cost_curve` with zero access to `X_val` or `y_val`. Chart [`18_oof_threshold_calibration.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/figures/18_oof_threshold_calibration.png) shows training OOF losses (~`\$705M` on `246,008` rows) minimizing at `p* = 0.47`. Diagnostic evaluation on validation confirms validation loss actually minimizes at `0.46` (`\$175.085M`) for LightGBM and `0.45` (`\$174.300M`) for XGBoost—confirming `0.47` was not selected using validation labels.
- **Unverified / Audit Limitation:** Because Step 5 did not persist the raw `246,008`-row OOF prediction arrays to disk, the original Step 5 OOF loss curve **cannot be arithmetically recomputed** without retraining 5-fold CV. (Step 5.1 remedies this by saving OOF arrays for all new candidates.)

---

## 2. Verified Holdout Validation Economic Matrix (`61,503` Records)

| Model | Cutoff | TN | FP | FN | TP | Precision | Recall | F1 | Expected Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM_Tuned_Step5** | **0.47** (`p*`) | 38,481 | 18,057 | 1,417 | 3,548 | 16.42% | 71.46% | 26.71% | **\$175,305,000 (\$175.31M)** |
| **LightGBM_Tuned_Step5** | 0.50 (Baseline) | 40,663 | 15,875 | 1,616 | 3,349 | 17.42% | 67.45% | 27.69% | \$176,335,000 (\$176.34M) |
| **XGBoost_Tuned_Step5** | **0.47** (`p*`) | 38,978 | 17,560 | 1,446 | 3,519 | 16.69% | 70.88% | 27.02% | **\$174,560,000 (\$174.56M)** |
| **XGBoost_Tuned_Step5** | 0.50 (Baseline) | 41,125 | 15,413 | 1,666 | 3,299 | 17.63% | 66.45% | 27.87% | \$177,025,000 (\$177.03M) |

- **Threshold Gain vs `0.50`:** Applying `p* = 0.47` reduces holdout expected loss by **`\$1,030,000`** (`\$176.335M -> \$175.305M`) for LightGBM and **`\$2,465,000`** (`\$177.025M -> \$174.560M`) for XGBoost.
- **Model Comparison:** Challenger `XGBoost_Tuned_Step5` achieves **`\$745,000` lower holdout expected loss** (`\$174.560M` vs `\$175.305M`) than LightGBM at `p* = 0.47`.

---

## 3. Governance & Modeling Limitations

- **Illustrative Parameters Only:** Fixed `\$100k` EAD, `60%` LGD, and `5%` NIM are portfolio-level benchmark proxies; production policy requires loan-level `AMT_CREDIT` exposure, collateral-adjusted LGD, and risk-adjusted NIM sensitivity.
- **Model Risk Governance:** Separating threshold calibration from holdout validation aligns with SR 11-7 validation hygiene, **but full SR 11-7 soundness requires persisted OOF predictions, accurate documentation, ongoing calibration/PSI monitoring, and resolution of protected-attribute governance findings.**
