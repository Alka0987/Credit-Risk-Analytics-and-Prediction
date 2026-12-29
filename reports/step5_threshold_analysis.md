# Step 5: Cost-Sensitive Threshold Calibration & Economic Loss Analysis

**Author:** Senior Data Scientist & Banking / FinTech Project Lead  
**Execution Timestamp:** 2026-11-29 23:13:18  

---

## 1. Methodology: Zero-Leakage Out-of-Fold Threshold Selection

In accordance with Federal Reserve SR 11-7 validation discipline, decision thresholds were calibrated **strictly on 246,008 out-of-fold training probability predictions**, completely insulating the holdout validation set from in-sample threshold selection bias.

### Illustrative Underwriting Loss Assumptions
- **Cost of a False Negative ($C_{	ext{FN}}$):** $\$60,000$ (Approving an applicant who defaults: $\$100	ext{k} 	imes 60\%$ LGD).
- **Cost of a False Positive ($C_{	ext{FP}}$):** $\$5,000$ (Declining a creditworthy applicant: $\$100	ext{k} 	imes 5\%$ NIM).
- **Loss Asymmetry Ratio:** $12 : 1$ ($C_{	ext{FN}} / C_{	ext{FP}} = 12.0$).

---

## 2. Threshold Calibration Curves & Loss Minimization

![Threshold Calibration](figures/18_oof_threshold_calibration.png)

- **LightGBM Champion Cutoff:** $p^* = 0.47$ (Minimizes out-of-fold training loss).
- **XGBoost Challenger Cutoff:** $p^* = 0.47$.

---

## 3. Holdout Validation Economic Impact Matrix

Applying the OOF-calibrated cutoffs to the untouched 61,503 validation applicants yielded:
- **Tuned LightGBM ($p^* = 0.47$):** Total Expected Loss = **\$175.31 Million**.
- **Tuned XGBoost ($p^* = 0.47$):** Total Expected Loss = **\$174.56 Million**.

### Governance Summary
Calibrating thresholds on OOF training predictions achieves the exact same operational efficiency without overfitting to validation data, satisfying SR 11-7 model risk management standards.
