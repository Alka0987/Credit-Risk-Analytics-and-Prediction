# Step 6: Internal Credit Risk Score Methodology Report

**Project:** Credit Risk Analytics & Prediction  
**Date:** 2026-12-07  
**Preferred Scorecard Model:** Candidate B ([`lightgbm_candidate_b_no_marital.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5_1/lightgbm_candidate_b_no_marital.joblib), `180` features) + OOF Platt-Logit Calibrator ([`candidate_b_platt_calibrator.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step6/candidate_b_platt_calibrator.joblib))  
**Fallback Model:** Candidate C ([`lightgbm_candidate_c_no_marital_no_age.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5_1/lightgbm_candidate_c_no_marital_no_age.joblib), `177` features) + OOF Platt-Logit Calibrator  
**Retired Model Exclusion:** Original Step 5 Candidate A (`lightgbm_tuned.joblib`) is retired and excluded.

---

## 1. Pre-Development Model & Calibration Verification

Before constructing any risk score, both approved candidates passed verification in [`scripts/step6/step6_verify_and_calibrate.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step6/step6_verify_and_calibrate.py):
- **Feature Schema & Order:** Candidate B matches `180` features (`NAME_FAMILY_STATUS_TE` and `CODE_GENDER_M` excluded); Candidate C matches `177` features (`NAME_FAMILY_STATUS_TE`, `CODE_GENDER_M`, `AGE_YEARS`, `DAYS_BIRTH`, and `EMPLOYED_TO_AGE_RATIO` excluded).
- **Zero Validation Leakage:** `SK_ID_CURR` overlap between `246,008` training rows and `61,503` validation rows is `0`. Inference matches saved Step 5.1 validation predictions with `0.00e+00` maximum difference.

### Why Raw Model Probabilities Could Not Be Used Directly
Both models were trained with `scale_pos_weight = 11.3871` to address class imbalance (`8.07%` default rate). Consequently, raw `predict_proba` outputs are **severely miscalibrated upward** relative to true default probabilities:
- **Candidate B Raw:** Mean predicted probability = **`0.3990`** vs observed validation default rate `0.0807`, `Brier = 0.18762`, `ECE = 0.31830`.
- **Candidate C Raw:** Mean predicted probability = **`0.3994`**, `Brier = 0.18812`, `ECE = 0.31863`.

### Leakage-Free OOF Platt-Logit Calibration
Fitting Platt scaling in log-odds space strictly on `246,008` Training OOF predictions (`y_train` vs `logit(oof_prob)`) eliminates the prior-odds distortion while preserving exact ROC-AUC rank order:
$$\text{logit}(\text{PD}_{\text{cal}}) = a + b \cdot \ln\left(\frac{p_{\text{raw}}}{1 - p_{\text{raw}}}\right), \quad a = -2.3396, \; b = 1.0180 \; (\text{Candidate B})$$
- **Candidate B Platt-Logit Validation Performance:** Mean calibrated PD = **`0.0818`** (vs `0.0807` observed), **`Brier = 0.06723`** (`-64.2%` vs raw), **`ECE = 0.00284`** (`< 0.3%` across 10 quantile bins), `ROC-AUC = 0.7681` preserved.
- **Candidate C Platt-Logit Validation Performance:** Mean calibrated PD = **`0.0815`**, **`Brier = 0.06732`**, **`ECE = 0.00267`**, `ROC-AUC = 0.7660` preserved (`a = -2.3424`, `b = 1.0107`).

Because OOF Platt-Logit calibration achieves `ECE < 0.003` and smooth monotonic log-odds, a **Base Score + Points-to-Double-Odds (PDO)** transformation is empirically supported on the **calibrated PD** (not on raw probabilities).

---

## 2. Internal Credit Risk Score Formulation (PDO Mapping)

### Score Parameters
- **Base Score:** `600` points at **Base Good:Bad Odds = `19 : 1`** (corresponding to **Calibrated PD = `5.00%`**).
- **Points to Double Odds (PDO):** `40` points (every `+40` score points doubles the Good:Bad odds $(1 - \text{PD})/\text{PD}$, i.e., cuts default odds roughly in half).
- **Display Bounds:** Clipped to `[300, 900]` and rounded to nearest integer.

$$\text{Factor} = \frac{\text{PDO}}{\ln(2)} = \frac{40}{\ln(2)} \approx 57.707802$$
$$\text{Offset} = 600 - \text{Factor} \cdot \ln(19) \approx 430.082397$$
$$\text{Internal Risk Score} = \text{clip}\left(\text{round}\left(430.0824 + 57.7078 \cdot \ln\left(\frac{1 - \text{PD}_{\text{cal}}}{\text{PD}_{\text{cal}}}\right)\right),\ 300,\ 900\right)$$

### Score-to-PD Reference Table
| Internal Risk Score | Good : Bad Odds | Calibrated PD | Interpretation |
| :---: | :---: | :---: | :--- |
| `720` | `152 : 1` | `0.65%` | Very strong internal repayment profile |
| `680` | `76 : 1` | `1.30%` | Low internal default risk |
| `640` | `38 : 1` | `2.56%` | Below-average default risk |
| **`600` (Anchor)** | **`19 : 1`** | **`5.00%`** | **Scorecard Base Anchor** |
| **`573`** | **`12 : 1`** | **`7.69%`** | **Illustrative 12:1 Bayes cost break-even** |
| `557` | `9 : 1` | `10.00%` | Above portfolio `8.07%` average |
| `510` | `4 : 1` | `20.00%` | High / Very High default risk boundary |
| `467` | `1.9 : 1` | `34.48%` | Severe default risk |

On the `61,503` validation applicants (Candidate B), actual scores span **`405` to `811`** (unclipped `405.4` to `810.7`), with mean **`594.11`** and median **`597.0`**. Higher scores strictly correspond to higher Good:Bad odds and lower calibrated default probability.

---

## 3. Distinction from FICO and Bureau Credit Scores

> [!IMPORTANT]
> **Non-Bureau Score Disclosure:** This score is a **proprietary, experimental internal model risk score** derived from Home Credit application and historical credit variables. It is **NOT** a FICO® Score, VantageScore®, or any regulated external credit bureau score, and must **not** be represented to applicants, regulators, or external parties as a bureau-approved or regulatory-certified credit score.

- **Bureau Scores:** Standardized externally by credit reporting agencies (e.g., `300–850` FICO scale) using broad multi-lender bureau trade-line histories.
- **This Internal Score:** Maps this project's specific LightGBM + OOF Platt-Logit calibrated PD (`0.25%`–`62%` range in validation) onto a `300–900` PDO scale strictly for internal portfolio ranking, segmentation, and illustrative decision-policy design.
