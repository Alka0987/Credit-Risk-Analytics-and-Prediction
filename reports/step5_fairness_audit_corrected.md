# Step 5: Fair Lending, Equal Opportunity & Demographic Parity Audit Report (Corrected)

**Model Audited:** `LightGBM_Tuned_Step5` ([`models/step5/lightgbm_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/lightgbm_tuned.joblib)) at calibrated cutoff `p* = 0.47` (`0.4699999999999999`)  
**Population Audited:** `61,503` Holdout Validation Borrowers (`4,965` defaults, `8.0728%`)  
**Original Report Timestamp:** 2026-11-29 23:13:18 | **Correction Date:** 2026-12-07  
**Governance Note:** Supersedes narrative discrepancies in [`reports/step5_fairness_audit.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_fairness_audit.md) (preserved unmodified).

---

## 1. Executive Summary & Verified Fairness Profile

Fairness metrics were recalculated directly from saved `LightGBM_Tuned_Step5` predictions on all `61,503` holdout validation records merged by `SK_ID_CURR` with raw demographic attributes from `application_train.csv`. Predictions `y_pred = 1` indicate declined / flagged high-risk applications; `approved = (y_pred == 0)` indicates approved applications.

### Verified Demographic Fairness Matrix (`61,503` Validation Borrowers)
| Dimension | Subgroup | Count | Share | Actual Default Rate | Selection (Approval) Rate | Default Recall (TPR) | Creditworthy Rejection (FPR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gender** | **Female (`F`, Reference)** | 40,561 | 65.95% | 6.99% (2,836) | **68.68%** (68.6768%) | **67.14%** | **28.63%** |
| **Gender** | **Male (`M`, Comparison)** | 20,940 | 34.05% | 10.17% (2,129) | **57.50%** (57.5024%) | **77.22%** | **38.57%** |
| **Gender** | **`XNA` (Not Specified)** | 2 | 0.003% | 0.00% (0) | **50.00%** (1 / 2) | N/A (0 defaults) | 50.00% (1 / 2) |
| **Age (3-Tier)** | **Young (`<35`)** | 16,760 | 27.25% | 10.70% (1,793) | **48.85%** | **82.71%** | **47.37%** |
| **Age (3-Tier)** | **Middle-Aged (`35–50`)** | 23,935 | 38.92% | 8.15% (1,951) | **64.70%** | **72.78%** | **31.97%** |
| **Age (3-Tier)** | **Senior (`50+`)** | 20,808 | 33.83% | 5.87% (1,221) | **77.97%** | **52.83%** | **20.11%** |
| **Age (ECOA 62+)** | **Non-Elderly (`<62`)** | 56,693 | 92.18% | 8.34% (4,729) | **63.19%** | **72.93%** | **33.52%** |
| **Age (ECOA 62+)** | **Elderly (`62+`)** | 4,810 | 7.82% | 4.91% (236) | **84.66%** | **41.95%** | **13.97%** |

*Gender total reconciliation:* $40{,}561 + 20{,}940 + 2 = 61{,}503$ (`100%` of validation set). *Age total reconciliation:* $16{,}760 + 23{,}935 + 20{,}808 = 61{,}503$, and $56{,}693 + 4{,}810 = 61{,}503$.

![Fairness Profile](figures/19_fairness_demographic_parity.png)

---

## 2. Gender Fairness & Adverse Impact Ratio (AIR)

- **Reference Group:** Female (`F`, `N = 40,561`, highest approval rate `68.6768%`).
- **Comparison Group:** Male (`M`, `N = 20,940`, approval rate `57.5024%`).
- **Adverse Impact Ratio (Four-Fifths Screening Metric):**
  $$\text{AIR}_{\text{Gender (Male vs Female)}} = \frac{57.5024\%}{68.6768\%} = \mathbf{0.837290} \quad (\mathbf{83.73\%})$$
- **Screening Result:** `83.73% >= 80.00%` (`3.73` percentage points above the 80% threshold). For comparison, Challenger `XGBoost_Tuned_Step5` at `p* = 0.47` yields `AIR = 58.61% / 69.40% = 84.44%`.
- **Error-Rate Disparities (Equal Opportunity & False Positive Gaps):**
  - **Default Recall (TPR):** Female `67.14%` vs Male `77.22%` — a **`10.08` percentage-point gap** (not `2.48` pp).
  - **Creditworthy Rejection Rate (FPR):** Female `28.63%` vs Male `38.57%` — a **`9.94` percentage-point gap**.
  - Male applicants experience both higher baseline default prevalence (`10.17%` vs `6.99%`) and higher model rejection/TPR rates.

---

## 3. Elderly (`62+`) & Marital Status Subgroup Analysis

### 3.1 Applicants Aged 62+ (Regulation B `12 CFR § 1002.6(b)(2)` Review)
- Using `age_years = -DAYS_BIRTH / 365.25`, `4,810` validation applicants (`7.82%`) are aged `62+` (`236` defaults, `4.91%` default rate). (Using `365.0` yields `4,847` applicants and `84.65%` approval.)
- Elderly (`62+`) applicants receive an **`84.66%` approval rate** (`4,072 / 4,810`) and **`13.97%` FPR**, compared with **`63.19%` approval** and **`33.52%` FPR** for non-elderly (`<62`). Within `62+`, ages `[62, 65)` (`N = 3,160`) have `81.36%` approval and `[65, 70)` (`N = 1,650`) have `90.97%` approval (`r = -0.2217` correlation between `AGE_YEARS` and predicted PD within `62+`).
- **Governance Limitation:** `DAYS_BIRTH` (LightGBM gain rank #12), `EMPLOYED_TO_AGE_RATIO` (#13), and `AGE_YEARS` (#15) remain active unconstrained tree features. Favorable `62+` group averages do not prove strict non-negative feature weighting for every elderly applicant across all splits under `12 CFR § 1002.6(b)(2)`.

### 3.2 Marital Status (`NAME_FAMILY_STATUS`) Subgroup Outcomes
Inspection of the `181`-feature model confirmed that **`NAME_FAMILY_STATUS_TE`** (target-encoded marital status) remains an active input (LightGBM gain rank #25):
- `Married` (`N = 39,279`): Default `7.66%`, Approval **`67.06%`**, TPR `69.50%`, FPR `29.90%`
- `Single / not married` (`N = 9,085`): Default `9.26%`, Approval **`57.02%`**, TPR `79.19%`, FPR `39.29%`
- `Civil marriage` (`N = 5,963`): Default `9.66%`, Approval **`55.21%`**, TPR `77.78%`, FPR `41.27%`
- `Separated` (`N = 3,930`): Default `9.03%`, Approval **`65.80%`**, TPR `67.89%`, FPR `30.85%`
- `Widow` (`N = 3,246`, `94.2%` Female, mean age `57.5`): Default `5.64%`, Approval **`76.99%`**, TPR `55.19%`, FPR `21.09%`

---

## 4. Regulatory & Governance Limitations

> [!IMPORTANT]
> **Compliance Disclaimer:** Removing `CODE_GENDER_M` and observing `AIR = 83.73% >= 80%` **does not establish legal or regulatory compliance** under ECOA (`15 U.S.C. § 1691`), Regulation B (`12 CFR Part 1002`), or Fair Housing / interagency fair-lending standards.

1. **Direct Protected-Attribute Risk (`NAME_FAMILY_STATUS_TE`):** Marital status target encoding remains in the Step 5 model and correlates with age (`r = -0.2321`) and sex composition (`Widow` `94.2%` Female). See Step 5.1 governance remediation.
2. **Proxy Variables:** `OCCUPATION_TYPE_TE` (rank #5), `ORGANIZATION_TYPE_TE` (#9), `NAME_EDUCATION_TYPE_ORDINAL` (#10), and regional/housing indicators require ongoing disparate-impact and business-necessity review.
3. **Age Rule Verification:** Unconstrained GBDTs using `DAYS_BIRTH` / `AGE_YEARS` require explicit monotonicity or ablation review (evaluated in Step 5.1).
