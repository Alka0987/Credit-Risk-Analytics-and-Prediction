# Step 5.1: Fair Lending Feature Governance Report

**Project:** Credit Risk Analytics & Prediction  
**Date:** 2026-12-07  
**Features Evaluated:** `NAME_FAMILY_STATUS_TE`, `AGE_YEARS`, `DAYS_BIRTH` (and derived `EMPLOYED_TO_AGE_RATIO`)  
**Baseline Model Inspected:** `LightGBM_Tuned_Step5` ([`models/step5/lightgbm_tuned.joblib`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/models/step5/lightgbm_tuned.joblib))  
**Controlled Experiments:** [`scripts/step5_1_remediation.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/scripts/step5_1_remediation.py) & [`reports/step5_1_candidate_comparison.csv`](file:///c:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20&%20Prediction/reports/step5_1_candidate_comparison.csv)

---

## 1. Feature Importance & Protected-Attribute Correlation Profile

From `LightGBM_Tuned_Step5` (`181` features) and `XGBoost_Tuned_Step5` on the `61,503`-row validation set:

| Feature | LGBM Gain (Rank / 181) | LGBM Splits | XGB Gain Rank | Corr w/ `CODE_GENDER_M` | Corr w/ `AGE_YEARS` | Corr w/ `TARGET` | Preprocessing Origin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DAYS_BIRTH` | 37,365.93 (**#12**) | 401 | #31 | `+0.1484` | `-1.0000` | `+0.0733` | Raw negative days since birth |
| `EMPLOYED_TO_AGE_RATIO` | 35,180.54 (**#13**) | 321 | #32 | `-0.0555` | `+0.0284` | `-0.0581` | `EMPLOYED_YEARS / AGE_YEARS` |
| `AGE_YEARS` | 29,955.47 (**#15**) | 313 | #21 | `-0.1484` | `+1.0000` | `-0.0733` | `-DAYS_BIRTH / 365.25` (exact linear duplicate) |
| `NAME_FAMILY_STATUS_TE` | 15,686.94 (**#25**) | 200 | #38 | `+0.0393` | `-0.2321` | `+0.0333` | 5-fold OOF Bayesian target encoding of `NAME_FAMILY_STATUS` |

*(For reference, related features in the 181-feature matrix include `EMPLOYED_YEARS` rank #16, `DAYS_EMPLOYED` rank #21, `CNT_FAM_MEMBERS` rank #53, and `CNT_CHILDREN` rank #87.)*

---

## 2. Governance Analysis: `NAME_FAMILY_STATUS_TE` (Marital Status)

### 2.1 Regulatory & Fairness Concerns
- **Direct Protected-Class Encoding:** Under the Equal Credit Opportunity Act (ECOA, `15 U.S.C. § 1691`) and CFPB Regulation B (`12 CFR § 1002.5` / `§ 1002.6(b)(8)`), creditors are generally prohibited from considering marital status when evaluating creditworthiness, except in narrowly defined statutory contexts (e.g., determining spousal property rights or obligations on joint/secured credit).
- **Why Target Encoding Does Not Cure Disparate Treatment:** Converting `NAME_FAMILY_STATUS` into a smoothed OOF default rate (`NAME_FAMILY_STATUS_TE`) maps each marital category directly to a numeric score (`Widow = 0.0587`, `Married = 0.0753`, `Separated = 0.0799`, `Single / not married = 0.0994`, `Civil marriage = 0.1002`). It remains a direct function of marital status.
- **Proxy Risk for Age & Gender:** `NAME_FAMILY_STATUS_TE` exhibits a moderate correlation with age (`r = -0.2321`). In the validation cohort, `Widow` (`N = 3,246`) is **`94.2%` Female** with mean age `57.5`, while `Separated` (`N = 3,930`) is **`77.5%` Female**.

### 2.2 Observed Subgroup Outcomes (Candidate A vs. Candidate B)
In Candidate A (`LightGBM_Tuned_Step5`, `p* = 0.47`):
- `Civil marriage` (`N = 5,963`, default `9.66%`): Approval **`55.21%`**, TPR `77.78%`, FPR `41.27%`
- `Single / not married` (`N = 9,085`, default `9.26%`): Approval **`57.02%`**, TPR `79.19%`, FPR `39.29%`
- `Separated` (`N = 3,930`, default `9.03%`): Approval **`65.80%`**, TPR `67.89%`, FPR `30.85%`
- `Married` (`N = 39,279`, default `7.66%`): Approval **`67.06%`**, TPR `69.50%`, FPR `29.90%`
- `Widow` (`N = 3,246`, default `5.64%`): Approval **`76.99%`**, TPR `55.19%`, FPR `21.09%`
- **Approval Spread (`Max - Min`):** `21.78 percentage points` (`Min/Max AIR = 71.71% < 80%`).

When `NAME_FAMILY_STATUS_TE` is removed (**Candidate B**, `180` features):
- Validation ROC-AUC **improves** from `0.7674` to **`0.7681`** (`+0.0007`), expected loss changes negligibly (`\$175.305M -> \$175.405M`, `+0.057%`), Gender AIR improves (`83.73% -> 83.99%`), and marital-status approval spread drops from **`21.78 pp` to `16.09 pp`** (`Min/Max AIR` rises from `71.71%` to `78.39%`).

### 2.3 Governance Decision: `NAME_FAMILY_STATUS_TE`
- **Decision: REMOVE (`Drop NAME_FAMILY_STATUS_TE`).** Retaining direct marital-status encoding provides zero net validation ROC-AUC value (`Candidate B` outperforms `Candidate A` in Val ROC-AUC) while creating unnecessary ECOA/Reg B disparate-treatment and proxy-risk exposure.

---

## 3. Governance Analysis: Age-Related Features (`AGE_YEARS`, `DAYS_BIRTH`, `EMPLOYED_TO_AGE_RATIO`)

### 3.1 Applicable Legal Requirements (`12 CFR § 1002.6(b)(2)`)
- Under ECOA / Regulation B `12 CFR § 1002.6(b)(2)`, a creditor **may** consider age in an *empirically derived, demonstrably and statistically sound, credit scoring system*, **provided that the age of an elderly applicant (`62` years or older) is not assigned a negative factor or value** (i.e., elderly applicants must receive a score on the age variable at least as favorable as any non-elderly class).
- Age may **not** be used in a judgmental system except to favor an elderly applicant, and even in a credit scoring system, any negative age weight for `62+` is prohibited.

### 3.2 Feature Redundancy, Importance & Group Performance
1. **Redundancy:** `AGE_YEARS` and `DAYS_BIRTH` are exact linear duplicates (`AGE_YEARS = -DAYS_BIRTH / 365.25`, `r = -1.0000`), yet both sit in the top 15 by LightGBM gain (`#12` and `#15`). Additionally, `EMPLOYED_TO_AGE_RATIO` (`#13`) embeds `AGE_YEARS` in its denominator.
2. **Age Cohort Outcomes in Candidate A (`p* = 0.47`):**
   - `[20, 35)` (`N = 16,760`): Default `10.70%`, Approval `48.85%`, TPR `82.71%`, FPR `47.37%`
   - `[35, 50)` (`N = 23,935`): Default `8.15%`, Approval `64.70%`, TPR `72.78%`, FPR `31.97%`
   - `[50, 62)` (`N = 15,998`): Default `6.16%`, Approval `75.97%`, TPR `55.43%`, FPR `21.97%`
   - **`62+` (`N = 4,810`)**: Default `4.91%`, Approval **`84.66%`**, TPR `41.95%`, FPR **`13.97%`**
   - Within `62+`: `[62, 65)` (`N = 3,160`) has `81.36%` approval and `[65, 70)` (`N = 1,650`) has `90.97%` approval (`r = -0.2217` between `AGE_YEARS` and predicted PD).
3. **Controlled Removal Effect (Candidate C vs. Candidate B):**
   - Removing `AGE_YEARS`, `DAYS_BIRTH`, and `EMPLOYED_TO_AGE_RATIO` alongside `NAME_FAMILY_STATUS_TE` reduces CV ROC-AUC (`0.7625 -> 0.7604`), Val ROC-AUC (`0.7681 -> 0.7660`), shifts the OOF threshold from `0.47` to `0.46` (`OOF loss \$705.00M -> \$708.79M`), lowers Gender AIR (`83.99% -> 83.38%`), and increases elderly (`62+`) creditworthy rejection rate (`FPR 14.21% -> 15.41%`, approval `84.43% -> 83.24%`).

### 3.3 Governance Decision: Age-Related Features
- **Decision: CONDITIONAL RETENTION OF A SINGLE CONSTRAINED AGE REPRESENTATION OR ADOPTION OF CANDIDATE C PENDING COMPLIANCE SIGN-OFF.**
  - **Path 1 (Recommended for Step 6 Engineering & Validation if Legal Permits Empirical Scoring):** Proceed with **Candidate B** (without `NAME_FAMILY_STATUS_TE`) for Step 6 policy/explainability design, and before any production deployment: (i) drop redundant `DAYS_BIRTH` (keep only `AGE_YEARS` / `EMPLOYED_TO_AGE_RATIO`), and (ii) enforce/verify **non-negative elderly (`62+`) age treatment** via LightGBM `monotone_constraints` (`-1` on `AGE_YEARS` so higher age cannot increase predicted PD) and SHAP local-effect checks across all `62+` records.
  - **Path 2 (Conservative Zero-Age Fallback):** If Compliance prefers avoiding age features altogether rather than proving `12 CFR § 1002.6(b)(2)` empirical-system compliance for GBDTs, adopt **Candidate C** (`177` features, `models/step5_1/lightgbm_candidate_c_no_marital_no_age.joblib`), which achieves nearly identical validation expected loss (`\$175.340M` vs `\$175.405M`).

---

## 4. Limitations of This Governance Analysis

1. **Remaining Proxy Variables Not Tested in Ablation:** `OCCUPATION_TYPE_TE` (#5), `ORGANIZATION_TYPE_TE` (#9), `NAME_EDUCATION_TYPE_ORDINAL` (#10), `OWN_CAR_AGE` (#17), `CNT_FAM_MEMBERS` (#53), `CNT_CHILDREN` (#87), and regional/housing indicators remain in all candidates and still correlate with demographic attributes (`Gender AIR` remains `83.38%`–`83.99%` and Gender TPR/FPR gaps remain `~9.7–10.0 pp`).
2. **Unconstrained Tree Splits on Age in Candidate B:** Candidate B was trained with identical Step 5 hyperparameters without `monotone_constraints` on `AGE_YEARS`/`DAYS_BIRTH`. Group averages favor `62+`, **but individual leaf/interaction splits were not formally constrained**.
3. **No Race/Ethnicity Labels in Dataset:** Home Credit data does not contain race, ethnicity, or national origin labels; therefore, BISG/proxy disparate impact testing across those ECOA protected classes could not be performed.
4. **Illustrative Economic Assumptions:** Cost sensitivity (`\$60,000` FN / `\$5,000` FP) uses fixed illustrative assumptions rather than heterogeneous loan-level `EAD`/`LGD`/`NIM`.
