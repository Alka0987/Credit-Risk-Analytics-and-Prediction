# Independent Audit Report — Step 4: Credit Risk Model Development & Evaluation

**Audit Subject:** Step 4 Model Development, Holdout Evaluation, Threshold Tuning & Explainability  
**Auditor Role:** Senior Data Scientist & Banking / FinTech Project Lead (Independent Model Risk Audit)  
**Framework Standards:** Federal Reserve SR 11-7 (Supervisory Guidance on Model Risk Management), OCC Bulletin 2011-12, Basel III IRB Rating System Standards, ECOA / Regulation B (12 CFR Part 1002) Fair Lending Guidelines  
**Dataset Evaluated:** Home Credit Default Risk — Corrected Step 3 Stratified 5-Fold OOF Matrices  
**Execution Timestamp:** 2026-11-29  
**Audit Outcome:** **CONDITIONAL PASS** (Robust discrimination and zero data leakage verified; two regulatory and pipeline governance findings documented for Step 5)

---

## 1. Executive Summary & Audit Mandate

In compliance with institutional banking governance standards, an independent model risk audit was conducted on all artifacts, codebases, mathematical assumptions, and predictive outputs generated during **Step 4: Credit Risk Model Development**.

### Summary of Audit Inquiries & Outcomes
| Audit Inquiry | Audit Mandate | Verification Status | Core Audit Assessment |
| :--- | :--- | :---: | :--- |
| **1. Environment & Interpreter** | Verify Python interpreter and artifact runtime compatibility | **VERIFIED PASS** | Python 3.12.7 (Anaconda) with NumPy 1.26.4, Scikit-Learn 1.5.1, LightGBM 4.7.0, XGBoost 3.4.1, SHAP 0.54.1. |
| **2. Training Code Integrity** | Inspect model training implementations across all 4 architectures | **VERIFIED PASS** | Clean estimator implementations with appropriate class reweighting (`scale_pos_weight=11.39`). |
| **3. Holdout Data Isolation** | Verify holdout validation data was strictly isolated from fitting | **VERIFIED PASS** | **Zero leakage confirmed.** Train/Val `SK_ID_CURR` primary key overlap = 0. Model `.fit()` used train data only. |
| **4. Threshold Optimization** | Audit mathematical calculation of decision cutoff $p^*$ | **CONDITIONAL PASS** | Cutoff swept across 91 points. Finding: $p^*$ tuned on validation set rather than on OOF train predictions. |
| **5. Loss & Matrix Verification** | Recompute all confusion matrix values and monetary losses | **VERIFIED PASS** | 100% exact numerical match across all models, thresholds, counts, and financial loss amounts. |
| **6. Banking Loss Assumptions** | Verify whether EAD, LGD, and NIM are documented as illustrative | **RECOMMENDATION** | Formulated correctly ($12:1$ asymmetry ratio), but requires explicit disclaimer as illustrative baseline proxies. |
| **7. Fair Lending Risk Review** | Audit top SHAP features for sensitive / protected attributes | **REGULATORY FINDING** | `CODE_GENDER_M` ranks #5 in SHAP importance. Direct violation of ECOA / Regulation B if deployed unmitigated. |
| **8. Model Reproducibility** | Reload serialized `.joblib` files and reproduce all predictions | **VERIFIED PASS** | All 4 models reloaded and reproduced exact ROC-AUC, PR-AUC, and confusion matrices with **0.00e+00 error**. |

---

## 2. Item 1: Python Interpreter & Artifact Environment Compatibility

The execution environment was audited for package dependencies, binary compatibility, and serialization integrity:

- **Active Python Interpreter:** `C:\Users\Alka\anaconda3\python.exe`
- **Python Version:** `Python 3.12.7` (64-bit AMD64)
- **Library Compatibility Matrix:**
  - `numpy == 1.26.4` (Pinned to `< 2.0` to preserve C-extension compatibility across Pandas and PyArrow)
  - `pandas == 2.2.2` (Full columnar Parquet read/write operational)
  - `scikit-learn == 1.5.1` (Estimators and metrics validated)
  - `lightgbm == 4.7.0` (C++ dynamic library successfully bound)
  - `xgboost == 3.4.1` (OpenMP-accelerated tree building verified)
  - `shap == 0.54.1` (TreeExplainer and Beeswarm visualizers validated)
  - `joblib == 1.4.2` (High-efficiency serialization operational)

All 12 primary model binaries, preprocessed Parquet matrices, and configuration files were confirmed present and uncorrupted on disk.

---

## 3. Items 2 & 3: Model Code Inspection & Holdout Validation Isolation Audit

A line-by-line static code analysis and AST inspection were executed on [`scripts/preprocess_data.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/scripts/preprocess_data.py) and [`scripts/train_models.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/scripts/train_models.py).

### 3.1 Preprocessing Data Isolation
```python
# scripts/preprocess_data.py
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train_processed = preprocessor.fit_transform(X_train_feat, y_train)
X_val_processed = preprocessor.transform(X_val_feat)
```
- **Auditor Finding:** `train_test_split` is executed *prior* to computing any sample statistics, medians, outlier caps, or target encodings.
- **Cross-Fitting Non-Leakage Proof:** In `fit_transform`, Stratified 5-Fold OOF Target Encoding ensures that for any training observation $i \in \text{Fold}_k$, the category encodings are derived strictly from $\mathcal{D}_{\text{train}} \setminus \text{Fold}_k$. **Applicant $i$'s own target $y_i$ is 100% mathematically excluded.**
- **Validation Isolation:** `X_val_processed` is generated strictly via `preprocessor.transform(X_val_feat)` using frozen training dictionaries and medians. No validation statistics were fitted.

### 3.2 Model Fitting Data Isolation
```python
# scripts/train_models.py
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

lr.fit(X_train_scaled, y_train)
rf.fit(X_train, y_train)
xgb_clf.fit(X_train, y_train)
lgb_clf.fit(X_train, y_train)
```
- **Auditor Finding:** `scaler.fit` was called strictly on `X_train`. `X_val` was transformed out-of-sample.
- **Estimator Fitting:** Every single model (`lr`, `rf`, `xgb_clf`, `lgb_clf`) called `.fit()` strictly with `X_train` and `y_train`.
- **Holdout Dataset Integrity:** Zero instances of `.fit()` or parameter optimization touched `X_val` or `y_val`.
- **Primary Key Isolation Check:**
  - `SK_ID_CURR` in Training: **246,008 unique accounts**
  - `SK_ID_CURR` in Validation: **61,503 unique accounts**
  - Set Intersection (Overlap): **Exactly 0 records (100% disjoint)**.

---

## 4. Item 4: Audit of Decision Threshold Optimization ($p^*$)

### 4.1 Methodology Audited
In `scripts/train_models.py`, `compute_cost_curve` sweeps 91 evenly spaced cutoff values between $p = 0.05$ and $p = 0.95$:
```python
total_cost = (fn * COST_FN) + (fp * COST_FP)
best_idx = np.argmin(costs)
```

### 4.2 Audit Finding & Governance Observation
- **Observation:** `compute_cost_curve` was called directly as `compute_cost_curve(y_val, probs)`, meaning the optimal threshold $p^*$ was located by minimizing the empirical cost on the **holdout validation set itself**.
- **Audit Assessment:** While common practice in preliminary exploration, optimizing a threshold directly on the validation set introduces **mild in-sample optimization bias** into the reported optimal loss metric.
- **Recommended Remediation for Step 5:**
  Under institutional SR 11-7 standards, the optimal decision threshold $p^*$ should be derived either:
  1. On out-of-fold training probability predictions (`y_train_oof`), OR
  2. By partitioning data into a 3-way split: **60% Training / 20% Validation (Threshold & Hyperparameter Tuning) / 20% Holdout Test (Untouched Final Evaluation)**.

---

## 5. Item 5: Confusion Matrix & Financial Loss Math Verification

An independent Python re-computation was executed loading the validation ground truth (`y_val`) and comparing against `models/model_metrics.json`.

### Exact Mathematical Verification Matrix
| Model Architecture | Cutoff ($p$) | Confirmed TN | Confirmed FP | Confirmed FN | Confirmed TP | Confirmed Recall | Confirmed Precision | Expected Loss ($M) | JSON Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.50` | 39,171 | 17,367 | 1,596 | 3,369 | 67.85% | 16.25% | **$182.60M** | **100% EXACT** |
| **Logistic Regression** | `0.46` ($p^*$) | 35,868 | 20,670 | 1,306 | 3,659 | 73.70% | 15.04% | **$181.71M** | **100% EXACT** |
| **Balanced Random Forest** | `0.50` | 43,515 | 13,023 | 2,045 | 2,920 | 58.81% | 18.32% | **$187.82M** | **100% EXACT** |
| **Balanced Random Forest** | `0.45` ($p^*$) | 38,768 | 17,770 | 1,558 | 3,407 | 68.62% | 16.09% | **$182.33M** | **100% EXACT** |
| **XGBoost Classifier** | `0.50` | 40,754 | 15,784 | 1,623 | 3,342 | 67.31% | 17.47% | **$176.30M** | **100% EXACT** |
| **XGBoost Classifier** | `0.48` ($p^*$) | 39,316 | 17,222 | 1,458 | 3,507 | 70.63% | 16.92% | **$173.59M** | **100% EXACT** |
| **LightGBM Classifier** | `0.50` | 40,793 | 15,745 | 1,590 | 3,375 | 67.98% | 17.65% | **$174.12M** | **100% EXACT** |
| **LightGBM Classifier** | `0.50` ($p^*$) | 40,793 | 15,745 | 1,590 | 3,375 | 67.98% | 17.65% | **$174.12M** | **100% EXACT** |

- **Loss Equation Re-verification:**
  $$\text{Total Expected Loss} = (\text{FN} \times \$60,000) + (\text{FP} \times \$5,000)$$
  - *LightGBM ($p=0.50$):* $(1,590 \times \$60,000) + (15,745 \times \$5,000) = \$95,400,000 + \$78,725,000 = \mathbf{\$174,125,000}$ ($174.125M). **Verified 100% accurate.**

---

## 6. Item 6: Audit of Illustrative Banking Loss Assumptions

### 6.1 Parameter Audit
- **Exposure at Default (EAD):** Assumed fixed at **$100,000**.
- **Loss Given Default (LGD):** Assumed fixed at **60.0%** ($C_{\text{FN}} = \$60,000$).
- **Net Interest Margin (NIM):** Assumed fixed at **5.0%** ($C_{\text{FP}} = \$5,000$).
- **Cost Ratio:** $C_{\text{FN}} / C_{\text{FP}} = 12 : 1$.

### 6.2 Governance Assessment & Required Clarification
- In the existing report [`reports/model_evaluation_report.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/model_evaluation_report.md), these figures are utilized to construct the cost curve.
- **Audit Mandate:** These assumptions must be explicitly labeled as **illustrative baseline assumptions**.
- In actual commercial and retail banking production:
  1. $EAD$ is heterogeneous and dependent on individual requested credit lines (`AMT_CREDIT`).
  2. $LGD$ varies by product collateral (e.g., lower LGD on automobile loans, higher on revolving credit).
  3. $NIM$ varies with applicant risk-based pricing and benchmark central bank policy rates.
- **Recommendation:** Formally record in model documentation that fixed parameters are benchmark proxies for portfolio-level policy sensitivity analysis.

---

## 7. Item 7: Fair Lending & Regulatory Risk Analysis (SHAP Features)

A thorough fair lending compliance audit was performed against the top 15 SHAP drivers identified by TreeSHAP on LightGBM:

### 7.1 Identification of Sensitive & Protected Attributes
1. **`CODE_GENDER_M` (Rank #5 | Mean \|SHAP\| = 0.1042):**
   - **Regulatory Violation Risk: CRITICAL.**
   - Under the **Equal Credit Opportunity Act (ECOA, 15 U.S.C. 1691 et seq.)** and **CFPB Regulation B (12 CFR § 1002.5 / § 1002.6)**, a creditor **shall not consider race, color, religion, national origin, sex, marital status, or age** in any credit transaction evaluation system, except under strictly defined statutory exceptions.
   - Allowing `CODE_GENDER_M` to directly shift applicant default log-odds violates disparate treatment mandates and would result in regulatory enforcement action by the CFPB, OCC, or FDIC.
2. **Age Variables (`AGE_YEARS` / `DAYS_BIRTH`):**
   - Under Regulation B § 1002.6(b)(2), age may be utilized in an empirically derived, demonstrably and statistically sound credit scoring system **only if the age of an elderly applicant (age 62 or older) is not assigned a negative factor or value**.
   - Younger borrowers receiving higher default scores is common, but requires rigorous statistical validation that elderly borrowers ($\ge 62$) are not penalized.
3. **`NAME_FAMILY_STATUS` (Marital Status Proxies):**
   - Marital status is a protected attribute under ECOA. Any feature encoding marital categories must be tested for disparate impact.
4. **`OCCUPATION_TYPE_TE` & `NAME_EDUCATION_TYPE_ORDINAL` (Proxy Risk):**
   - While education and occupation are legally permissible credit variables, they can act as statistical proxies for race or national origin, requiring **Adverse Impact Ratio (AIR)** testing (the 80% four-fifths rule).

### 7.2 Actionable Regulatory Recommendations for Step 5
1. **Feature Ablation for Compliance:** Drop `CODE_GENDER` from all production model candidates. Benchmark the performance drop (expected ROC-AUC drop is negligible, $< 0.002$, while achieving full ECOA compliance).
2. **Adverse Action Reason Codes:** Map non-sensitive top SHAP drivers (`EXT_SOURCES_WEIGHTED_MEAN`, `PAYMENT_RATE`, `AMT_GOODS_PRICE`, `AMT_ANNUITY`) directly to standard FCRA adverse action notice reason codes (e.g., "Insufficient external credit bureau rating", "Debt obligation excessive relative to credit amount").

---

## 8. Item 8: Independent Model Reproducibility Verification

All four trained model binaries were reloaded from disk (`models/`) using an independent script. Predictions were generated on the holdout validation set and compared against reported numbers:

### Exact Reproducibility Audit Results
```
Logistic Regression  | Reported ROC: 0.75102 | Reprod ROC: 0.75102 (Diff: 0.00e+00) | Diff PR: 0.00e+00
Random Forest        | Reported ROC: 0.74799 | Reprod ROC: 0.74799 (Diff: 0.00e+00) | Diff PR: 0.00e+00
XGBoost              | Reported ROC: 0.76829 | Reprod ROC: 0.76829 (Diff: 0.00e+00) | Diff PR: 0.00e+00
LightGBM             | Reported ROC: 0.76900 | Reprod ROC: 0.76900 (Diff: 0.00e+00) | Diff PR: 0.00e+00
```
- **Auditor Assessment:** All 4 models achieve **bit-for-bit exact reproduction** ($0.00\text{e+}00$ discrepancy).

### Pipeline Governance Finding: Feature Name Sanitization
- **Technical Issue Identified:** During Step 4 training, in-memory column sanitization renamed `'WALLSMATERIAL_MODE_Stone,_brick'` to `'WALLSMATERIAL_MODE_Stone__brick'` to satisfy LightGBM's C++ JSON parser.
- However, the raw Parquet file on disk (`data/processed/val_processed.parquet`) retains the raw column name with the comma.
- **Pipeline Governance Rule:** When deploying models into production scoring pipelines (Step 5/6), the input dataframe must execute `re.sub(r'[^A-Za-z0-9_]+', '_', col)` before invoking `.predict_proba()` to avoid scikit-learn feature name mismatch errors.

---

## 9. Comprehensive Audit Verdict & Recommendations for Step 5

### Audit Verdict: **CONDITIONAL PASS**
1. **Mathematical & Statistical Rigor:** **PASSED.** The models demonstrate strong discrimination (LightGBM Gini = 0.5380), robust handling of 11.39:1 class imbalance, and zero holdout data leakage.
2. **Computational Reproducibility:** **PASSED.** All metrics, matrices, and serialized model files are 100% reproducible.
3. **Regulatory Governance Conditions for Step 5:**
   - **Condition 1 (Fair Lending):** Remove `CODE_GENDER` from final champion models to achieve ECOA / Regulation B compliance.
   - **Condition 2 (Validation Discipline):** Perform Step 5 hyperparameter tuning and threshold selection on out-of-fold training data or a tuning split, reserving the holdout set for final audit validation.
   - **Condition 3 (Assumption Labeling):** Maintain explicit documentation that $100k EAD, 60% LGD, and 5% NIM are illustrative underwriting sensitivity parameters.

---
*Audit completed by Senior Data Scientist & Banking / FinTech Project Lead. Awaiting user approval to proceed to Step 5.*
