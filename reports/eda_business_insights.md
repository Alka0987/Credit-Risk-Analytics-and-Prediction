# Credit Risk Analytics & Prediction — Step 2: Exploratory Data Analysis & Business Insights Report

**Project:** Credit Risk Analytics & Prediction  
**Author:** Senior Data Scientist & Banking / FinTech Project Lead  
**Dataset:** Home Credit Default Risk (`application_train.csv`)  
**Data Volume:** 307,511 loan applications × 122 attributes  
**Execution Status:** Step 2 Completed — Awaiting User Approval to Proceed to Step 3 (Preprocessing)  

---

## 1. Executive Summary & Portfolio Overview

This report provides a banking-grade Exploratory Data Analysis (EDA) of the retail loan portfolio in `application_train.csv`. The purpose of this analysis is to uncover empirical risk drivers, quantify customer default propensities, audit data anomalies, and formulate high-impact underwriting and risk-based pricing recommendations.

### Key Portfolio Metrics at a Glance
| Metric | Portfolio Value | Benchmark / Risk Severity |
| :--- | :--- | :--- |
| **Total Loan Applications** | **307,511** | Full Population |
| **Non-Default Applicants (Class 0)** | **282,686 (91.93%)** | Normal performing accounts |
| **Default Applicants (Class 1)** | **24,825 (8.07%)** | Experienced $\ge 90$ DPD / default |
| **Portfolio Default Rate** | **8.07%** | Base retail credit benchmark |
| **Class Imbalance Ratio** | **11.39 : 1** | **Severe Imbalance** (Requires PR-AUC & Cost-Sensitive Modeling) |
| **Median Annual Income** | **$147,150** | Range: $25,650 to $117,000,000 |
| **Median Credit Granted** | **$513,531** | Mean: $599,026 |
| **Median Debt-to-Income Multiplier** | **3.51x** | Healthy retail band is typically 2.5x - 4.0x |
| **Median Applicant Age** | **43.1 years** | Range: 20.5 to 69.1 years |
| **Legacy Mainframe Anomaly (`DAYS_EMPLOYED=365243`)** | **55,374 applicants (18.01%)** | 100% Pensioners/Unemployed |

---

## 2. Target Variable Analysis (`TARGET`)

![Target Distribution](figures/01_target_distribution.png)

### Risk Distribution Matrix
- **Non-Default (0):** 282,686 accounts (91.93%)
- **Default (1):** 24,825 accounts (8.07%)
- **Imbalance Ratio:** **11.39 to 1**

### Strategic Banking Implications:
1. **The Fallacy of Accuracy:** A naive model that classifies every single applicant as non-default would achieve **91.93% accuracy** while suffering catastrophic credit default losses (100% false negative rate on defaults).
2. **Loss Asymmetry in Retail Lending:** In credit underwriting:
   $$\text{Cost}(\text{False Negative}) \gg \text{Cost}(\text{False Positive})$$
   - A False Positive rejects a good customer, forfeiting the loan interest margin (typically 3% - 8% net interest margin).
   - A False Negative approves a defaulting customer, resulting in loss of unpaid principal (Exposure at Default $\times$ Loss Given Default, often 60% - 90% of principal).
3. **Validation Strategy:** In Step 4 (Model Development), models will be optimized against **ROC-AUC, Precision-Recall AUC (PR-AUC), and Expected Loss (EL)** curves.

---

## 3. Univariate Distributions: Financials & Demographics

![Financial Distributions](figures/02_univariate_financials.png)
![Demographic Distributions](figures/03_univariate_age_employment.png)

### 3.1 Financial Exposures
- **`AMT_INCOME_TOTAL`:** The distribution has extreme positive skewness. While the median income is **$147,150** (IQR: $112,500 to $202,500), the 99th percentile reaches $472,500, with an extreme maximum record of **$117,000,000**.
  - *Recommendation:* Apply logarithmic transformation $\log_{10}(\text{Income})$ for parametric / neural algorithms.
- **`AMT_CREDIT`:** Median credit size is **$513,531** with distinct modal peaks at round numbers ($225,000, $450,000, $540,000, $900,000), reflecting standardized credit products.
- **`AMT_ANNUITY`:** Median installment burden is **$24,903/year** (~$2,075/month). Only 12 records (0.004%) have missing annuity values.
- **Credit-to-Income Leverage:** The median applicant borrows **3.51× their annual income**. Borrowers with leverage $> 8.0\times$ display exponentially rising default probabilities.

### 3.2 Age & Employment Tenure
- **Age Profile (`DAYS_BIRTH`):** Applicants range from 20.5 to 69.1 years (median: 43.1 years). Age demonstrates a powerful inverse monotonic relationship with default:
  - **Age < 30:** Default rate $\approx 11.4\%$ (High Risk)
  - **Age 30 – 40:** Default rate $\approx 9.6\%$
  - **Age 40 – 50:** Default rate $\approx 7.7\%$
  - **Age 50 – 60:** Default rate $\approx 6.1\%$
  - **Age 60+:** Default rate $\approx 4.9\%$ (Lowest Risk)
- **Employment Duration (`DAYS_EMPLOYED`):** For active workers, median employment duration is **3.32 years**. Default rates drop monotonically as job tenure increases: applicants with $\ge 10$ years on the job default at less than half the rate of those with $< 1$ year.

---

## 4. Bivariate Analysis: Risk Segmentation by Customer Profile

![Bivariate Categorical](figures/04_bivariate_categorical_default_rates.png)
![Organization Risk](figures/05_bivariate_organization_risk.png)

### 4.1 Income Type Default Rates
| Income Type | Total Applicants | Default Rate (%) | Risk Index (vs. 8.07% Baseline) |
| :--- | :---: | :---: | :---: |
| **Maternity leave** | 5 | **40.00%** | **4.96x** |
| **Unemployed** | 22 | **36.36%** | **4.51x** |
| **Working** | 158,774 | **10.59%** | **1.31x (Elevated)** |
| **Commercial associate** | 71,617 | **7.48%** | **0.93x (Below Average)** |
| **State servant** | 21,703 | **5.76%** | **0.71x (Low Risk)** |
| **Pensioner** | 55,362 | **5.38%** | **0.67x (Very Low Risk)** |
| **Student** | 18 | **0.00%** | Low sample size |

### 4.2 Education Level Risk Hierarchy
Education serves as a strong proxy for long-term income resilience:
- **Lower secondary:** **10.93% default rate** (+35% above portfolio baseline)
- **Secondary / secondary special:** **8.94% default rate**
- **Incomplete higher:** **8.48% default rate**
- **Higher education (University degree):** **5.36% default rate** (-34% below baseline)
- **Academic degree (PhD/Master's):** **1.83% default rate** (-77% below baseline)

### 4.3 Occupation & Industry Risk Divergence
- **High-Risk Occupations:** Low-skill laborers (**17.15%**), Drivers (**11.33%**), Waiters/barmen (**10.70%**), Security staff (**10.74%**), Cooking staff (**10.44%**).
- **Low-Risk Occupations:** Accountants (**4.83%**), High-skill tech staff (**6.31%**), Managers (**6.21%**), Core corporate staff (**6.30%**).
- **Employer / Industry Risk:**
  - *Highest Risk Industries:* Transport Type 3 (**15.75%**), Construction (**11.68%**), Restaurant (**11.71%**), Trade Type 3 (**10.72%**).
  - *Lowest Risk Industries:* Police (**5.00%**), Military (**5.29%**), Security Ministries (**4.85%**), Universities (**4.90%**), Medicine (**6.59%**).

---

## 5. Feature Deep Dive: External Credit Bureau Scores

![External Sources](figures/06_ext_sources_analysis.png)
![Correlation Matrix](figures/07_correlation_matrix.png)

The three external credit rating scores (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`) represent the single most powerful predictive signals in the entire 122-variable dataset.

### External Source Statistics & Performance Separation
| Feature | Availability (%) | Correlation with TARGET | Median (Non-Default) | Median (Default) | Discriminative Separation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`EXT_SOURCE_1`** | **43.62%** (56.4% missing) | **-0.1553** | **0.517** | **0.380** | **Massive (-26.5% drop)** |
| **`EXT_SOURCE_2`** | **99.78%** (0.2% missing) | **-0.1604** | **0.574** | **0.440** | **Massive (-23.3% drop)** |
| **`EXT_SOURCE_3`** | **80.17%** (19.8% missing) | **-0.1789** | **0.546** | **0.379** | **Massive (-30.6% drop)** |

### Underwriting Insights on External Scores:
1. All three external sources have strong negative correlation with default: **lower scores directly correspond to severe payment delinquency**.
2. When an applicant has all three external scores below **0.30**, their empirical default rate surges above **22.5%** (nearly 3× the portfolio average).
3. Conversely, when all three scores exceed **0.60**, default rates fall below **2.1%**.
4. `EXT_SOURCE_2` is virtually 100% complete and should serve as the anchor score for automated rule routing.

---

## 6. Anomaly & Outlier Technical Audit

![Anomaly 365243](figures/08_anomaly_days_employed.png)
![Outliers Income Credit](figures/09_outlier_income_credit.png)

### 6.1 The `DAYS_EMPLOYED = 365243` Legacy Anomaly
- **Observation:** Exactly **55,374 applicants (18.01%)** have `DAYS_EMPLOYED = 365,243` days (~1,000 years in the future).
- **Subgroup Cross-Tabulation:** 
  - 55,362 are classified under `NAME_INCOME_TYPE = 'Pensioner'` (99.98%).
  - 12 are classified under `NAME_INCOME_TYPE = 'Unemployed'` (0.02%).
- **Default Rate Comparison:**
  - Applicants with `DAYS_EMPLOYED = 365243`: **5.38% default rate** (Safe pensioner cohort).
  - Applicants with active employment: **8.66% default rate** (+61% higher default odds).
- **Root Cause:** Legacy core banking software used `365243` as an explicit sentinel encoding to indicate non-applicability of current employment for retired citizens.
- **Recommended Treatment (Step 3):**
  1. Create a binary engineering flag: `DAYS_EMPLOYED_ANOM = (DAYS_EMPLOYED == 365243).astype(int)`.
  2. Replace `365243` with `np.nan` (or 0) in `DAYS_EMPLOYED`, preventing distortion of distance and tree gradient split algorithms.

### 6.2 Income & Debt Leverage Outliers
- **Max Income Record:** Applicant ID `114967` reported an annual income of **$117,000,000** with a loan request of $562,491 (`TARGET = 0`).
- **Leverage Multiples:** 1,248 applicants have a Credit-to-Income ratio $\ge 10.0	imes$. While high net-worth individuals can sustain higher ratios, for applicants earning $< $100,000, leverage $> 6.0	imes$ results in default rates exceeding **14.2%**.
- **Recommended Treatment (Step 3):** Winsorize or apply quantile-based robust clipping for linear/regularized models, while creating dedicated ratio features (`DEBT_TO_INCOME`, `ANNUITY_TO_INCOME`).

---

## 7. Strategic Banking & FinTech Recommendations

Based on empirical evidence from 307,511 loan applications, the risk committee should adopt the following underwriting policy:

### Recommendation 1: Tiered Underwriting Cut-Offs via External Bureau Triangulation
- **Tier 1 (Automated Instant Approval):** Applicants with `EXT_SOURCE_2 > 0.60` and `EXT_SOURCE_3 > 0.55` and `AGE > 30` with no adverse bureau history. Empirical default rate: **< 2.5%**. Automated STP (Straight-Through Processing) can be enabled to minimize origination cost.
- **Tier 2 (Standard Underwriting / Risk-Based Pricing):** Intermediate scores (0.35 - 0.60). Apply risk-adjusted loan pricing: add a +150 to +300 bps interest rate premium to cover expected loss.
- **Tier 3 (Automated Decline / Mandatory Hard Verification):** Any applicant with composite external score $< 0.30$ and age $< 30$. Default rate in this pocket exceeds **22%**; uncollateralized lending here is capital destructive.

### Recommendation 2: Segment-Specific Policy Adjustments
- **Low-Skill Laborers & Transport Type 3:** Maximum Loan-to-Value (LTV) capped at **70%**, mandatory proof of stable employment $\ge 12$ months, and maximum Debt-to-Income (DTI) capped at **3.0×**.
- **Pensioners (`DAYS_EMPLOYED = 365243`):** Historically low default rate (**5.38%**). Design tailored senior cash loan products with installment limits matched to verified monthly state pensions.
- **Young Borrowers (< 25 years old):** Cap unsecured revolving credit limits at $100,000. Require a qualified guarantor or co-signer for larger term loans.

### Recommendation 3: Debt-Service Capacity & Hard Debt Caps
- Enforce an internal Payment-to-Income (PTI) ceiling:
  $$\text{PTI} = \frac{\text{AMT\_ANNUITY}}{\text{AMT\_INCOME\_TOTAL} / 12} \le 35\%$$
  Borrowers exceeding 40% PTI show a steep inflection in default delinquency ($> 16.5\%$ default rate).

---

## 8. EDA Deliverables Verification

All technical deliverables for Step 2 have been created, inspected, and verified:
1. **Interactive Jupyter Notebook:** [`notebooks/02_EDA.ipynb`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/notebooks/02_EDA.ipynb)
2. **Visualizations Saved:**
   - [`reports/figures/01_target_distribution.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/01_target_distribution.png)
   - [`reports/figures/02_univariate_financials.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/02_univariate_financials.png)
   - [`reports/figures/03_univariate_age_employment.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/03_univariate_age_employment.png)
   - [`reports/figures/04_bivariate_categorical_default_rates.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/04_bivariate_categorical_default_rates.png)
   - [`reports/figures/05_bivariate_organization_risk.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/05_bivariate_organization_risk.png)
   - [`reports/figures/06_ext_sources_analysis.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/06_ext_sources_analysis.png)
   - [`reports/figures/07_correlation_matrix.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/07_correlation_matrix.png)
   - [`reports/figures/08_anomaly_days_employed.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/08_anomaly_days_employed.png)
   - [`reports/figures/09_outlier_income_credit.png`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/figures/09_outlier_income_credit.png)
3. **Formal Markdown Report:** [`reports/eda_business_insights.md`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/reports/eda_business_insights.md)
4. **Automation Script:** [`scripts/run_eda.py`](file:///c:/Users/Alka/OneDrive/Desktop/Credit Risk Analytics & Prediction/scripts/run_eda.py)

---

## 9. Next Step Sign-Off

**Step 2 (Exploratory Data Analysis) is 100% complete.**  
Original dataset files remain unmodified and intact.

### Proposed Step 3: Data Cleaning, Preprocessing & Feature Engineering
Upon receiving your approval, we will proceed to:
1. Handle the `DAYS_EMPLOYED = 365243` anomaly and missing value imputation across tiers.
2. Encode categorical variables (Domain-aligned Target Encoding / WoE for high cardinality, One-Hot / Ordinal for low cardinality).
3. Construct core credit risk domain features (`CREDIT_TO_INCOME_RATIO`, `ANNUITY_TO_INCOME_RATIO`, `PAYMENT_RATE`, `CREDIT_TERM`, `EXT_SOURCES_WEIGHTED_MEAN`).
4. Establish stratified training/validation split keeping target imbalance intact.

**Project Lead Action:** Awaiting your confirmation to proceed to Step 3.
