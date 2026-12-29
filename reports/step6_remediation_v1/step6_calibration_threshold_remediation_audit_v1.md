# Step 6 Calibration & Threshold-Selection Remediation Audit Report (v1)

**Project:** Credit Risk Analytics & Prediction  
**Audit / Remediation Version:** `step6_remediation_v1`  
**Date:** 2026-12-20  
**Python Environment:** `C:\Users\Alka\anaconda3\python.exe` (Python `3.12.7`, LightGBM `4.7.0`, scikit-learn `1.5.1`, NumPy `1.26.4`, Pandas `2.2.2`, joblib `1.4.2`)  
**Scope:** Audit and versioned remediation of calibration fitting and threshold selection for **Candidate B** (`180` features) and **Candidate C** (`177` features) without retraining base models or modifying any existing Step 4/5/5.1/6 artifacts.

> [!IMPORTANT]
> **Disclosure & Non-Claims**
> - **Illustrative Cost Assumptions Only:** All expected-loss metrics retain `COST_FN = $60,000` and `COST_FP = $5,000` (`12:1` ratio; theoretical Bayes cutoff `5,000 / 65,000 = 0.076923`). These are **illustrative, unvalidated assumptions**, *not* empirically validated bank LGD, EAD, recovery, or opportunity costs.
> - **Upstream OOF Independence Limitation:** Step 5.1 did **not** persist base-model CV fold IDs, and preprocessing (`scripts/preprocess_data.py`) performed a single 5-fold OOF target-encoding pass on `train`. Consequently, while calibration and threshold selection are **strictly nested within the persisted OOF arrays** and completely isolated from the untouched validation set, this remediation does **not** claim complete end-to-end nested independence across preprocessing, base-model training, calibration, and thresholding.
> - **No Certification:** This audit does **not** claim fairness approval, regulatory compliance (e.g., ECOA / `12 CFR § 1002.6(b)(2)` / SR 11-7), or production readiness.

---

## 1. Executive Summary

The original Step 6 calibration script ([`step6_verify_and_calibrate.py`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/scripts/step6/step6_verify_and_calibrate.py)) correctly avoided direct validation leakage into calibrator fitting, but introduced **in-sample calibration/threshold coupling** (fitting Platt and Isotonic calibrators on all `246,008` training OOF rows and optimizing the threshold on those same rows), omitted Isotonic thresholded evaluation, used a coarse `0.005` threshold grid that missed the exact `0.076923` Bayes cutoff, and skipped `val_C_saved` ID alignment, `TARGET` equality, and OOF probability-hygiene assertions.

Under the remediated **strictly nested 5×5 cross-fitting pipeline** (`scripts/step6/step6_calibration_threshold_remediation_v1.py`), all versioned outputs are isolated under `models/step6_remediation_v1/`, `data/processed/step6_remediation_v1/`, and `reports/step6_remediation_v1/`:

- **59 / 59 protected existing artifacts** passed pre-run and post-run **SHA-256 immutability verification** (zero modified, missing, or added files in protected directories).
- **13 / 13 automated verification tests** passed (`scripts/step6/test_step6_remediation_v1.py`), including outer-fold label-mutation isolation, validation-label mutation invariance, exact vectorized loss parity, Platt coefficient sign guarding, Isotonic monotonicity, inference parity (`0.00e+00`), and exact determinism.
- **66 / 66 Platt-Logit fits/checks** (`33` per candidate across inner, outer, final, and 60/40 holdout stages) exhibited strictly positive slopes and preserved exact `ROC-AUC` (`max |Δ| = 0.00e+00`, zero probabilities clipped at `eps = 1e-7`).
- **Locked nested fold-median thresholds** converged directly onto the theoretical Bayes cutoff (`~0.0769–0.0770`), eliminating the coarse legacy `0.075` discrepancy (which penalized Candidate C validation loss by `+$0.56M` relative to the Bayes cutoff).
- **Recommended calibrator (statistical quality, not validation loss cherry-picking):** **Platt-Logit** is strongly preferred over Isotonic Regression for both Candidate B and Candidate C due to exact rank preservation (`ROC-AUC`/`PR-AUC`), lower validation `Log Loss`, dramatically lower parameter/ensemble variance (`max |Δ| = 1.4e-5` vs `0.023–0.046`), and freedom from step-function threshold cliffs.

---

## 2. Audit of Original Step 6 Implementation (`step6_verify_and_calibrate.py`)

| ID | Severity | Finding | Remediation in v1 |
| :---: | :---: | :--- | :--- |
| **F1** | **High** | Same-sample calibration + threshold tuning on `246,008` training OOF rows (`oof_platt` scored in-sample, then used to optimize `best_cal_t`). | Replaced with **strictly nested 5×5 cross-fitting**: inner 5-fold calibration predictions generated *only* inside each outer training fold, thresholds selected *only* on those inner predictions, and fold-specific calibrators evaluated on untouched outer validation folds. |
| **F2** | **High** | Isotonic Regression had no threshold selection or thresholded confusion matrix / precision / recall / F1 / loss metrics. | Evaluated **Raw**, **Platt-Logit**, and **Isotonic** symmetrically across all probability and thresholded metrics. |
| **F3** | **Medium** | Coarse `0.005` calibrated grid (`np.linspace(0.02, 0.30, 57)`) skipped theoretical Bayes cutoff `0.076923`; no tie-breaking rule or fold variance reported. | Upgraded to `0.001`-step grid (`[0.01, 0.30]`, `291` pts) explicitly augmented with exact `BAYES_THRESHOLD = 5000/65000` and legacy `0.075`, plus deterministic tie-breaking and per-fold stability reporting. |
| **F4** | **Medium** | Missing assertions: `val_C_saved["SK_ID_CURR"]` alignment, `TARGET` equality across frames, duplicate `SK_ID_CURR` checks, OOF probability NaN/Inf/`[0,1]` checks, and inference-diff tolerance assertions. | Added full strict assertions across `oof_B_df`, `oof_C_df`, `val_B_saved`, `val_C_saved`, `y_train_df`, and `y_val_df`; verified `max_abs_diff = 0.00e+00 <= 1e-12` for both B and C. |
| **F5** | **Medium** | Upstream Step 5.1 OOF parquets omit base-model `fold` IDs. | Documented explicitly; **no claim** of end-to-end nested independence across preprocessing and base-model CV. |
| **F6** | **Low** | Equal-width `ece_10` leaves high-PD bins sparse for `8.07%` default rate, while plots used quantile bins. | Reported **both** `ece_equal_width_10` (legacy parity) and `ece_quantile_10` (equal-frequency adaptive), plus logistic calibration-in-the-large (intercept) and calibration slope. |
| **F7** | **Low** | Hardcoded legacy raw cutoffs (`0.47`, `0.46`), unused variables, no SHA-256 manifest, no tests. *(Doc note: `step6_credit_score_methodology.md` prints `Offset = 430.082397` vs `430.082899` in `scorecard_config.json`; original files left untouched.)* | Loaded legacy raw thresholds directly from `step5_1_metadata.json`; added SHA-256 manifest and 13-test automated verification suite. |

---

## 3. Remediated Methodology & Architecture

### 3.1 Strictly Nested 5×5 Cross-Fitting (Train-Only, `N = 246,008`)
For Candidate B and Candidate C independently:
1. **Outer split:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` partitions `train` into `(outer_tr_k, outer_va_k)` (`~196,806` / `~49,202` rows).
2. **Inner cross-fitting (strictly inside `outer_tr_k`):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + k)` produces out-of-fold inner Platt-Logit and Isotonic predictions covering every row of `outer_tr_k` exactly once, with **zero access** to `outer_va_k` or `val`.
3. **Threshold selection:** Select `t_k*` strictly on `(inner_oof_k, y_train[outer_tr_k])` (and raw `oof_p[outer_tr_k]` for Raw):
   - Calibrated grid: `np.round(np.linspace(0.01, 0.30, 291), 4)` + exact `0.07692307692307693` + `0.075` (`293` unique points). Tie-breaker: tied minimum-loss threshold nearest to `BAYES_THRESHOLD`.
   - Raw grid: `np.round(np.linspace(0.10, 0.85, 151), 3)` + legacy raw cutoff (`151` unique points). Tie-breaker: lower-median of tied minimum-loss thresholds.
4. **Fold-specific calibrator fit & untouched outer-fold evaluation:** Fit `platt_outer_k` and `iso_outer_k` on all of `outer_tr_k`, then score and classify the untouched `outer_va_k` using `t_k*`.
5. **Pooled nested estimate:** Concatenate all 5 untouched `outer_va_k` slices (`N = 246,008`) so every training applicant is scored and classified by a calibrator and threshold that never accessed its outer fold.

### 3.2 Untouched Validation Protocol (`N = 61,503`)
- Validation labels `y_val` are **never** used to fit calibrators, choose thresholds, or select among methods/ensembles.
- Primary locked threshold: **median of the 5 outer-fold inner-selected thresholds** (`median(t_1*, ..., t_5*)`).
- Final calibrator: `platt_final` / `iso_final` refit once on all `246,008` training OOF rows after nested CV concludes, cross-checked against the 5-fold outer-calibrator mean ensemble on validation.
- Reported benchmarks alongside primary: single-level pooled OOF threshold, separate 60/40 holdout threshold, theoretical Bayes cutoff (`0.076923`), and legacy Step 6 cutoffs (`0.47` / `0.46` raw, `0.075` calibrated).

### 3.3 Separate 60/40 Holdout Sensitivity Diagnostic
Independently of the nested 5×5 pipeline, a stratified train-only split (`random_state=42`) assigns **60% (`147,604` rows)** to calibrator fitting and **40% (`98,404` rows)** to threshold selection. Results are stored separately in [`step6_remediation_sensitivity_6040_v1.csv`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/reports/step6_remediation_v1/step6_remediation_sensitivity_6040_v1.csv).

---

## 4. Candidate B vs Candidate C & Raw vs Platt vs Isotonic Comparison

### 4.1 Untouched Validation Probability Metrics (`N = 61,503`, Observed Default Rate = `8.0728%`)

| Candidate | Method | Mean Pred PD | Bias (Pred−Obs) | ROC-AUC | PR-AUC | Brier | Log Loss | ECE (EW-10) | ECE (Q-10) | Cal. Int. | Cal. Slope | Unique PDs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate B** (180 feat) | Raw | `0.39903` | `+0.31830` | `0.76810` | `0.25593` | `0.18762` | `0.55459` | `0.31830` | `0.31830` | `-2.3658` | `1.0549` | `61,503` |
| **Candidate B** (180 feat) | **Platt-Logit** | **`0.08175`** | `+0.00103` | **`0.76810`** | **`0.25593`** | `0.06723` | **`0.24319`** | `0.00284` | `0.00286` | `+0.0602` | `1.0369` | `61,503` |
| **Candidate B** (180 feat) | Isotonic | `0.08180` | `+0.00107` | `0.76781` | `0.25040` | **`0.06720`** | `0.24370` | **`0.00156`** | **`0.00262`** | `+0.0368` | `1.0258` | `118` |
| **Candidate C** (177 feat) | Raw | `0.39936` | `+0.31863` | `0.76599` | `0.25506` | `0.18812` | `0.55559` | `0.31863` | `0.31863` | `-2.3645` | `1.0473` | `61,503` |
| **Candidate C** (177 feat) | **Platt-Logit** | **`0.08148`** | `+0.00076` | **`0.76599`** | **`0.25506`** | `0.06732` | **`0.24374`** | `0.00267` | **`0.00318`** | `+0.0644` | `1.0369` | `61,503` |
| **Candidate C** (177 feat) | Isotonic | `0.08149` | `+0.00076` | `0.76566` | `0.24875` | **`0.06730`** | `0.24379` | **`0.00226`** | `0.00321` | `+0.0445` | `1.0271` | `122` |

**Key Observations:**
- **Raw → Platt-Logit:** Reduces Brier by **−64.2%** (`0.18762 → 0.06723` B; `0.18812 → 0.06732` C), Log Loss by **−56.1%**, and both equal-width and quantile ECE by **>99%**, with **exact rank preservation** (`ΔROC-AUC = 0.00e+00`, `ΔPR-AUC = 0.00e+00`).
- **Platt-Logit vs Isotonic:** Isotonic yields marginally lower Brier (`-0.00003` B, `-0.00002` C), but compresses `61,503` continuous predictions into only **`118` (B) / `122` (C)** discrete steps—causing **PR-AUC loss of `−0.00553` (B) / `−0.00631` (C)**, **ROC-AUC loss of `−0.00029` (B) / `−0.00033` (C)**, and **worse validation Log Loss** on both candidates.
- **Candidate B vs Candidate C:** Candidate B retains a consistent discrimination edge (`+0.00212` ROC-AUC, `+0.00087` PR-AUC) and slightly lower Brier/Log Loss (`-0.00009` / `-0.00055`) over zero-age Candidate C.
- **Final fit vs 5-fold mean ensemble stability on validation:**
  - Candidate B: Platt `max |Δ| = 1.39e-05` (`mean |Δ| = 1.26e-06`) vs Isotonic `max |Δ| = 0.02279` (`mean |Δ| = 0.00041`).
  - Candidate C: Platt `max |Δ| = 1.37e-05` (`mean |Δ| = 1.24e-06`) vs Isotonic `max |Δ| = 0.04622` (`mean |Δ| = 0.00039`).
- **Platt Coefficient Sign & Clipping Verification:** `66/66` total checks (`33/33` per candidate) had strictly positive slope (`B` final: `slope = 1.0180`, `intercept = -2.3396`; `C` final: `slope = 1.0107`, `intercept = -2.3424`), **0 clipped values** at `eps = 1e-7`, and `max |ΔROC-AUC| = 0.00e+00`. All inner/outer/final Isotonic calibrators verified non-decreasing.

*Visual:* [`24_remediation_reliability_curves_b_vs_c.png`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/reports/step6_remediation_v1/figures/24_remediation_reliability_curves_b_vs_c.png)

---

### 4.2 Threshold & Expected-Loss Analysis (Untouched Validation, `N = 61,503`, **Illustrative** `$60k / $5k` Costs)

| Candidate | Method | Policy / Cutoff | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Loss ($M) | \$/App |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate B** | Raw | **Nested Fold Median** | `0.4650` | `38,069` | `18,469` | `1,370` | `3,595` | `0.1629` | `0.7241` | `0.2660` | `$174.545M` | `$2,838` |
| **Candidate B** | Raw | Legacy Step 6 | `0.4700` | `38,437` | `18,101` | `1,415` | `3,550` | `0.1640` | `0.7150` | `0.2668` | `$175.405M` | `$2,852` |
| **Candidate B** | **Platt** | **Nested Fold Median (= Bayes)** | **`0.076923`** | `38,022` | `18,516` | `1,366` | `3,599` | `0.1627` | `0.7249` | `0.2658` | **`$174.540M`** | **`$2,838`** |
| **Candidate B** | Platt | Single-Level Pooled OOF | `0.0770` | `38,037` | `18,501` | `1,369` | `3,596` | `0.1627` | `0.7243` | `0.2658` | `$174.645M` | `$2,840` |
| **Candidate B** | Platt | Legacy Step 6 (`0.075`) | `0.0750` | `37,539` | `18,999` | `1,324` | `3,641` | `0.1608` | `0.7333` | `0.2638` | `$174.435M` | `$2,836` |
| **Candidate B** | Isotonic | **Nested Fold Median** | `0.0770` | `38,272` | `18,266` | `1,397` | `3,568` | `0.1634` | `0.7186` | `0.2663` | `$175.150M` | `$2,848` |
| **Candidate B** | Isotonic | Legacy Step 6 (`0.075`) | `0.0750` | `36,874` | `19,664` | `1,273` | `3,692` | `0.1581` | `0.7436` | `0.2607` | `$174.700M` | `$2,841` |
| **Candidate C** | Raw | **Nested Fold Median** | `0.4650` | `37,957` | `18,581` | `1,369` | `3,596` | `0.1621` | `0.7243` | `0.2650` | `$175.045M` | `$2,846` |
| **Candidate C** | Raw | Legacy Step 6 | `0.4600` | `37,586` | `18,952` | `1,343` | `3,622` | `0.1605` | `0.7295` | `0.2630` | `$175.340M` | `$2,851` |
| **Candidate C** | **Platt** | **Nested Fold Median** | **`0.0770`** | `37,960` | `18,578` | `1,369` | `3,596` | `0.1622` | `0.7243` | `0.2650` | **`$175.030M`** | **`$2,846`** |
| **Candidate C** | Platt | Bayes Benchmark | `0.076923` | `37,948` | `18,590` | `1,366` | `3,599` | `0.1622` | `0.7249` | `0.2651` | `$174.910M` | `$2,844` |
| **Candidate C** | Platt | Legacy Step 6 (`0.075`) | `0.0750` | `37,428` | `19,110` | `1,332` | `3,633` | `0.1597` | `0.7317` | `0.2622` | `$175.470M` | `$2,853` |
| **Candidate C** | Isotonic | **Nested Fold Median (= Bayes)** | `0.076923` | `38,162` | `18,376` | `1,379` | `3,586` | `0.1633` | `0.7223` | `0.2663` | `$174.620M` | `$2,839` |
| **Candidate C** | Isotonic | Legacy Step 6 (`0.075`) | `0.0750` | `37,403` | `19,135` | `1,331` | `3,634` | `0.1596` | `0.7319` | `0.2621` | `$175.535M` | `$2,854` |

*(Full 46-row table including `Naive_InSample`, `Nested_5x5_OOF`, `Holdout_6040`, and `Untouched_Val` benchmarks: [`step6_remediation_threshold_metrics_v1.csv`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/reports/step6_remediation_v1/step6_remediation_threshold_metrics_v1.csv).)*

**Key Operational Takeaway:**  
Because the illustrative expected-loss curve is **very flat** between `0.073` and `0.080`, small discretization shifts cause noticeable dollar noise:
- Candidate C Platt jumped from **`$175.470M` (legacy `0.075`) → `$175.030M` (`0.0770`) / `$174.910M` (Bayes `0.076923`)**.
- Isotonic exhibited pronounced **step-boundary cliff sensitivity**: Candidate B Isotonic swung **`$0.670M`** (`$175.150M` @ `0.077` vs `$174.480M` @ `0.076`), and Candidate C Isotonic swung **`$0.915M`** (`$174.620M` @ `0.076923` vs `$175.535M` @ `0.075`). **We explicitly do NOT select Isotonic for Candidate C based on a single validation loss realization.**

---

## 5. Fold Stability, Optimism Bias & 60/40 Sensitivity

### 5.1 Outer-Fold Threshold Stability (Nested 5×5 CV)
- **Candidate B:**
  - Raw `t_k*`: `[0.465, 0.465, 0.465, 0.450, 0.465]` (median `0.465`, std `0.00671`).
  - **Platt `t_k*`:** `[0.0770, 0.076923, 0.076923, 0.0750, 0.0770]` (**median `0.076923`**, std **`0.00088`**, slope range `1.0112–1.0231`).
  - Isotonic `t_k*`: `[0.0790, 0.0730, 0.0790, 0.0740, 0.0770]` (median `0.0770`, std **`0.00279`** — **3.2× wider** threshold jitter than Platt!).
- **Candidate C:**
  - Raw `t_k*`: `[0.465, 0.465, 0.465, 0.465, 0.465]` (median `0.465`, std `0.00000`).
  - **Platt `t_k*`:** `[0.0770, 0.076923, 0.0780, 0.0750, 0.0770]` (**median `0.0770`**, std `0.00109`, slope range `1.0049–1.0160`).
  - Isotonic `t_k*`: `[0.0770, 0.076923, 0.076923, 0.0760, 0.0760]` (median `0.076923`, std `0.00052`, with 1–3 flat ties per fold).

*Visual:* [`25_remediation_threshold_loss_and_fold_stability.png`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/reports/step6_remediation_v1/figures/25_remediation_threshold_loss_and_fold_stability.png)

### 5.2 Optimism-Bias Quantification (Train-Side: Nested 5×5 OOF vs Naive In-Sample)

| Candidate | Method | In-Sample \$/App | Nested OOF \$/App | **Optimism Δ (\$/App)** | Train-Scaled Δ (\$M) | **Brier Δ (Nest−InS)** | **LogLoss Δ (Nest−InS)** | **ECE Q-10 Δ** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Candidate B | Raw | `$2,864.46` | `$2,866.21` | `+$1.75` | `+$0.43M` | `0.000000` | `0.000000` | `0.000000` |
| **Candidate B** | **Platt** | `$2,862.96` | `$2,865.98` | **`+$3.03`** | **`+$0.75M`** | **`+0.000002`** | **`+0.000006`** | **`-0.000025`** |
| Candidate B | Isotonic | `$2,862.94` | `$2,866.23` | `+$3.29` | `+$0.81M` | `+0.000099` | `+0.000820` | `+0.000401` |
| Candidate C | Raw | `$2,879.22` | `$2,879.22` | `$0.00` | `$0.00M` | `0.000000` | `0.000000` | `0.000000` |
| **Candidate C** | **Platt** | `$2,878.65` | `$2,882.26` | **`+$3.62`** | **`+$0.89M`** | **`+0.000002`** | **`+0.000007`** | **`+0.000045`** |
| Candidate C | Isotonic | `$2,877.87` | `$2,883.00` | `+$5.12` | `+$1.26M` | `+0.000086` | `+0.000768` | `+0.000271` |

- **In-sample calibration bias is far larger for Isotonic** (~**43–50×** larger Brier optimism, ~**118–127×** larger Log Loss optimism, and naive in-sample equal-width ECE collapses to `~5e-18` by construction).
- **In-sample threshold-selection optimism** was `+$3.03–$3.62/applicant` (`+$0.75–$0.89M` across `N = 246,008`) for Platt and `+$3.29–$5.12/applicant` (`+$0.81–$1.26M`) for Isotonic—modest in percentage terms (`~0.11–0.18%`), yet meaningful and cleanly corrected.
- **Note on `Val − Nested OOF` difference (`-$18` to `-$44/applicant`):** Untouched validation exhibits lower per-applicant loss because the final Step 5.1 LightGBM models were trained on **100% of training rows (`246,008`)**, achieving `ROC-AUC = 0.76810` (B) / `0.76599` (C), versus ~`80%` (`~196,806` rows) per CV fold (`ROC-AUC = 0.76252` B / `0.76041` C). This reflects sample-size gain on the base model, not reverse calibration bias.

*Visual:* [`26_remediation_optimism_bias_comparison.png`](file:///C:/Users/Alka/OneDrive/Desktop/Credit%20Risk%20Analytics%20%26%20Prediction/reports/step6_remediation_v1/figures/26_remediation_optimism_bias_comparison.png)

### 5.3 Separate 60/40 Holdout Sensitivity Diagnostic
A disjoint 60% calibrator-fit (`147,604` rows) / 40% threshold-select (`98,404` rows) split produced closely aligned probability calibration (`Val Brier`: Platt `0.067229` B / `0.067320` C vs final fit `0.067230` B / `0.067321` C), with slightly noisier threshold picks from using only 40% of train (`Platt`: `0.073` B → `$174.790M`, `0.075` C → `$175.425M`; `Raw`: `0.450` B → `$174.910M`, `0.455` C → `$175.555M`). This confirms **nested 5×5 cross-fitting yields tighter, more stable thresholds** closer to the analytical Bayes optimum.

---

## 6. Verification, Reproducibility & SHA-256 Immutability

- **Automated test suite:** `scripts/step6/test_step6_remediation_v1.py` — **13 / 13 tests PASSED** (run under `C:\Users\Alka\anaconda3\python.exe`):
  1. `test_01_protected_artifacts_sha256_immutable` — Verified `59/59` protected existing files match pre-run, post-run, and live disk SHA-256 digests (`0` modified, `0` missing, `0` added).
  2. `test_02_generated_pipeline_artifacts_exist_and_match_manifest` — All generated artifacts exist, are non-empty, and match manifest SHA-256 hashes.
  3. `test_03_id_and_target_alignment` — Zero duplicates, zero train/val overlap, exact `SK_ID_CURR` & `TARGET` order match across B & C (OOF & Val).
  4. `test_04_probability_hygiene_and_fold_coverage` — All raw, nested, and val probabilities finite, no NaNs, in `[0, 1]`; complete fold coverage `{1..5}`.
  5. `test_05_feature_governance_and_inference_parity` — B=`180` feat, C=`177` feat, `max_abs_diff = 0.00e+00 <= 1e-12` against Step 5.1 saved val parquets.
  6. `test_06_vectorized_loss_matches_sklearn` — Exact equality with `sklearn.metrics.confusion_matrix` including exact tie boundaries.
  7. `test_07_platt_sign_check_and_negative_slope_guard` — All `66/66` real checks positive slope & ROC-AUC preserved (`0.00e+00`); synthetic negative-slope test confirms guard suppresses preservation assertion and warns.
  8. `test_08_isotonic_monotonicity` — All final and outer-fold Isotonic calibrators verified non-decreasing.
  9. `test_09_validation_label_mutation_invariance` — Inverting `y_val` produces bit-identical calibrators and thresholds.
  10. `test_10_outer_fold_isolation_invariant` — Inverting all `outer_va_1` labels leaves inner OOF predictions, `t_1*`, and outer-fold-1 calibrator bit-identical and exact-matched to saved diagnostics.
  11. `test_11_reproducibility_determinism` — Full Candidate B nested 5×5 re-run produces bit-identical arrays vs saved parquet.
  12. `test_12_threshold_csv_arithmetic_consistency` — Every CSV row satisfies `TN+FP+FN+TP == N` and exact `precision`/`recall`/`f1`/`expected_loss` arithmetic.
  13. `test_13_holdout_6040_diagnostic_consistency` — `N_CalFit_60pct + N_ThreshSelect_40pct == 246,008` for every row.

---

## 7. Remaining Limitations & Recommended Next Steps (Separate Approved Follow-Up)

1. **Upstream Base-Model Nested Independence:** To achieve complete end-to-end nested independence across preprocessing, base-model training, calibration, and thresholding, future pipeline versions (outside this no-retraining task) should persist base-model fold IDs or wrap preprocessing + LightGBM + calibration + thresholding inside one unified outer CV.
2. **Replace Illustrative Costs:** Replace `COST_FN = $60,000` / `COST_FP = $5,000` with loan-level `AMT_CREDIT`, collateral-adjusted LGD, EAD, and net-interest-margin opportunity-cost estimates before any operational cutoff setting.
3. **Downstream Scorecard & Policy Refresh (Not Done Here):** Existing `models/step6/` and `reports/step6/` files (including `step6_scorecard_policy_shap.py` and `step6_credit_score_methodology.md`, which also contains a minor rounded typo `430.082397` vs `430.082899`) were preserved untouched. Any update to adopt `step6_remediation_v1` calibrators and the `0.076923` Bayes/nested cutoff into a versioned scorecard/policy should be performed as a separate approved step.
4. **Open Pre-Production Governance Gates:** Fair-lending legal review (including `12 CFR § 1002.6(b)(2)` age-feature treatment if using Candidate B, indirect proxy monitoring, and unobserved protected-class limits), adversarial/drift monitoring, and model-risk validation remain mandatory prerequisites prior to any live lending consideration.
