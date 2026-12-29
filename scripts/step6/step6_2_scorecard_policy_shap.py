"""
Credit Risk Analytics & Prediction - Step 6 (Phase 2):
Credit Scorecard (PDO), Risk Segmentation, Lending Decision Policy, Candidate Comparison & SHAP Explainability
Saves all outputs strictly under models/step6_2/, data/processed/step6_2/, and reports/step6_2/.
Preserves all Step 4, Step 5, and Step 5.1 artifacts untouched.
"""

import os
import re
import json
import math
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction"
COST_FN = 60000.0
COST_FP = 5000.0

# PDO Scorecard Parameters (anchored to OOF Platt-calibrated PD)
BASE_SCORE = 600.0
BASE_ODDS = 19.0  # Good:Bad = 19:1 corresponds to Calibrated PD = 5.00%
PDO = 40.0        # +40 points doubles Good:Bad odds (halves default odds)
FACTOR = PDO / math.log(2.0)
OFFSET = BASE_SCORE - FACTOR * math.log(BASE_ODDS)
SCORE_MIN = 300
SCORE_MAX = 900


def pd_to_score(pd_arr):
    pd_clip = np.clip(pd_arr, 1e-6, 1.0 - 1e-6)
    odds_good_bad = (1.0 - pd_clip) / pd_clip
    raw_score = OFFSET + FACTOR * np.log(odds_good_bad)
    return np.clip(np.rint(raw_score), SCORE_MIN, SCORE_MAX).astype(int), raw_score


def assign_risk_band(pd_arr):
    bands = np.empty(len(pd_arr), dtype=object)
    bands[pd_arr < 0.05] = "Low Risk (<5% PD)"
    bands[(pd_arr >= 0.05) & (pd_arr < 0.10)] = "Moderate Risk (5-10% PD)"
    bands[(pd_arr >= 0.10) & (pd_arr < 0.20)] = "High Risk (10-20% PD)"
    bands[pd_arr >= 0.20] = "Very High Risk (>=20% PD)"
    return bands


def assign_policy_decision(df_feat, pd_arr):
    """
    Illustrative 3-way underwriting policy framework:
    - Approve: Calibrated PD < 6.0% AND low uncertainty/exposure triggers
    - Manual Review: 6.0% <= Calibrated PD < 11.0%, OR (PD < 6.0% with high uncertainty/exposure)
    - Reject (Adverse Action Candidate): Calibrated PD >= 11.0%
    """
    ext_missing_cnt = (
        df_feat["EXT_SOURCE_1_IS_MISSING"].values
        + (df_feat["EXT_SOURCE_2"].isna().astype(int).values if "EXT_SOURCE_2" in df_feat else 0)
    )
    high_credit = df_feat["AMT_CREDIT"].values > 1000000.0
    high_uncertainty = (df_feat["EXT_SOURCE_1_IS_MISSING"].values == 1) & (df_feat["PAYMENT_RATE"].values > 0.08)

    decisions = np.empty(len(pd_arr), dtype=object)
    reasons = np.empty(len(pd_arr), dtype=object)

    for i in range(len(pd_arr)):
        p = pd_arr[i]
        if p >= 0.11:
            decisions[i] = "Reject"
            reasons[i] = "Calibrated PD >= 11.0% (illustrative reject boundary)"
        elif p >= 0.06:
            decisions[i] = "Manual Review"
            reasons[i] = "Illustrative manual-review band: calibrated PD [6.0%, 11.0%)"
        else:
            if high_credit[i]:
                decisions[i] = "Manual Review"
                reasons[i] = "Low PD (<6.0%) escalated: high exposure (AMT_CREDIT > $1M)"
            elif high_uncertainty[i]:
                decisions[i] = "Manual Review"
                reasons[i] = "Low PD (<6.0%) escalated: missing EXT_SOURCE_1 & high PAYMENT_RATE"
            else:
                decisions[i] = "Approve"
                reasons[i] = "Calibrated PD < 6.0% & standard verification passed"
    return decisions, reasons


def main():
    m6_dir = os.path.join(BASE_DIR, "models", "step6_2")
    d6_dir = os.path.join(BASE_DIR, "data", "processed", "step6_2")
    r6_dir = os.path.join(BASE_DIR, "reports", "step6_2")
    fig6_dir = os.path.join(r6_dir, "figures")

    # Load feature lists, models, calibrated validation predictions
    with open(os.path.join(BASE_DIR, "models", "step5_1", "feature_lists.json"), "r") as f:
        feat_lists = json.load(f)
    cols_B = feat_lists["Candidate_B_features_180"]
    cols_C = feat_lists["Candidate_C_features_177"]

    model_B = joblib.load(os.path.join(BASE_DIR, "models", "step5_1", "lightgbm_candidate_b_no_marital.joblib"))
    model_C = joblib.load(os.path.join(BASE_DIR, "models", "step5_1", "lightgbm_candidate_c_no_marital_no_age.joblib"))
    platt_B = joblib.load(os.path.join(BASE_DIR, "models", "step6_remediation_v1", "candidate_b_platt_final.joblib"))
    platt_C = joblib.load(os.path.join(BASE_DIR, "models", "step6_remediation_v1", "candidate_c_platt_final.joblib"))
    val_B = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "step6_remediation_v1", "candidate_b_val_calibrated_v1.parquet"))
    val_C = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "step6_remediation_v1", "candidate_c_val_calibrated_v1.parquet"))
    oof_B = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "step6_remediation_v1", "candidate_b_nested_oof_predictions.parquet"))
    oof_C = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "step6_remediation_v1", "candidate_c_nested_oof_predictions.parquet"))
    # Step 6.2 aliases for remediation v1 calibrated probabilities
    for _df in (val_B, val_C):
        _df["platt_pd"] = _df["platt_pd_final"]
    for _df in (oof_B, oof_C):
        _df["oof_platt_pd"] = _df["nested_oof_platt_pd"]

    X_val_raw = pd.read_parquet(os.path.join(BASE_DIR, "data", "processed", "val_processed.parquet"))
    clean_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", c) for c in X_val_raw.columns]
    X_val_clean = X_val_raw.copy()
    X_val_clean.columns = clean_cols

    raw_demo = pd.read_csv(
        os.path.join(BASE_DIR, "home-credit-default-risk", "application_train.csv"),
        usecols=["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "NAME_FAMILY_STATUS"],
    )

    # 1. Score all validation and OOF rows using PDO scorecard
    score_B, raw_score_B = pd_to_score(val_B["platt_pd"].values)
    score_C, raw_score_C = pd_to_score(val_C["platt_pd"].values)
    oof_score_B, _ = pd_to_score(oof_B["oof_platt_pd"].values)

    val_B["risk_score"] = score_B
    val_B["raw_score_unclipped"] = raw_score_B
    val_B["risk_band"] = assign_risk_band(val_B["platt_pd"].values)
    dec_B, rsn_B = assign_policy_decision(X_val_clean, val_B["platt_pd"].values)
    val_B["policy_decision"] = dec_B
    val_B["policy_reason"] = rsn_B

    val_C["risk_score"] = score_C
    val_C["raw_score_unclipped"] = raw_score_C
    val_C["risk_band"] = assign_risk_band(val_C["platt_pd"].values)
    dec_C, rsn_C = assign_policy_decision(X_val_clean, val_C["platt_pd"].values)
    val_C["policy_decision"] = dec_C
    val_C["policy_reason"] = rsn_C

    val_B_demo = val_B.merge(raw_demo, on="SK_ID_CURR", how="inner")
    val_B_demo["age_years"] = -val_B_demo["DAYS_BIRTH"] / 365.25
    val_C_demo = val_C.merge(raw_demo, on="SK_ID_CURR", how="inner")
    val_C_demo["age_years"] = -val_C_demo["DAYS_BIRTH"] / 365.25

    val_B_demo.to_parquet(os.path.join(d6_dir, "candidate_b_scorecard_policy_val.parquet"), index=False)
    val_C_demo.to_parquet(os.path.join(d6_dir, "candidate_c_scorecard_policy_val.parquet"), index=False)

    print("=== 1. SCORE DISTRIBUTION & VALIDATION BANDS (CANDIDATE B) ===")
    print(f"Score range (clipped 300-900): min={score_B.min()}, max={score_B.max()}, mean={score_B.mean():.2f}, median={np.median(score_B):.1f}")
    print(f"Unclipped score range: min={raw_score_B.min():.1f}, max={raw_score_B.max():.1f}")

    band_order = [
        "Low Risk (<5% PD)",
        "Moderate Risk (5-10% PD)",
        "High Risk (10-20% PD)",
        "Very High Risk (>=20% PD)",
    ]
    band_rows = []
    total_bad = int(val_B["TARGET"].sum())
    for b in band_order:
        sub = val_B[val_B["risk_band"] == b]
        n = len(sub)
        bads = int(sub["TARGET"].sum())
        goods = n - bads
        def_rate = bads / n
        mean_pd = float(sub["platt_pd"].mean())
        s_min, s_max = int(sub["risk_score"].min()), int(sub["risk_score"].max())
        # Expected loss if approved (bads * 60k) vs if declined (goods * 5k)
        loss_if_approve_m = bads * COST_FN / 1e6
        loss_if_reject_m = goods * COST_FP / 1e6
        band_rows.append({
            "Risk_Band": b,
            "Score_Range": f"{s_min}-{s_max}",
            "Count": n,
            "Share_Pct": n / len(val_B) * 100,
            "Defaults": bads,
            "Non_Defaults": goods,
            "Observed_Default_Rate_Pct": def_rate * 100,
            "Mean_Calibrated_PD_Pct": mean_pd * 100,
            "Share_of_Total_Defaults_Pct": bads / total_bad * 100,
            "Loss_If_Approved_M": loss_if_approve_m,
            "Loss_If_Rejected_M": loss_if_reject_m,
        })
    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(os.path.join(r6_dir, "step6_risk_segmentation_candidate_b.csv"), index=False)
    print(band_df.to_string(index=False))

    # Also check Candidate C bands for comparison
    band_rows_c = []
    for b in band_order:
        sub = val_C[val_C["risk_band"] == b]
        n = len(sub)
        bads = int(sub["TARGET"].sum())
        band_rows_c.append({
            "Risk_Band": b,
            "Count": n,
            "Share_Pct": n / len(val_C) * 100,
            "Observed_Default_Rate_Pct": bads / n * 100,
            "Mean_Calibrated_PD_Pct": float(sub["platt_pd"].mean()) * 100,
        })
    pd.DataFrame(band_rows_c).to_csv(os.path.join(r6_dir, "step6_risk_segmentation_candidate_c.csv"), index=False)

    print("\n=== 2. ILLUSTRATIVE LENDING DECISION POLICY OUTCOMES (CANDIDATE B & C) ===")
    policy_summary = {}
    for cname, vdf in [("Candidate_B", val_B_demo), ("Candidate_C", val_C_demo)]:
        prows = []
        for d in ["Approve", "Manual Review", "Reject"]:
            sub = vdf[vdf["policy_decision"] == d]
            n = len(sub)
            bads = int(sub["TARGET"].sum())
            goods = n - bads
            prows.append({
                "Decision": d,
                "Count": n,
                "Share_Pct": n / len(vdf) * 100,
                "Defaults": bads,
                "Non_Defaults": goods,
                "Observed_Default_Rate_Pct": bads / n * 100 if n > 0 else 0.0,
                "Mean_PD_Pct": float(sub["platt_pd"].mean()) * 100 if n > 0 else 0.0,
                "Score_Min": int(sub["risk_score"].min()) if n > 0 else 0,
                "Score_Max": int(sub["risk_score"].max()) if n > 0 else 0,
            })
        pdf = pd.DataFrame(prows)
        pdf.to_csv(os.path.join(r6_dir, f"step6_policy_outcomes_{cname.lower()}.csv"), index=False)
        print(f"\n--- {cname} Policy Buckets ---")
        print(pdf.to_string(index=False))

        # Check auto-approve gender AIR & 62+ rate and non-reject (Approve + Manual Review) rates
        for mode_name, app_mask in [
            ("Auto-Approve Only", vdf["policy_decision"] == "Approve"),
            ("Approve + Manual Review (Non-Reject)", vdf["policy_decision"] != "Reject"),
        ]:
            f_rate = float(app_mask[vdf["CODE_GENDER"] == "F"].mean())
            m_rate = float(app_mask[vdf["CODE_GENDER"] == "M"].mean())
            e62_rate = float(app_mask[vdf["age_years"] >= 62].mean())
            u62_rate = float(app_mask[vdf["age_years"] < 62].mean())
            print(f"  {mode_name}: F={f_rate:.2%}, M={m_rate:.2%}, AIR={m_rate/f_rate:.2%}, Age62+={e62_rate:.2%}, <62={u62_rate:.2%}")
        policy_summary[cname] = prows

    # 3. Candidate B vs Candidate C comparison using remediation v1
    with open(os.path.join(BASE_DIR, "models", "step6_remediation_v1", "remediation_diagnostics_v1.json"), "r", encoding="utf-8") as f:
        diag = json.load(f)

    comp_rows = []
    for cname, vdf, n_feat, key in [
        ("Candidate_B_No_Marital", val_B_demo, 180, "Candidate_B"),
        ("Candidate_C_No_Marital_No_Age", val_C_demo, 177, "Candidate_C"),
    ]:
        candidate_diag = diag["candidates"][key]
        nested = candidate_diag["nested_5x5"]
        nested_platt = nested["pooled_nested_metrics"]["platt"]
        nested_raw = nested["pooled_nested_metrics"]["raw"]
        nested_platt_threshold = nested["threshold_summary"]["platt"]["median"]
        nested_raw_threshold = nested["threshold_summary"]["raw"]["median"]

        val_platt = candidate_diag["untouched_validation"]["platt"]
        val_raw = candidate_diag["untouched_validation"]["raw"]
        vp = val_platt["prob_metrics"]
        vr = val_raw["prob_metrics"]
        vp_cut = val_platt["at_nested_fold_median"]
        vr_cut = val_raw["at_nested_fold_median"]

        pred_cal = (vdf["platt_pd"].values >= nested_platt_threshold).astype(int)
        app_cal = (pred_cal == 0)
        f_app = float(app_cal[vdf["CODE_GENDER"] == "F"].mean())
        m_app = float(app_cal[vdf["CODE_GENDER"] == "M"].mean())
        e62_app = float(app_cal[vdf["age_years"] >= 62].mean())

        comp_rows.append({
            "Candidate": cname,
            "Num_Features": n_feat,
            "Nested_OOF_Platt_ROC_AUC": nested_platt["prob_metrics"]["roc_auc"],
            "Nested_OOF_Platt_PR_AUC": nested_platt["prob_metrics"]["pr_auc"],
            "Nested_OOF_Platt_Brier": nested_platt["prob_metrics"]["brier"],
            "Nested_OOF_Platt_LogLoss": nested_platt["prob_metrics"]["log_loss"],
            "Nested_OOF_Platt_ECE10": nested_platt["prob_metrics"]["ece_equal_width_10"],
            "Validation_Platt_ROC_AUC": vp["roc_auc"],
            "Validation_Platt_PR_AUC": vp["pr_auc"],
            "Validation_Platt_Brier": vp["brier"],
            "Validation_Platt_LogLoss": vp["log_loss"],
            "Validation_Platt_ECE10": vp["ece_equal_width_10"],
            "Validation_Raw_Brier": vr["brier"],
            "Validation_Raw_ECE10": vr["ece_equal_width_10"],
            "Nested_Raw_Cutoff": nested_raw_threshold,
            "Nested_Platt_Cutoff": nested_platt_threshold,
            "Nested_OOF_Platt_Expected_Loss_M": nested_platt["thresh_metrics_nested_fold_t"]["expected_loss_m"],
            "Nested_OOF_Platt_Precision": nested_platt["thresh_metrics_nested_fold_t"]["precision"],
            "Nested_OOF_Platt_Recall": nested_platt["thresh_metrics_nested_fold_t"]["recall"],
            "Nested_OOF_Platt_F1": nested_platt["thresh_metrics_nested_fold_t"]["f1"],
            "Validation_TN_At_Nested_Platt_Cutoff": vp_cut["tn"],
            "Validation_FP_At_Nested_Platt_Cutoff": vp_cut["fp"],
            "Validation_FN_At_Nested_Platt_Cutoff": vp_cut["fn"],
            "Validation_TP_At_Nested_Platt_Cutoff": vp_cut["tp"],
            "Validation_Platt_Precision": vp_cut["precision"],
            "Validation_Platt_Recall": vp_cut["recall"],
            "Validation_Platt_F1": vp_cut["f1"],
            "Validation_Platt_Expected_Loss_M": vp_cut["expected_loss_m"],
            "Validation_Raw_Expected_Loss_M": vr_cut["expected_loss_m"],
            "Gender_AIR_At_Nested_Platt_Cutoff": m_app / f_app if f_app > 0 else float("nan"),
            "Age_62plus_Approval_At_Nested_Platt_Cutoff": e62_app,
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(r6_dir, "step6_candidate_comparison.csv"), index=False)
    # 4. Plots for Risk Score Distribution & Risk Bands
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.histplot(data=val_B, x="risk_score", hue="TARGET", bins=40, stat="density", common_norm=False,
                 palette={0: "#337AB7", 1: "#D9534F"}, alpha=0.55, ax=ax1)
    ax1.axvline(600, color="#2E7D32", linestyle="--", linewidth=1.8, label="Score 600 (5.0% PD Anchor)")
    ax1.axvline(573, color="#E65100", linestyle=":", linewidth=1.8, label="Score 573 (7.69% Bayes Cutoff)")
    ax1.axvline(551, color="#6A1B9A", linestyle="-.", linewidth=1.6, label="Score 551 (11.0% Reject Floor)")
    ax1.set_title("Candidate B: Internal Risk Score Distribution by Default Status", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Internal Credit Risk Score (PDO: Base 600 @ 5% PD, PDO=40)")
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper left", fontsize=8.5)

    x_b = np.arange(len(band_df))
    bars = ax2.bar(x_b, band_df["Observed_Default_Rate_Pct"], color=["#2E7D32", "#F0AD4E", "#E65100", "#D9534F"], edgecolor="black")
    ax2.plot(x_b, band_df["Mean_Calibrated_PD_Pct"], "ko--", linewidth=2, markersize=6, label="Mean Calibrated PD (%)")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["Low\n(<5%)", "Moderate\n(5-10%)", "High\n(10-20%)", "Very High\n(>=20%)"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Default Rate / Calibrated PD (%)")
    ax2.set_title("Risk Segmentation: Observed Default Rate vs Predicted PD", fontsize=11, fontweight="bold")
    for idx_b, r in band_df.iterrows():
        ax2.text(idx_b, r["Observed_Default_Rate_Pct"] + 0.8, f"{r['Observed_Default_Rate_Pct']:.2f}%\n(n={r['Count']:,})", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(band_df["Observed_Default_Rate_Pct"]) + 6)
    ax2.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig6_dir, "22_score_distribution_and_risk_bands.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. SHAP Explainability on Candidate B (2,500 stratified/random real validation applicants)
    print("\n=== 3. RUNNING TREE-SHAP EXPLAINABILITY ON CANDIDATE B (N=2,500 VALIDATION SAMPLE) ===")
    rng = np.random.RandomState(42)
    sample_idx = np.sort(rng.choice(len(X_val_clean), size=2500, replace=False))
    X_shap = X_val_clean.iloc[sample_idx][cols_B]

    explainer = shap.TreeExplainer(model_B)
    shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    mean_signed_shap = shap_vals.mean(axis=0)
    shap_summary_df = pd.DataFrame({
        "feature": cols_B,
        "mean_abs_shap": mean_abs_shap,
        "mean_signed_shap": mean_signed_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_summary_df.to_csv(os.path.join(r6_dir, "step6_shap_global_importance_candidate_b.csv"), index=False)
    print("Top 15 Global SHAP Features (Candidate B):")
    print(shap_summary_df.head(15).to_string(index=False))

    # Plot SHAP beeswarm & bar chart
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_shap, max_display=15, show=False)
    plt.title("Step 6 Candidate B: TreeSHAP Summary (Top 15 Risk Drivers, N=2,500 Validation)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig6_dir, "23_candidate_b_shap_beeswarm.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Select 3 representative real validation applicants from the 2,500 sample (Approve, Manual Review, Reject)
    val_sub = val_B_demo.iloc[sample_idx].copy()
    val_sub["sample_pos"] = np.arange(len(sample_idx))
    cases = []
    for dec_lbl, sort_asc in [("Approve", True), ("Manual Review", True), ("Reject", False)]:
        pool = val_sub[val_sub["policy_decision"] == dec_lbl]
        if dec_lbl == "Manual Review":
            # pick one near 7.69% PD
            pool = pool.iloc[(pool["platt_pd"] - 0.077).abs().argsort()]
            chosen = pool.iloc[0]
        elif dec_lbl == "Approve":
            pool = pool.iloc[(pool["platt_pd"] - 0.025).abs().argsort()]
            chosen = pool.iloc[0]
        else:
            pool = pool.iloc[(pool["platt_pd"] - 0.22).abs().argsort()]
            chosen = pool.iloc[0]

        spos = int(chosen["sample_pos"])
        sv = shap_vals[spos]
        fv = X_shap.iloc[spos]
        contrib = pd.DataFrame({
            "feature": cols_B,
            "feature_value": fv.values,
            "shap_log_odds": sv,
        })
        top_pos = contrib.sort_values("shap_log_odds", ascending=False).head(5)
        top_neg = contrib.sort_values("shap_log_odds", ascending=True).head(5)
        cases.append({
            "case_type": dec_lbl,
            "SK_ID_CURR": int(chosen["SK_ID_CURR"]),
            "actual_target": int(chosen["TARGET"]),
            "raw_prob": float(chosen["raw_prob"]),
            "calibrated_pd": float(chosen["platt_pd"]),
            "risk_score": int(chosen["risk_score"]),
            "risk_band": str(chosen["risk_band"]),
            "policy_decision": str(chosen["policy_decision"]),
            "policy_reason": str(chosen["policy_reason"]),
            "shap_base_log_odds": float(base_val),
            "shap_sum_log_odds": float(sv.sum()),
            "top_risk_increasing": top_pos.to_dict(orient="records"),
            "top_risk_decreasing": top_neg.to_dict(orient="records"),
        })

    with open(os.path.join(d6_dir, "candidate_b_applicant_shap_cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)

    # Save scorecard configuration
    scorecard_cfg = {
        "preferred_model": "Candidate_B_No_Marital_180feat",
        "model_path": "models/step5_1/lightgbm_candidate_b_no_marital.joblib",
        "calibrator_path": "models/step6_remediation_v1/candidate_b_platt_final.joblib",
        "fallback_model": "Candidate_C_No_Marital_No_Age_177feat",
        "fallback_model_path": "models/step5_1/lightgbm_candidate_c_no_marital_no_age.joblib",
        "fallback_calibrator_path": "models/step6_remediation_v1/candidate_c_platt_final.joblib",
        "pdo_parameters": {
            "base_score": BASE_SCORE,
            "base_good_bad_odds": BASE_ODDS,
            "base_calibrated_pd": 1.0 / (1.0 + BASE_ODDS),
            "pdo": PDO,
            "factor": FACTOR,
            "offset": OFFSET,
            "clip_min": SCORE_MIN,
            "clip_max": SCORE_MAX,
        },
        "risk_bands_calibrated_pd": {
            "Low Risk": "< 0.05 (Score > 600)",
            "Moderate Risk": "[0.05, 0.10) (Score 557-600)",
            "High Risk": "[0.10, 0.20) (Score 510-556)",
            "Very High Risk": ">= 0.20 (Score < 510)",
        },
        "illustrative_decision_policy": {
            "approve": "Calibrated PD < 0.06 (Score >= 590) AND no high-exposure/uncertainty escalation",
            "manual_review": "Calibrated PD in [0.06, 0.11) (Score 551-589) OR escalated low-PD cases",
            "reject": "Calibrated PD >= 0.11 (Score <= 550)",
        },
    }
    with open(os.path.join(m6_dir, "scorecard_config.json"), "w", encoding="utf-8") as f:
        json.dump(scorecard_cfg, f, indent=2)

    print("\nSaved all Step 6 scorecard, policy, comparison, and SHAP outputs.")


if __name__ == "__main__":
    main()







