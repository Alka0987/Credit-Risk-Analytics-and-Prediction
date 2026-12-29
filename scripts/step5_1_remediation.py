"""
Credit Risk Analytics & Prediction - Step 5.1: Controlled Candidate Analysis & Reproducibility
Author: Independent Model Risk & Fair Lending Governance

Evaluates:
- Candidate A: Existing Step 5 LightGBM Champion (models/step5/lightgbm_tuned.joblib, 181 features)
- Candidate B: LightGBM without NAME_FAMILY_STATUS_TE (180 features)
- Candidate C: LightGBM without NAME_FAMILY_STATUS_TE and age-related features
               {AGE_YEARS, DAYS_BIRTH, EMPLOYED_TO_AGE_RATIO} (177 features)

Preservation & Governance:
- Does NOT overwrite any Step 4 or Step 5 artifact.
- Saves all new Step 5.1 models, OOF predictions, validation predictions, feature lists,
  and metadata to models/step5_1/.
- Derives decision thresholds strictly from training OOF predictions (zero validation leakage).
"""

import os
import re
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction"
COST_FN = 60000.0
COST_FP = 5000.0
RANDOM_STATE = 42
N_SPLITS = 5


def compute_cost_curve(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        costs.append(float(fn * COST_FN + fp * COST_FP))
    costs = np.array(costs)
    best_idx = int(np.argmin(costs))
    return {
        "thresholds": [float(x) for x in thresholds],
        "costs": [float(x) for x in costs],
        "best_threshold": float(thresholds[best_idx]),
        "min_cost": float(costs[best_idx]),
    }


def evaluate_candidate(name, y_val, probs, threshold, demo_val):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
    roc = float(roc_auc_score(y_val, probs))
    pr = float(average_precision_score(y_val, probs))
    gini = float(2.0 * roc - 1.0)
    rec = float(recall_score(y_val, preds))
    prec = float(precision_score(y_val, preds))
    f1 = float(f1_score(y_val, preds))
    loss_dollars = float(fn * COST_FN + fp * COST_FP)
    loss_m = loss_dollars / 1e6

    df = demo_val.copy()
    df["y_pred"] = preds
    df["approved"] = (df["y_pred"] == 0).astype(int)

    # Gender fairness (F, M, XNA)
    f_sub = df[df["CODE_GENDER"] == "F"]
    m_sub = df[df["CODE_GENDER"] == "M"]
    f_app = float(f_sub["approved"].mean())
    m_app = float(m_sub["approved"].mean())
    air_gender = float(m_app / f_app)

    f_tn, f_fp, f_fn, f_tp = confusion_matrix(f_sub["TARGET"], f_sub["y_pred"], labels=[0, 1]).ravel()
    m_tn, m_fp, m_fn, m_tp = confusion_matrix(m_sub["TARGET"], m_sub["y_pred"], labels=[0, 1]).ravel()
    f_tpr = float(f_tp / (f_tp + f_fn))
    m_tpr = float(m_tp / (m_tp + m_fn))
    f_fpr = float(f_fp / (f_fp + f_tn))
    m_fpr = float(m_fp / (m_fp + m_tn))

    # Age 62+ fairness
    s62 = df[df["age_years"] >= 62]
    u62 = df[df["age_years"] < 62]
    app_62p = float(s62["approved"].mean())
    app_u62 = float(u62["approved"].mean())
    tn62, fp62, fn62, tp62 = confusion_matrix(s62["TARGET"], s62["y_pred"], labels=[0, 1]).ravel()
    tpr_62p = float(tp62 / (tp62 + fn62))
    fpr_62p = float(fp62 / (fp62 + tn62))

    # Marital status approval spread
    ms_rates = df.groupby("NAME_FAMILY_STATUS")["approved"].mean()
    ms_min = float(ms_rates.min())
    ms_max = float(ms_rates.max())
    ms_air_min_max = float(ms_min / ms_max)
    ms_spread_pp = float((ms_max - ms_min) * 100.0)

    return {
        "Candidate": name,
        "Threshold": float(threshold),
        "Val_ROC_AUC": roc,
        "Val_PR_AUC": pr,
        "Val_Gini": gini,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Recall": rec,
        "Precision": prec,
        "F1": f1,
        "Expected_Loss_Dollars": loss_dollars,
        "Expected_Loss_M": loss_m,
        "Gender_Female_Approval": f_app,
        "Gender_Male_Approval": m_app,
        "Gender_AIR_M_vs_F": air_gender,
        "Gender_Female_TPR": f_tpr,
        "Gender_Male_TPR": m_tpr,
        "Gender_TPR_Gap_pp": float((m_tpr - f_tpr) * 100.0),
        "Gender_Female_FPR": f_fpr,
        "Gender_Male_FPR": m_fpr,
        "Gender_FPR_Gap_pp": float((m_fpr - f_fpr) * 100.0),
        "Age_62plus_Approval": app_62p,
        "Age_Under62_Approval": app_u62,
        "Age_62plus_TPR": tpr_62p,
        "Age_62plus_FPR": fpr_62p,
        "Marital_Min_Approval": ms_min,
        "Marital_Max_Approval": ms_max,
        "Marital_Spread_pp": ms_spread_pp,
        "Marital_Min_Max_AIR": ms_air_min_max,
    }


def run_oof_and_fit(X_train, y_train, X_val, params):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(X_train), dtype=np.float64)
    fold_rocs = []
    fold_prs = []

    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        preds = clf.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = preds
        fold_rocs.append(float(roc_auc_score(y_train.iloc[va_idx], preds)))
        fold_prs.append(float(average_precision_score(y_train.iloc[va_idx], preds)))
    cv_time = time.time() - t0

    oof_curve = compute_cost_curve(y_train, oof_probs)
    p_star = oof_curve["best_threshold"]

    t1 = time.time()
    final_clf = lgb.LGBMClassifier(**params)
    final_clf.fit(X_train, y_train)
    fit_time = time.time() - t1
    val_probs = final_clf.predict_proba(X_val)[:, 1]

    return {
        "model": final_clf,
        "oof_probs": oof_probs,
        "val_probs": val_probs,
        "cv_mean_roc": float(np.mean(fold_rocs)),
        "cv_std_roc": float(np.std(fold_rocs)),
        "cv_mean_pr": float(np.mean(fold_prs)),
        "cv_std_pr": float(np.std(fold_prs)),
        "oof_curve": oof_curve,
        "p_star": p_star,
        "cv_time_sec": float(cv_time),
        "fit_time_sec": float(fit_time),
    }


def main():
    out_dir = os.path.join(BASE_DIR, "models", "step5_1")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading processed datasets...")
    data_dir = os.path.join(BASE_DIR, "data", "processed")
    X_train_raw = pd.read_parquet(os.path.join(data_dir, "train_processed.parquet"))
    X_val_raw = pd.read_parquet(os.path.join(data_dir, "val_processed.parquet"))
    y_train_df = pd.read_parquet(os.path.join(data_dir, "train_target.parquet"))
    y_val_df = pd.read_parquet(os.path.join(data_dir, "val_target.parquet"))
    y_train = y_train_df["TARGET"]
    y_val = y_val_df["TARGET"]

    clean_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", c) for c in X_train_raw.columns]
    X_train_raw.columns = clean_cols
    X_val_raw.columns = clean_cols

    # Base Step 5 181-feature matrix (CODE_GENDER_M removed)
    gender_cols = [c for c in X_train_raw.columns if "gender" in c.lower() or "sex" in c.lower()]
    cols_181 = [c for c in X_train_raw.columns if c not in gender_cols]
    X_train_A = X_train_raw[cols_181]
    X_val_A = X_val_raw[cols_181]

    # Demographic lookup for fairness metrics
    raw_demo = pd.read_csv(
        os.path.join(BASE_DIR, "home-credit-default-risk", "application_train.csv"),
        usecols=["SK_ID_CURR", "CODE_GENDER", "DAYS_BIRTH", "NAME_FAMILY_STATUS"],
    )
    demo_val = y_val_df.merge(raw_demo, on="SK_ID_CURR", how="inner")
    demo_val["age_years"] = -demo_val["DAYS_BIRTH"] / 365.25

    # Load Step 5 hyperparameters & Candidate A
    with open(os.path.join(BASE_DIR, "models", "step5", "best_hyperparameters.json"), "r") as f:
        s5_hp = json.load(f)
    lgb_params = s5_hp["LightGBM_Tuned"]["params"]
    s5_threshold = float(s5_hp["Calibrated_Thresholds"]["LightGBM_Threshold"])

    print("Evaluating Candidate A (existing Step 5 LightGBM, 181 features, no retraining)...")
    model_A = joblib.load(os.path.join(BASE_DIR, "models", "step5", "lightgbm_tuned.joblib"))
    val_probs_A = model_A.predict_proba(X_val_A)[:, 1]
    pd.DataFrame({
        "SK_ID_CURR": y_val_df["SK_ID_CURR"],
        "TARGET": y_val.values,
        "y_prob": val_probs_A,
        "y_pred": (val_probs_A >= s5_threshold).astype(int),
    }).to_parquet(os.path.join(out_dir, "candidate_a_val_predictions.parquet"), index=False)

    res_A = evaluate_candidate("Candidate_A_Step5_LightGBM_181feat", y_val, val_probs_A, s5_threshold, demo_val)
    res_A["Num_Features"] = len(cols_181)
    res_A["CV_Mean_ROC_AUC"] = 0.7627756806903865  # From reports/step5_cross_validation_results.csv
    res_A["CV_Mean_PR_AUC"] = 0.24652603927071484
    res_A["OOF_Min_Loss_M"] = np.nan  # Original OOF array not persisted in Step 5
    res_A["OOF_Persisted"] = False

    # Candidate B: Drop NAME_FAMILY_STATUS_TE (180 features)
    drop_B = ["NAME_FAMILY_STATUS_TE"]
    cols_B = [c for c in cols_181 if c not in drop_B]
    print(f"Training & evaluating Candidate B (no NAME_FAMILY_STATUS_TE, {len(cols_B)} features)...")
    out_B = run_oof_and_fit(X_train_A[cols_B], y_train, X_val_A[cols_B], lgb_params)
    joblib.dump(out_B["model"], os.path.join(out_dir, "lightgbm_candidate_b_no_marital.joblib"))
    pd.DataFrame({
        "SK_ID_CURR": y_train_df["SK_ID_CURR"],
        "TARGET": y_train.values,
        "oof_prob": out_B["oof_probs"],
    }).to_parquet(os.path.join(out_dir, "candidate_b_oof_predictions.parquet"), index=False)
    pd.DataFrame({
        "SK_ID_CURR": y_val_df["SK_ID_CURR"],
        "TARGET": y_val.values,
        "y_prob": out_B["val_probs"],
        "y_pred": (out_B["val_probs"] >= out_B["p_star"]).astype(int),
    }).to_parquet(os.path.join(out_dir, "candidate_b_val_predictions.parquet"), index=False)

    res_B = evaluate_candidate("Candidate_B_No_Marital_180feat", y_val, out_B["val_probs"], out_B["p_star"], demo_val)
    res_B["Num_Features"] = len(cols_B)
    res_B["CV_Mean_ROC_AUC"] = out_B["cv_mean_roc"]
    res_B["CV_Mean_PR_AUC"] = out_B["cv_mean_pr"]
    res_B["OOF_Min_Loss_M"] = out_B["oof_curve"]["min_cost"] / 1e6
    res_B["OOF_Persisted"] = True

    # Candidate C: Drop NAME_FAMILY_STATUS_TE + age-related features (177 features)
    drop_C = ["NAME_FAMILY_STATUS_TE", "AGE_YEARS", "DAYS_BIRTH", "EMPLOYED_TO_AGE_RATIO"]
    cols_C = [c for c in cols_181 if c not in drop_C]
    print(f"Training & evaluating Candidate C (no marital + no age-related features, {len(cols_C)} features)...")
    out_C = run_oof_and_fit(X_train_A[cols_C], y_train, X_val_A[cols_C], lgb_params)
    joblib.dump(out_C["model"], os.path.join(out_dir, "lightgbm_candidate_c_no_marital_no_age.joblib"))
    pd.DataFrame({
        "SK_ID_CURR": y_train_df["SK_ID_CURR"],
        "TARGET": y_train.values,
        "oof_prob": out_C["oof_probs"],
    }).to_parquet(os.path.join(out_dir, "candidate_c_oof_predictions.parquet"), index=False)
    pd.DataFrame({
        "SK_ID_CURR": y_val_df["SK_ID_CURR"],
        "TARGET": y_val.values,
        "y_prob": out_C["val_probs"],
        "y_pred": (out_C["val_probs"] >= out_C["p_star"]).astype(int),
    }).to_parquet(os.path.join(out_dir, "candidate_c_val_predictions.parquet"), index=False)

    res_C = evaluate_candidate("Candidate_C_No_Marital_No_Age_177feat", y_val, out_C["val_probs"], out_C["p_star"], demo_val)
    res_C["Num_Features"] = len(cols_C)
    res_C["CV_Mean_ROC_AUC"] = out_C["cv_mean_roc"]
    res_C["CV_Mean_PR_AUC"] = out_C["cv_mean_pr"]
    res_C["OOF_Min_Loss_M"] = out_C["oof_curve"]["min_cost"] / 1e6
    res_C["OOF_Persisted"] = True

    comp_df = pd.DataFrame([res_A, res_B, res_C])
    comp_path = os.path.join(BASE_DIR, "reports", "step5_1_candidate_comparison.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"Saved {comp_path}")

    with open(os.path.join(out_dir, "feature_lists.json"), "w", encoding="utf-8") as f:
        json.dump({
            "Candidate_A_features_181": cols_181,
            "Candidate_B_dropped": drop_B,
            "Candidate_B_features_180": cols_B,
            "Candidate_C_dropped": drop_C,
            "Candidate_C_features_177": cols_C,
        }, f, indent=2)

    metadata = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "joblib": joblib.__version__,
        },
        "loss_assumptions_illustrative": {
            "COST_FN": COST_FN,
            "COST_FP": COST_FP,
            "loss_ratio": 12.0,
        },
        "cv_config": {
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "hyperparameters": lgb_params,
        "candidates": [res_A, res_B, res_C],
        "oof_curves": {
            "Candidate_B": out_B["oof_curve"],
            "Candidate_C": out_C["oof_curve"],
        },
    }
    with open(os.path.join(out_dir, "step5_1_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== CANDIDATE COMPARISON SUMMARY ===")
    cols_show = [
        "Candidate", "Num_Features", "Threshold", "CV_Mean_ROC_AUC",
        "Val_ROC_AUC", "Val_PR_AUC", "Recall", "Precision", "F1",
        "Expected_Loss_M", "Gender_AIR_M_vs_F", "Age_62plus_Approval", "Marital_Spread_pp"
    ]
    print(comp_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
