"""
Credit Risk Analytics & Prediction - Step 6 (Phase 1): Model Verification & OOF Probability Calibration
Saves outputs strictly under models/step6/, data/processed/step6/, and reports/step6/.
Preserves all Step 4, Step 5, and Step 5.1 artifacts untouched.
"""

import os
import re
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction"
COST_FN = 60000.0
COST_FP = 5000.0


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            avg_pred = float(y_prob[mask].mean())
            avg_true = float(y_true[mask].mean())
            ece += (cnt / n) * abs(avg_true - avg_pred)
    return float(ece)


def logit_clip(p, eps=1e-7):
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def fit_platt_logit(oof_prob, y_train):
    """Fit Platt scaling in log-odds space strictly on Training OOF predictions."""
    x_logit = logit_clip(oof_prob).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(x_logit, y_train)
    return lr


def predict_platt_logit(platt_lr, raw_prob):
    x_logit = logit_clip(raw_prob).reshape(-1, 1)
    return platt_lr.predict_proba(x_logit)[:, 1]


def eval_at_threshold(y_true, prob, threshold):
    preds = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    loss_dollars = float(fn * COST_FN + fp * COST_FP)
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "expected_loss_dollars": loss_dollars,
        "expected_loss_m": loss_dollars / 1e6,
    }


def main():
    m6_dir = os.path.join(BASE_DIR, "models", "step6")
    d6_dir = os.path.join(BASE_DIR, "data", "processed", "step6")
    r6_dir = os.path.join(BASE_DIR, "reports", "step6")
    fig6_dir = os.path.join(r6_dir, "figures")
    for d in [m6_dir, d6_dir, r6_dir, fig6_dir]:
        os.makedirs(d, exist_ok=True)

    print("=== 1. MODEL, METADATA & LEAKAGE VERIFICATION ===")
    with open(os.path.join(BASE_DIR, "models", "step5_1", "feature_lists.json"), "r") as f:
        feat_lists = json.load(f)
    with open(os.path.join(BASE_DIR, "models", "step5_1", "step5_1_metadata.json"), "r") as f:
        s51_meta = json.load(f)

    # Load processed matrices & targets
    data_dir = os.path.join(BASE_DIR, "data", "processed")
    X_val_raw = pd.read_parquet(os.path.join(data_dir, "val_processed.parquet"))
    y_train_df = pd.read_parquet(os.path.join(data_dir, "train_target.parquet"))
    y_val_df = pd.read_parquet(os.path.join(data_dir, "val_target.parquet"))

    train_ids = set(y_train_df["SK_ID_CURR"])
    val_ids = set(y_val_df["SK_ID_CURR"])
    id_overlap = len(train_ids & val_ids)
    assert id_overlap == 0, f"Validation leakage detected: overlap={id_overlap}"

    clean_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", c) for c in X_val_raw.columns]
    X_val_clean = X_val_raw.copy()
    X_val_clean.columns = clean_cols

    # Load models
    model_B = joblib.load(os.path.join(BASE_DIR, "models", "step5_1", "lightgbm_candidate_b_no_marital.joblib"))
    model_C = joblib.load(os.path.join(BASE_DIR, "models", "step5_1", "lightgbm_candidate_c_no_marital_no_age.joblib"))

    cols_B = feat_lists["Candidate_B_features_180"]
    cols_C = feat_lists["Candidate_C_features_177"]

    # Strict schema & feature order assertions
    assert model_B.n_features_in_ == 180 and list(model_B.feature_name_) == cols_B, "Candidate B feature mismatch!"
    assert model_C.n_features_in_ == 177 and list(model_C.feature_name_) == cols_C, "Candidate C feature mismatch!"
    assert "NAME_FAMILY_STATUS_TE" not in cols_B and not any("gender" in c.lower() for c in cols_B)
    assert not any(c in cols_C for c in ["NAME_FAMILY_STATUS_TE", "AGE_YEARS", "DAYS_BIRTH", "EMPLOYED_TO_AGE_RATIO"])

    # Load saved Step 5.1 OOF & Val predictions and verify exact model match
    oof_B_df = pd.read_parquet(os.path.join(BASE_DIR, "models", "step5_1", "candidate_b_oof_predictions.parquet"))
    oof_C_df = pd.read_parquet(os.path.join(BASE_DIR, "models", "step5_1", "candidate_c_oof_predictions.parquet"))
    val_B_saved = pd.read_parquet(os.path.join(BASE_DIR, "models", "step5_1", "candidate_b_val_predictions.parquet"))
    val_C_saved = pd.read_parquet(os.path.join(BASE_DIR, "models", "step5_1", "candidate_c_val_predictions.parquet"))

    assert (oof_B_df["SK_ID_CURR"].values == y_train_df["SK_ID_CURR"].values).all()
    assert (oof_C_df["SK_ID_CURR"].values == y_train_df["SK_ID_CURR"].values).all()
    assert (val_B_saved["SK_ID_CURR"].values == y_val_df["SK_ID_CURR"].values).all()

    val_prob_B = model_B.predict_proba(X_val_clean[cols_B])[:, 1]
    val_prob_C = model_C.predict_proba(X_val_clean[cols_C])[:, 1]

    diff_B = float(np.max(np.abs(val_prob_B - val_B_saved["y_prob"].values)))
    diff_C = float(np.max(np.abs(val_prob_C - val_C_saved["y_prob"].values)))
    assert np.all((val_prob_B >= 0.0) & (val_prob_B <= 1.0)) and not np.isnan(val_prob_B).any()
    assert np.all((val_prob_C >= 0.0) & (val_prob_C <= 1.0)) and not np.isnan(val_prob_C).any()

    print(f"Verified Candidate B (180 feat) & C (177 feat) | Train/Val SK_ID_CURR overlap={id_overlap}")
    print(f"Max inference diff vs saved parquet: B={diff_B:.2e}, C={diff_C:.2e}")

    y_train = oof_B_df["TARGET"].values
    y_val = y_val_df["TARGET"].values
    oof_prob_B = oof_B_df["oof_prob"].values
    oof_prob_C = oof_C_df["oof_prob"].values

    print("\n=== 2. CALIBRATION DIAGNOSTICS & OOF-BASED CALIBRATION ===")
    verification_report = {
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "train_default_rate": float(y_train.mean()),
        "val_default_rate": float(y_val.mean()),
        "sk_id_overlap": int(id_overlap),
        "candidate_b_features": len(cols_B),
        "candidate_c_features": len(cols_C),
        "max_inference_diff_b": diff_B,
        "max_inference_diff_c": diff_C,
        "environment": {
            "python": sys.version,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "candidates": {},
    }

    cal_results = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (cname, oof_p, val_p, raw_thresh) in enumerate([
        ("Candidate_B", oof_prob_B, val_prob_B, 0.47),
        ("Candidate_C", oof_prob_C, val_prob_C, 0.46),
    ]):
        # Fit Platt (logit) and Isotonic strictly on Training OOF
        platt = fit_platt_logit(oof_p, y_train)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_p, y_train)

        oof_platt = predict_platt_logit(platt, oof_p)
        val_platt = predict_platt_logit(platt, val_p)
        oof_iso = iso.predict(oof_p)
        val_iso = iso.predict(val_p)

        # Save calibrators
        joblib.dump(platt, os.path.join(m6_dir, f"{cname.lower()}_platt_calibrator.joblib"))
        joblib.dump(iso, os.path.join(m6_dir, f"{cname.lower()}_isotonic_calibrator.joblib"))

        # Check OOF optimal threshold on calibrated PD
        grid_cal = np.linspace(0.02, 0.30, 57)
        oof_losses_cal = []
        for t in grid_cal:
            preds_t = (oof_platt >= t).astype(int)
            _, fp_t, fn_t, _ = confusion_matrix(y_train, preds_t).ravel()
            oof_losses_cal.append(fn_t * COST_FN + fp_t * COST_FP)
        best_cal_t = float(grid_cal[int(np.argmin(oof_losses_cal))])

        # Metrics dictionary
        raw_stats = {
            "mean_pred_prob": float(val_p.mean()),
            "roc_auc": float(roc_auc_score(y_val, val_p)),
            "pr_auc": float(average_precision_score(y_val, val_p)),
            "brier": float(brier_score_loss(y_val, val_p)),
            "log_loss": float(log_loss(y_val, val_p)),
            "ece_10": compute_ece(y_val, val_p, 10),
            "at_oof_raw_thresh": eval_at_threshold(y_val, val_p, raw_thresh),
        }
        platt_stats = {
            "intercept": float(platt.intercept_[0]),
            "slope": float(platt.coef_[0][0]),
            "mean_pred_prob": float(val_platt.mean()),
            "roc_auc": float(roc_auc_score(y_val, val_platt)),
            "pr_auc": float(average_precision_score(y_val, val_platt)),
            "brier": float(brier_score_loss(y_val, val_platt)),
            "log_loss": float(log_loss(y_val, val_platt)),
            "ece_10": compute_ece(y_val, val_platt, 10),
            "oof_best_cal_thresh": best_cal_t,
            "at_oof_cal_thresh": eval_at_threshold(y_val, val_platt, best_cal_t),
            "at_bayes_7_69pct": eval_at_threshold(y_val, val_platt, COST_FP / (COST_FN + COST_FP)),
        }
        iso_stats = {
            "mean_pred_prob": float(val_iso.mean()),
            "roc_auc": float(roc_auc_score(y_val, val_iso)),
            "pr_auc": float(average_precision_score(y_val, val_iso)),
            "brier": float(brier_score_loss(y_val, val_iso)),
            "log_loss": float(log_loss(y_val, val_iso)),
            "ece_10": compute_ece(y_val, val_iso, 10),
        }

        verification_report["candidates"][cname] = {
            "raw": raw_stats,
            "platt_logit": platt_stats,
            "isotonic": iso_stats,
        }

        # Save calibrated predictions
        pd.DataFrame({
            "SK_ID_CURR": y_val_df["SK_ID_CURR"],
            "TARGET": y_val,
            "raw_prob": val_p,
            "platt_pd": val_platt,
            "isotonic_pd": val_iso,
        }).to_parquet(os.path.join(d6_dir, f"{cname.lower()}_val_calibrated.parquet"), index=False)

        pd.DataFrame({
            "SK_ID_CURR": y_train_df["SK_ID_CURR"],
            "TARGET": y_train,
            "oof_raw_prob": oof_p,
            "oof_platt_pd": oof_platt,
            "oof_isotonic_pd": oof_iso,
        }).to_parquet(os.path.join(d6_dir, f"{cname.lower()}_oof_calibrated.parquet"), index=False)

        print(f"\n--- {cname} ---")
        print(f"  Raw     : MeanProb={raw_stats['mean_pred_prob']:.4f} | Brier={raw_stats['brier']:.5f} | ECE={raw_stats['ece_10']:.5f} | ROC={raw_stats['roc_auc']:.4f} | Loss@{raw_thresh}={raw_stats['at_oof_raw_thresh']['expected_loss_m']:.3f}M")
        print(f"  Platt   : MeanPD  ={platt_stats['mean_pred_prob']:.4f} | Brier={platt_stats['brier']:.5f} | ECE={platt_stats['ece_10']:.5f} | ROC={platt_stats['roc_auc']:.4f} | Slope={platt_stats['slope']:.4f}, Int={platt_stats['intercept']:.4f}")
        print(f"            OOF Cal Thresh={best_cal_t:.4f} (Loss=${platt_stats['at_oof_cal_thresh']['expected_loss_m']:.3f}M) | Bayes 7.69% (Loss=${platt_stats['at_bayes_7_69pct']['expected_loss_m']:.3f}M)")
        print(f"  Isotonic: MeanPD  ={iso_stats['mean_pred_prob']:.4f} | Brier={iso_stats['brier']:.5f} | ECE={iso_stats['ece_10']:.5f} | ROC={iso_stats['roc_auc']:.4f}")

        # Plot calibration curves (decile/quantile + uniform)
        ax = axes[idx]
        pt_raw, pp_raw = calibration_curve(y_val, val_p, n_bins=10, strategy="quantile")
        pt_plt, pp_plt = calibration_curve(y_val, val_platt, n_bins=10, strategy="quantile")
        pt_iso, pp_iso = calibration_curve(y_val, val_iso, n_bins=10, strategy="quantile")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.plot(pp_raw, pt_raw, "o-", color="#D9534F", label=f"Raw (scale_pos_weight, Brier={raw_stats['brier']:.4f})")
        ax.plot(pp_plt, pt_plt, "s-", color="#2E7D32", label=f"OOF Platt-Logit (Brier={platt_stats['brier']:.4f})")
        ax.plot(pp_iso, pt_iso, "^-", color="#337AB7", label=f"OOF Isotonic (Brier={iso_stats['brier']:.4f})")
        ax.set_title(f"{cname}: Validation Reliability Curve (10 Quantile Bins)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability / PD")
        ax.set_ylabel("Observed Validation Default Rate")
        ax.set_xlim(-0.02, 0.85)
        ax.set_ylim(-0.02, 0.45)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Step 6 Calibration Diagnostics: Raw Uncalibrated vs OOF-Calibrated PD", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig6_dir, "20_calibration_curves_b_vs_c.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Save zoomed calibration plot for calibrated PDs (0 to 0.35)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cname, col, marker in [("Candidate_B", "#2E7D32", "s-"), ("Candidate_C", "#E65100", "^-")]:
        df_c = pd.read_parquet(os.path.join(d6_dir, f"{cname.lower()}_val_calibrated.parquet"))
        pt, pp = calibration_curve(df_c["TARGET"], df_c["platt_pd"], n_bins=10, strategy="quantile")
        brier_v = verification_report["candidates"][cname]["platt_logit"]["brier"]
        ece_v = verification_report["candidates"][cname]["platt_logit"]["ece_10"]
        ax.plot(pp, pt, marker, linewidth=2, label=f"{cname} Platt-Logit (Brier={brier_v:.4f}, ECE={ece_v:.4f})")
    ax.plot([0, 0.32], [0, 0.32], "k--", label="Perfect Calibration (y=x)")
    ax.set_title("Zoomed Reliability Curve: OOF Platt-Logit Calibrated PD (Validation)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Predicted Calibrated PD")
    ax.set_ylabel("Observed Validation Default Rate")
    ax.set_xlim(0, 0.32)
    ax.set_ylim(0, 0.32)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig6_dir, "21_zoomed_calibrated_pd_reliability.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(m6_dir, "step6_calibration_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)
    print(f"\nSaved diagnostics to {m6_dir}\\step6_calibration_diagnostics.json")


if __name__ == "__main__":
    main()
