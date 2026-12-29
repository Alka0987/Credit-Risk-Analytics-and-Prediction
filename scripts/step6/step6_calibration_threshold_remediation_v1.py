"""
Credit Risk Analytics & Prediction - Step 6 Remediation v1:
Strictly Nested 5x5 Cross-Fitted Calibration & Threshold-Selection Remediation

Preservation & Governance:
- Does NOT retrain Candidate B or Candidate C.
- Does NOT modify original datasets, Step 4/5/5.1 artifacts, or existing Step 6 outputs.
- Writes all new outputs strictly to versioned directories:
    models/step6_remediation_v1/
    data/processed/step6_remediation_v1/
    reports/step6_remediation_v1/
- Uses only Training OOF predictions and Training labels for calibration fitting and
  threshold selection. Untouched Validation set (61,503 rows) is NEVER used to fit
  calibrators, choose thresholds, or select between methods/ensembles.
- Preserves COST_FN = $60,000 and COST_FP = $5,000 explicitly as illustrative,
  unvalidated assumptions (not empirically validated business costs).
- Does NOT claim complete end-to-end nested independence (Step 5.1 base-model fold IDs
  were not persisted), fairness approval, regulatory compliance, or production readiness.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction")
COST_FN = 60000.0  # Illustrative assumption ONLY (not validated LGD/EAD)
COST_FP = 5000.0   # Illustrative assumption ONLY (not validated opportunity cost)
BAYES_THRESHOLD = COST_FP / (COST_FN + COST_FP)  # 5000 / 65000 = 0.07692307692307693
LOGIT_EPS = 1e-7

OUTER_N_SPLITS = 5
OUTER_RANDOM_STATE = 42
INNER_N_SPLITS = 5
INNER_SEED_OFFSET = 100  # Inner seed for outer fold k (1..5) is 100 + k
HOLDOUT_TEST_SIZE = 0.40  # Separate 60/40 diagnostic (60% cal fit, 40% threshold select)
HOLDOUT_RANDOM_STATE = 42
INFERENCE_PARITY_TOL = 1e-12
ROC_AUC_PRESERVATION_TOL = 1e-12
LEGACY_CAL_THRESHOLD = 0.075

VERSION_TAG = "step6_remediation_v1"
MODELS_OUT_DIR = BASE_DIR / "models" / VERSION_TAG
DATA_OUT_DIR = BASE_DIR / "data" / "processed" / VERSION_TAG
REPORTS_OUT_DIR = BASE_DIR / "reports" / VERSION_TAG
FIGURES_OUT_DIR = REPORTS_OUT_DIR / "figures"

# Directories/files protected from any modification
PROTECTED_DIRS = [
    BASE_DIR / "data" / "processed" / "step6",
    BASE_DIR / "models" / "step5",
    BASE_DIR / "models" / "step5_1",
    BASE_DIR / "models" / "step6",
    BASE_DIR / "reports" / "step6",
]
PROTECTED_FILES = [
    BASE_DIR / "home-credit-default-risk" / "application_train.csv",
    BASE_DIR / "data" / "processed" / "train_processed.parquet",
    BASE_DIR / "data" / "processed" / "val_processed.parquet",
    BASE_DIR / "data" / "processed" / "train_target.parquet",
    BASE_DIR / "data" / "processed" / "val_target.parquet",
    BASE_DIR / "models" / "lightgbm_model.joblib",
    BASE_DIR / "models" / "logistic_regression.joblib",
    BASE_DIR / "models" / "random_forest.joblib",
    BASE_DIR / "models" / "xgboost_model.joblib",
    BASE_DIR / "models" / "preprocessing_pipeline.joblib",
    BASE_DIR / "models" / "scaler.joblib",
    BASE_DIR / "models" / "model_metrics.json",
    BASE_DIR / "scripts" / "preprocess_data.py",
    BASE_DIR / "scripts" / "step5_1_remediation.py",
    BASE_DIR / "scripts" / "step6" / "step6_verify_and_calibrate.py",
    BASE_DIR / "scripts" / "step6" / "step6_scorecard_policy_shap.py",
    BASE_DIR / "scripts" / "step6" / "manual_step6_02_inspect.py",
    BASE_DIR / "reports" / "step5_1_candidate_comparison.csv",
    BASE_DIR / "reports" / "step5_1_final_readiness_audit.md",
]


# ---------------------------------------------------------------------------
# Integrity / Hashing Utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_protected_paths() -> List[Path]:
    paths: set[Path] = set()
    for fp in PROTECTED_FILES:
        if fp.exists():
            paths.add(fp.resolve())
    for d in PROTECTED_DIRS:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file():
                    paths.add(p.resolve())
    return sorted(paths)


def snapshot_hashes(paths: List[Path]) -> Dict[str, str]:
    base_resolved = BASE_DIR.resolve()
    return {str(p.resolve().relative_to(base_resolved)).replace("\\", "/"): sha256_file(p) for p in paths}


# ---------------------------------------------------------------------------
# Calibration & Probability Diagnostics
# ---------------------------------------------------------------------------
def assert_valid_probabilities(arr: np.ndarray, name: str) -> None:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"{name}: expected non-empty 1D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"{name}: found {n_bad} non-finite values (NaN/Inf)")
    p_min = float(arr.min())
    p_max = float(arr.max())
    if p_min < 0.0 or p_max > 1.0:
        raise ValueError(f"{name}: probabilities outside [0, 1] (min={p_min}, max={p_max})")


def assert_binary_labels(y: np.ndarray, name: str) -> None:
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError(f"{name}: expected non-empty 1D array, got shape {y.shape}")
    uniq = set(np.unique(y).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"{name}: expected binary labels {{0, 1}}, got {uniq}")
    if len(uniq) < 2:
        raise ValueError(f"{name}: expected both classes 0 and 1, got {uniq}")


def logit_clip(p: np.ndarray, eps: float = LOGIT_EPS) -> Tuple[np.ndarray, int, int]:
    p_arr = np.asarray(p, dtype=np.float64)
    n_low = int((p_arr < eps).sum())
    n_high = int((p_arr > 1.0 - eps).sum())
    p_c = np.clip(p_arr, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c)), n_low, n_high


def fit_platt_logit(raw_prob: np.ndarray, y_true: np.ndarray) -> Tuple[LogisticRegression, Dict[str, Any]]:
    """Fit Platt scaling in log-odds space and audit coefficient sign & clipping."""
    assert_valid_probabilities(raw_prob, "fit_platt_logit.raw_prob")
    assert_binary_labels(y_true, "fit_platt_logit.y_true")
    x_logit, n_low, n_high = logit_clip(raw_prob, LOGIT_EPS)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(x_logit.reshape(-1, 1), y_true)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    is_finite = bool(np.isfinite(slope) and np.isfinite(intercept))
    positive_slope = bool(is_finite and slope > 0.0)
    warn_msg = None
    if not positive_slope:
        warn_msg = f"Unexpected Platt slope (non-positive or non-finite): slope={slope}, intercept={intercept}"
        warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
    meta = {
        "slope": slope,
        "intercept": intercept,
        "is_finite": is_finite,
        "positive_slope": positive_slope,
        "n_fit_rows": int(len(y_true)),
        "fit_pos_rate": float(np.mean(y_true)),
        "n_clipped_low_fit": n_low,
        "n_clipped_high_fit": n_high,
        "warning": warn_msg,
    }
    return lr, meta


def predict_platt_logit(platt_lr: LogisticRegression, raw_prob: np.ndarray) -> Tuple[np.ndarray, int, int]:
    assert_valid_probabilities(raw_prob, "predict_platt_logit.raw_prob")
    x_logit, n_low, n_high = logit_clip(raw_prob, LOGIT_EPS)
    probs = platt_lr.predict_proba(x_logit.reshape(-1, 1))[:, 1]
    assert_valid_probabilities(probs, "predict_platt_logit.output")
    return probs, n_low, n_high


def fit_isotonic_calibrator(raw_prob: np.ndarray, y_true: np.ndarray) -> Tuple[IsotonicRegression, Dict[str, Any]]:
    """Fit Isotonic Regression and verify non-decreasing monotonicity."""
    assert_valid_probabilities(raw_prob, "fit_isotonic.raw_prob")
    assert_binary_labels(y_true, "fit_isotonic.y_true")
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_prob, y_true)
    grid = np.sort(np.unique(raw_prob))
    pred_grid = iso.predict(grid)
    diffs = np.diff(pred_grid)
    is_monotone = bool(len(diffs) == 0 or np.all(diffs >= -1e-12))
    if not is_monotone:
        raise ValueError("Isotonic calibrator violated non-decreasing monotonicity!")
    meta = {
        "n_fit_rows": int(len(y_true)),
        "fit_pos_rate": float(np.mean(y_true)),
        "is_monotone_non_decreasing": is_monotone,
        "n_unique_thresholds": int(len(iso.X_thresholds_)),
        "n_unique_outputs_on_fit": int(len(np.unique(pred_grid))),
        "min_output": float(pred_grid.min()),
        "max_output": float(pred_grid.max()),
    }
    return iso, meta


def verify_platt_rank_preservation(
    y_true: np.ndarray,
    raw_prob: np.ndarray,
    platt_prob: np.ndarray,
    platt_fit_meta: Dict[str, Any],
    context: str,
) -> Dict[str, Any]:
    """Check Platt coefficient sign BEFORE asserting ROC-AUC preservation."""
    raw_auc = float(roc_auc_score(y_true, raw_prob))
    platt_auc = float(roc_auc_score(y_true, platt_prob))
    auc_diff = float(abs(platt_auc - raw_auc))
    if not platt_fit_meta["positive_slope"]:
        return {
            "context": context,
            "checked_preservation": False,
            "positive_slope": False,
            "raw_roc_auc": raw_auc,
            "platt_roc_auc": platt_auc,
            "abs_roc_auc_diff": auc_diff,
            "roc_auc_preserved": False,
            "note": "Skipped ROC-AUC preservation assertion due to non-positive/non-finite Platt slope.",
        }
    preserved = bool(auc_diff <= ROC_AUC_PRESERVATION_TOL)
    return {
        "context": context,
        "checked_preservation": True,
        "positive_slope": True,
        "raw_roc_auc": raw_auc,
        "platt_roc_auc": platt_auc,
        "abs_roc_auc_diff": auc_diff,
        "roc_auc_preserved": preserved,
        "note": "Verified within tol=1e-12" if preserved else f"Diff {auc_diff:.3e} exceeded tol (inspect clipping ties).",
    }


def compute_ece_equal_width(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width ECE across [0, 1] matching original Step 6 definition."""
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
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_ece_quantile(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Equal-frequency (adaptive) ECE robust to class imbalance and tied predictions."""
    n = len(y_true)
    order = np.argsort(y_prob, kind="mergesort")
    chunks = np.array_split(order, n_bins)
    ece = 0.0
    for idx in chunks:
        if len(idx) > 0:
            ece += (len(idx) / n) * abs(float(y_true[idx].mean()) - float(y_prob[idx].mean()))
    return float(ece)


def compute_calibration_intercept_slope(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Calibration-in-the-large (intercept) and calibration slope via logistic recalibration."""
    x_logit, _, _ = logit_clip(y_prob, LOGIT_EPS)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(x_logit.reshape(-1, 1), y_true)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def compute_probability_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    assert_valid_probabilities(y_prob, "compute_probability_metrics.y_prob")
    cal_int, cal_slope = compute_calibration_intercept_slope(y_true, y_prob)
    obs_rate = float(np.mean(y_true))
    mean_pred = float(np.mean(y_prob))
    return {
        "n_rows": int(len(y_true)),
        "observed_default_rate": obs_rate,
        "mean_pred_prob": mean_pred,
        "mean_pred_minus_obs": float(mean_pred - obs_rate),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "ece_equal_width_10": compute_ece_equal_width(y_true, y_prob, 10),
        "ece_quantile_10": compute_ece_quantile(y_true, y_prob, 10),
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "n_unique_probs": int(len(np.unique(y_prob))),
        "prob_min": float(np.min(y_prob)),
        "prob_max": float(np.max(y_prob)),
    }


# ---------------------------------------------------------------------------
# Threshold Grids & Vectorized Loss Optimization
# ---------------------------------------------------------------------------
def build_calibrated_grid(legacy_thresh: float = LEGACY_CAL_THRESHOLD) -> np.ndarray:
    base = np.round(np.linspace(0.01, 0.30, 291), 4)
    extras = np.array([BAYES_THRESHOLD, float(legacy_thresh)], dtype=np.float64)
    return np.unique(np.concatenate([base, extras]))


def build_raw_grid(legacy_raw_thresh: float) -> np.ndarray:
    base = np.round(np.linspace(0.10, 0.85, 151), 3)
    extras = np.array([float(legacy_raw_thresh)], dtype=np.float64)
    return np.unique(np.concatenate([base, extras]))


def compute_loss_curve_vectorized(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Exact vectorized expected loss for rule pred = (y_prob >= t)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    t_arr = np.asarray(thresholds, dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    p_sorted = p_arr[order]
    y_sorted = y_arr[order]
    cum_pos = np.empty(len(y_sorted) + 1, dtype=np.int64)
    cum_pos[0] = 0
    np.cumsum(y_sorted, out=cum_pos[1:])
    total_neg = len(y_sorted) - int(cum_pos[-1])

    idx = np.searchsorted(p_sorted, t_arr, side="left")
    fn = cum_pos[idx]
    tn = idx - fn
    fp = total_neg - tn
    return fn.astype(np.float64) * COST_FN + fp.astype(np.float64) * COST_FP


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    mode: str,
) -> Tuple[float, float, int, np.ndarray]:
    """
    Select threshold minimizing illustrative expected loss with explicit deterministic tie-breaking:
      - mode='calibrated': tied minimum-loss threshold closest to BAYES_THRESHOLD (lower on secondary tie)
      - mode='raw': lower-median of tied minimum-loss thresholds
    """
    losses = compute_loss_curve_vectorized(y_true, y_prob, thresholds)
    min_loss = float(np.min(losses))
    tied_idx = np.where(losses == min_loss)[0]
    if mode == "calibrated":
        dists = np.abs(thresholds[tied_idx] - BAYES_THRESHOLD)
        best_local = int(np.argmin(dists))
        best_idx = int(tied_idx[best_local])
    elif mode == "raw":
        best_idx = int(tied_idx[(len(tied_idx) - 1) // 2])
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return float(thresholds[best_idx]), min_loss, int(len(tied_idx)), losses


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    preds = (np.asarray(y_prob) >= float(threshold)).astype(int)
    return eval_from_preds(y_true, preds, float(threshold))


def eval_from_preds(y_true: np.ndarray, preds: np.ndarray, threshold_repr: Any) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    loss_dollars = float(fn * COST_FN + fp * COST_FP)
    n = int(len(y_true))
    return {
        "threshold": threshold_repr,
        "n_rows": n,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "approval_rate": float((preds == 0).mean()),
        "rejection_rate": float((preds == 1).mean()),
        "expected_loss_dollars": loss_dollars,
        "expected_loss_m": loss_dollars / 1e6,
        "loss_per_applicant": loss_dollars / n,
    }


# ---------------------------------------------------------------------------
# Strictly Nested 5x5 Cross-Fitting Engine (Importable for Unit Tests)
# ---------------------------------------------------------------------------
def run_nested_calibration_cv(
    oof_raw_prob: np.ndarray,
    y_train: np.ndarray,
    sk_ids: np.ndarray,
    candidate_name: str,
    legacy_raw_thresh: float,
    outer_n_splits: int = OUTER_N_SPLITS,
    inner_n_splits: int = INNER_N_SPLITS,
    outer_random_state: int = OUTER_RANDOM_STATE,
    inner_seed_offset: int = INNER_SEED_OFFSET,
) -> Dict[str, Any]:
    """
    Execute strictly nested outer/inner cross-fitting for calibration and threshold selection.

    For each outer fold k:
      1. Generate inner cross-fitted Platt & Isotonic predictions ONLY inside outer_tr_k.
      2. Select thresholds t_k* ONLY using those inner cross-fitted predictions (and raw on outer_tr_k).
      3. Fit final fold-specific calibrators on the complete outer_tr_k.
      4. Score & classify the untouched outer_va_k using those fold calibrators and t_k*.
    """
    assert_valid_probabilities(oof_raw_prob, f"{candidate_name}.oof_raw_prob")
    assert_binary_labels(y_train, f"{candidate_name}.y_train")
    n = len(y_train)
    assert len(oof_raw_prob) == n and len(sk_ids) == n

    cal_grid = build_calibrated_grid(LEGACY_CAL_THRESHOLD)
    raw_grid = build_raw_grid(legacy_raw_thresh)

    outer_skf = StratifiedKFold(n_splits=outer_n_splits, shuffle=True, random_state=outer_random_state)

    outer_fold_assign = np.full(n, -1, dtype=np.int32)
    nested_platt_pd = np.full(n, np.nan, dtype=np.float64)
    nested_iso_pd = np.full(n, np.nan, dtype=np.float64)
    fold_t_raw_arr = np.full(n, np.nan, dtype=np.float64)
    fold_t_platt_arr = np.full(n, np.nan, dtype=np.float64)
    fold_t_iso_arr = np.full(n, np.nan, dtype=np.float64)
    pred_nested_raw = np.full(n, -1, dtype=np.int32)
    pred_nested_platt = np.full(n, -1, dtype=np.int32)
    pred_nested_iso = np.full(n, -1, dtype=np.int32)

    fold_records: List[Dict[str, Any]] = []
    outer_calibrators: Dict[str, Any] = {"platt": [], "isotonic": [], "meta": []}
    platt_rank_checks: List[Dict[str, Any]] = []
    inner_platt_diagnostics: List[Dict[str, Any]] = []
    inner_iso_diagnostics: List[Dict[str, Any]] = []

    loss_curves_outer_tr_platt: List[np.ndarray] = []
    loss_curves_outer_tr_iso: List[np.ndarray] = []
    loss_curves_outer_tr_raw: List[np.ndarray] = []

    for outer_k, (outer_tr_idx, outer_va_idx) in enumerate(outer_skf.split(oof_raw_prob, y_train), start=1):
        # Outer fold isolation check
        assert len(np.intersect1d(outer_tr_idx, outer_va_idx)) == 0
        assert len(outer_tr_idx) + len(outer_va_idx) == n

        p_outer_tr = oof_raw_prob[outer_tr_idx]
        y_outer_tr = y_train[outer_tr_idx]
        p_outer_va = oof_raw_prob[outer_va_idx]
        y_outer_va = y_train[outer_va_idx]

        # 1. Inner cross-fitted predictions strictly within outer_tr_k
        inner_seed = inner_seed_offset + outer_k
        inner_skf = StratifiedKFold(n_splits=inner_n_splits, shuffle=True, random_state=inner_seed)
        inner_oof_platt = np.full(len(outer_tr_idx), np.nan, dtype=np.float64)
        inner_oof_iso = np.full(len(outer_tr_idx), np.nan, dtype=np.float64)
        inner_seen = np.zeros(len(outer_tr_idx), dtype=np.int32)

        for inner_m, (in_tr, in_va) in enumerate(inner_skf.split(p_outer_tr, y_outer_tr), start=1):
            assert len(np.intersect1d(in_tr, in_va)) == 0
            p_in_tr, y_in_tr = p_outer_tr[in_tr], y_outer_tr[in_tr]
            p_in_va, y_in_va = p_outer_tr[in_va], y_outer_tr[in_va]

            platt_in, platt_in_meta = fit_platt_logit(p_in_tr, y_in_tr)
            pred_in_platt, clip_lo_va, clip_hi_va = predict_platt_logit(platt_in, p_in_va)
            platt_in_meta.update({
                "outer_fold": outer_k,
                "inner_fold": inner_m,
                "inner_seed": inner_seed,
                "n_clipped_low_eval": clip_lo_va,
                "n_clipped_high_eval": clip_hi_va,
            })
            inner_platt_diagnostics.append(platt_in_meta)
            platt_rank_checks.append(
                verify_platt_rank_preservation(
                    y_in_va, p_in_va, pred_in_platt, platt_in_meta,
                    f"{candidate_name}/outer{outer_k}/inner{inner_m}",
                )
            )

            iso_in, iso_in_meta = fit_isotonic_calibrator(p_in_tr, y_in_tr)
            pred_in_iso = iso_in.predict(p_in_va)
            assert_valid_probabilities(pred_in_iso, f"{candidate_name}.inner_iso")
            iso_in_meta.update({"outer_fold": outer_k, "inner_fold": inner_m, "inner_seed": inner_seed})
            inner_iso_diagnostics.append(iso_in_meta)

            inner_oof_platt[in_va] = pred_in_platt
            inner_oof_iso[in_va] = pred_in_iso
            inner_seen[in_va] += 1

        assert np.all(inner_seen == 1), f"Outer fold {outer_k}: inner OOF coverage violation"
        assert_valid_probabilities(inner_oof_platt, f"{candidate_name}.outer{outer_k}.inner_oof_platt")
        assert_valid_probabilities(inner_oof_iso, f"{candidate_name}.outer{outer_k}.inner_oof_iso")

        # 2. Threshold selection ONLY on outer_tr_k (raw & inner cross-fitted calibrated)
        t_raw_k, loss_tr_raw_k, ties_raw_k, curve_raw_k = select_optimal_threshold(
            y_outer_tr, p_outer_tr, raw_grid, mode="raw"
        )
        t_platt_k, loss_tr_platt_k, ties_platt_k, curve_platt_k = select_optimal_threshold(
            y_outer_tr, inner_oof_platt, cal_grid, mode="calibrated"
        )
        t_iso_k, loss_tr_iso_k, ties_iso_k, curve_iso_k = select_optimal_threshold(
            y_outer_tr, inner_oof_iso, cal_grid, mode="calibrated"
        )
        loss_curves_outer_tr_raw.append(curve_raw_k)
        loss_curves_outer_tr_platt.append(curve_platt_k)
        loss_curves_outer_tr_iso.append(curve_iso_k)

        # 3. Fit final fold-specific calibrators on complete outer_tr_k
        platt_outer_k, platt_outer_meta = fit_platt_logit(p_outer_tr, y_outer_tr)
        iso_outer_k, iso_outer_meta = fit_isotonic_calibrator(p_outer_tr, y_outer_tr)

        # 4. Evaluate strictly on untouched outer_va_k
        va_platt_k, clip_lo_ova, clip_hi_ova = predict_platt_logit(platt_outer_k, p_outer_va)
        va_iso_k = iso_outer_k.predict(p_outer_va)
        assert_valid_probabilities(va_iso_k, f"{candidate_name}.outer{outer_k}.va_iso")

        platt_outer_meta.update({
            "outer_fold": outer_k,
            "n_clipped_low_eval": clip_lo_ova,
            "n_clipped_high_eval": clip_hi_ova,
        })
        iso_outer_meta.update({"outer_fold": outer_k})

        rank_chk = verify_platt_rank_preservation(
            y_outer_va, p_outer_va, va_platt_k, platt_outer_meta,
            f"{candidate_name}/outer{outer_k}/eval",
        )
        platt_rank_checks.append(rank_chk)

        outer_calibrators["platt"].append(platt_outer_k)
        outer_calibrators["isotonic"].append(iso_outer_k)
        outer_calibrators["meta"].append({
            "outer_fold": outer_k,
            "inner_seed": inner_seed,
            "n_outer_tr": int(len(outer_tr_idx)),
            "n_outer_va": int(len(outer_va_idx)),
            "platt": platt_outer_meta,
            "isotonic": iso_outer_meta,
            "thresholds": {"raw": t_raw_k, "platt": t_platt_k, "isotonic": t_iso_k},
        })

        # Store nested OOF arrays
        outer_fold_assign[outer_va_idx] = outer_k
        nested_platt_pd[outer_va_idx] = va_platt_k
        nested_iso_pd[outer_va_idx] = va_iso_k
        fold_t_raw_arr[outer_va_idx] = t_raw_k
        fold_t_platt_arr[outer_va_idx] = t_platt_k
        fold_t_iso_arr[outer_va_idx] = t_iso_k
        pred_nested_raw[outer_va_idx] = (p_outer_va >= t_raw_k).astype(np.int32)
        pred_nested_platt[outer_va_idx] = (va_platt_k >= t_platt_k).astype(np.int32)
        pred_nested_iso[outer_va_idx] = (va_iso_k >= t_iso_k).astype(np.int32)

        fold_records.append({
            "outer_fold": outer_k,
            "n_outer_tr": int(len(outer_tr_idx)),
            "n_outer_va": int(len(outer_va_idx)),
            "outer_va_default_rate": float(y_outer_va.mean()),
            "raw": {
                "inner_selected_thresh": t_raw_k,
                "inner_min_loss_m": loss_tr_raw_k / 1e6,
                "inner_n_ties": ties_raw_k,
                "prob_metrics": compute_probability_metrics(y_outer_va, p_outer_va),
                "thresh_metrics": eval_at_threshold(y_outer_va, p_outer_va, t_raw_k),
            },
            "platt": {
                "inner_selected_thresh": t_platt_k,
                "inner_min_loss_m": loss_tr_platt_k / 1e6,
                "inner_n_ties": ties_platt_k,
                "outer_fit_meta": platt_outer_meta,
                "rank_check": rank_chk,
                "prob_metrics": compute_probability_metrics(y_outer_va, va_platt_k),
                "thresh_metrics": eval_at_threshold(y_outer_va, va_platt_k, t_platt_k),
            },
            "isotonic": {
                "inner_selected_thresh": t_iso_k,
                "inner_min_loss_m": loss_tr_iso_k / 1e6,
                "inner_n_ties": ties_iso_k,
                "outer_fit_meta": iso_outer_meta,
                "prob_metrics": compute_probability_metrics(y_outer_va, va_iso_k),
                "thresh_metrics": eval_at_threshold(y_outer_va, va_iso_k, t_iso_k),
            },
        })

    # Verify complete coverage across all outer folds
    assert np.all(outer_fold_assign >= 1) and np.all(outer_fold_assign <= outer_n_splits)
    assert_valid_probabilities(nested_platt_pd, f"{candidate_name}.nested_platt_pd")
    assert_valid_probabilities(nested_iso_pd, f"{candidate_name}.nested_iso_pd")
    assert np.all(np.isin(pred_nested_raw, [0, 1]))
    assert np.all(np.isin(pred_nested_platt, [0, 1]))
    assert np.all(np.isin(pred_nested_iso, [0, 1]))

    # Threshold summaries (robust fold-median locked strictly from outer-fold inner selections)
    thresh_summary = {}
    for m_key in ["raw", "platt", "isotonic"]:
        vals = np.array([fr[m_key]["inner_selected_thresh"] for fr in fold_records], dtype=np.float64)
        losses_va = np.array([fr[m_key]["thresh_metrics"]["expected_loss_m"] for fr in fold_records], dtype=np.float64)
        thresh_summary[m_key] = {
            "fold_thresholds": [float(x) for x in vals],
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "median": float(np.median(vals)),
            "max": float(np.max(vals)),
            "fold_va_losses_m": [float(x) for x in losses_va],
            "fold_va_loss_m_mean": float(np.mean(losses_va)),
            "fold_va_loss_m_std": float(np.std(losses_va, ddof=1)) if len(losses_va) > 1 else 0.0,
        }

    # Single-level pooled outer-fold threshold (secondary reference ONLY, NOT nested)
    t_pool_raw, pool_loss_raw, pool_ties_raw, pool_curve_raw = select_optimal_threshold(
        y_train, oof_raw_prob, raw_grid, mode="raw"
    )
    t_pool_platt, pool_loss_platt, pool_ties_platt, pool_curve_platt = select_optimal_threshold(
        y_train, nested_platt_pd, cal_grid, mode="calibrated"
    )
    t_pool_iso, pool_loss_iso, pool_ties_iso, pool_curve_iso = select_optimal_threshold(
        y_train, nested_iso_pd, cal_grid, mode="calibrated"
    )

    pooled_nested_metrics = {
        "raw": {
            "prob_metrics": compute_probability_metrics(y_train, oof_raw_prob),
            "thresh_metrics_nested_fold_t": eval_from_preds(
                y_train, pred_nested_raw, f"fold_specific (median={thresh_summary['raw']['median']:.4f})"
            ),
            "single_level_oof_thresh": t_pool_raw,
            "single_level_oof_min_loss_m": pool_loss_raw / 1e6,
            "single_level_oof_n_ties": pool_ties_raw,
        },
        "platt": {
            "prob_metrics": compute_probability_metrics(y_train, nested_platt_pd),
            "thresh_metrics_nested_fold_t": eval_from_preds(
                y_train, pred_nested_platt, f"fold_specific (median={thresh_summary['platt']['median']:.6f})"
            ),
            "single_level_oof_thresh": t_pool_platt,
            "single_level_oof_min_loss_m": pool_loss_platt / 1e6,
            "single_level_oof_n_ties": pool_ties_platt,
        },
        "isotonic": {
            "prob_metrics": compute_probability_metrics(y_train, nested_iso_pd),
            "thresh_metrics_nested_fold_t": eval_from_preds(
                y_train, pred_nested_iso, f"fold_specific (median={thresh_summary['isotonic']['median']:.6f})"
            ),
            "single_level_oof_thresh": t_pool_iso,
            "single_level_oof_min_loss_m": pool_loss_iso / 1e6,
            "single_level_oof_n_ties": pool_ties_iso,
        },
    }

    nested_oof_df = pd.DataFrame({
        "SK_ID_CURR": sk_ids,
        "TARGET": y_train,
        "outer_fold": outer_fold_assign,
        "oof_raw_prob": oof_raw_prob,
        "nested_oof_platt_pd": nested_platt_pd,
        "nested_oof_isotonic_pd": nested_iso_pd,
        "fold_thresh_raw": fold_t_raw_arr,
        "fold_thresh_platt": fold_t_platt_arr,
        "fold_thresh_iso": fold_t_iso_arr,
        "pred_nested_raw": pred_nested_raw,
        "pred_nested_platt": pred_nested_platt,
        "pred_nested_iso": pred_nested_iso,
    })

    return {
        "cal_grid": cal_grid,
        "raw_grid": raw_grid,
        "fold_records": fold_records,
        "thresh_summary": thresh_summary,
        "pooled_nested_metrics": pooled_nested_metrics,
        "outer_calibrators": outer_calibrators,
        "platt_rank_checks": platt_rank_checks,
        "inner_platt_diagnostics": inner_platt_diagnostics,
        "inner_iso_diagnostics": inner_iso_diagnostics,
        "nested_oof_df": nested_oof_df,
        "curves": {
            "outer_tr_raw": loss_curves_outer_tr_raw,
            "outer_tr_platt": loss_curves_outer_tr_platt,
            "outer_tr_iso": loss_curves_outer_tr_iso,
            "pooled_raw": pool_curve_raw,
            "pooled_platt": pool_curve_platt,
            "pooled_iso": pool_curve_iso,
        },
    }


def run_holdout_6040_diagnostic(
    oof_raw_prob: np.ndarray,
    y_train: np.ndarray,
    val_raw_prob: np.ndarray,
    y_val: np.ndarray,
    candidate_name: str,
    legacy_raw_thresh: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Separate diagnostic: 60% calibrator fit / 40% threshold selection within train only."""
    idx_all = np.arange(len(y_train))
    cal_idx, thr_idx = train_test_split(
        idx_all,
        test_size=HOLDOUT_TEST_SIZE,
        stratify=y_train,
        random_state=HOLDOUT_RANDOM_STATE,
    )
    assert len(np.intersect1d(cal_idx, thr_idx)) == 0

    cal_grid = build_calibrated_grid(LEGACY_CAL_THRESHOLD)
    raw_grid = build_raw_grid(legacy_raw_thresh)

    platt_60, platt_meta = fit_platt_logit(oof_raw_prob[cal_idx], y_train[cal_idx])
    iso_60, iso_meta = fit_isotonic_calibrator(oof_raw_prob[cal_idx], y_train[cal_idx])

    thr_platt, clip_lo_t, clip_hi_t = predict_platt_logit(platt_60, oof_raw_prob[thr_idx])
    thr_iso = iso_60.predict(oof_raw_prob[thr_idx])
    val_platt, clip_lo_v, clip_hi_v = predict_platt_logit(platt_60, val_raw_prob)
    val_iso = iso_60.predict(val_raw_prob)

    platt_meta.update({"n_clipped_low_eval_40pct": clip_lo_t, "n_clipped_high_eval_40pct": clip_hi_t})
    rank_chk_40 = verify_platt_rank_preservation(
        y_train[thr_idx], oof_raw_prob[thr_idx], thr_platt, platt_meta,
        f"{candidate_name}/holdout6040/thresh40",
    )
    rank_chk_val = verify_platt_rank_preservation(
        y_val, val_raw_prob, val_platt, platt_meta,
        f"{candidate_name}/holdout6040/val",
    )

    t_raw, loss_raw_40, ties_raw, _ = select_optimal_threshold(y_train[thr_idx], oof_raw_prob[thr_idx], raw_grid, "raw")
    t_platt, loss_platt_40, ties_platt, _ = select_optimal_threshold(y_train[thr_idx], thr_platt, cal_grid, "calibrated")
    t_iso, loss_iso_40, ties_iso, _ = select_optimal_threshold(y_train[thr_idx], thr_iso, cal_grid, "calibrated")

    result = {
        "n_cal_fit_60pct": int(len(cal_idx)),
        "n_thresh_select_40pct": int(len(thr_idx)),
        "random_state": HOLDOUT_RANDOM_STATE,
        "platt_fit_meta": platt_meta,
        "iso_fit_meta": iso_meta,
        "platt_rank_checks": {"thresh40": rank_chk_40, "val": rank_chk_val},
        "methods": {
            "raw": {
                "selected_thresh_40pct": t_raw,
                "n_ties_40pct": ties_raw,
                "thresh40_prob_metrics": compute_probability_metrics(y_train[thr_idx], oof_raw_prob[thr_idx]),
                "thresh40_thresh_metrics": eval_at_threshold(y_train[thr_idx], oof_raw_prob[thr_idx], t_raw),
                "val_prob_metrics": compute_probability_metrics(y_val, val_raw_prob),
                "val_thresh_metrics": eval_at_threshold(y_val, val_raw_prob, t_raw),
            },
            "platt": {
                "selected_thresh_40pct": t_platt,
                "n_ties_40pct": ties_platt,
                "n_clipped_low_val": clip_lo_v,
                "n_clipped_high_val": clip_hi_v,
                "thresh40_prob_metrics": compute_probability_metrics(y_train[thr_idx], thr_platt),
                "thresh40_thresh_metrics": eval_at_threshold(y_train[thr_idx], thr_platt, t_platt),
                "val_prob_metrics": compute_probability_metrics(y_val, val_platt),
                "val_thresh_metrics": eval_at_threshold(y_val, val_platt, t_platt),
            },
            "isotonic": {
                "selected_thresh_40pct": t_iso,
                "n_ties_40pct": ties_iso,
                "thresh40_prob_metrics": compute_probability_metrics(y_train[thr_idx], thr_iso),
                "thresh40_thresh_metrics": eval_at_threshold(y_train[thr_idx], thr_iso, t_iso),
                "val_prob_metrics": compute_probability_metrics(y_val, val_iso),
                "val_thresh_metrics": eval_at_threshold(y_val, val_iso, t_iso),
            },
        },
    }
    artifacts = {"platt_60": platt_60, "isotonic_60": iso_60, "meta": {"platt": platt_meta, "isotonic": iso_meta}}
    return result, artifacts


def run_naive_insample_reference(
    oof_raw_prob: np.ndarray,
    y_train: np.ndarray,
    legacy_raw_thresh: float,
) -> Dict[str, Any]:
    """Reproduce naive in-sample calibration + threshold tuning strictly as an optimism-bias baseline."""
    cal_grid = build_calibrated_grid(LEGACY_CAL_THRESHOLD)
    raw_grid = build_raw_grid(legacy_raw_thresh)
    platt_full, platt_meta = fit_platt_logit(oof_raw_prob, y_train)
    iso_full, iso_meta = fit_isotonic_calibrator(oof_raw_prob, y_train)
    oof_platt, _, _ = predict_platt_logit(platt_full, oof_raw_prob)
    oof_iso = iso_full.predict(oof_raw_prob)

    t_raw, _, ties_raw, _ = select_optimal_threshold(y_train, oof_raw_prob, raw_grid, "raw")
    t_platt, _, ties_platt, _ = select_optimal_threshold(y_train, oof_platt, cal_grid, "calibrated")
    t_iso, _, ties_iso, _ = select_optimal_threshold(y_train, oof_iso, cal_grid, "calibrated")

    # Also match original Step 6 coarse 0.005 grid for exact historical reconciliation
    coarse_grid = np.linspace(0.02, 0.30, 57)
    t_platt_coarse, _, _, _ = select_optimal_threshold(y_train, oof_platt, coarse_grid, "calibrated")
    t_iso_coarse, _, _, _ = select_optimal_threshold(y_train, oof_iso, coarse_grid, "calibrated")

    return {
        "raw": {
            "in_sample_thresh_fine": t_raw,
            "n_ties_fine": ties_raw,
            "prob_metrics": compute_probability_metrics(y_train, oof_raw_prob),
            "thresh_metrics_fine": eval_at_threshold(y_train, oof_raw_prob, t_raw),
        },
        "platt": {
            "in_sample_thresh_fine": t_platt,
            "in_sample_thresh_legacy_coarse_005": t_platt_coarse,
            "n_ties_fine": ties_platt,
            "fit_meta": platt_meta,
            "prob_metrics": compute_probability_metrics(y_train, oof_platt),
            "thresh_metrics_fine": eval_at_threshold(y_train, oof_platt, t_platt),
            "thresh_metrics_legacy_coarse_005": eval_at_threshold(y_train, oof_platt, t_platt_coarse),
        },
        "isotonic": {
            "in_sample_thresh_fine": t_iso,
            "in_sample_thresh_legacy_coarse_005": t_iso_coarse,
            "n_ties_fine": ties_iso,
            "fit_meta": iso_meta,
            "prob_metrics": compute_probability_metrics(y_train, oof_iso),
            "thresh_metrics_fine": eval_at_threshold(y_train, oof_iso, t_iso),
            "thresh_metrics_legacy_coarse_005": eval_at_threshold(y_train, oof_iso, t_iso_coarse),
        },
    }


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------
def plot_reliability_curves(val_dfs: Dict[str, pd.DataFrame], diag: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row_idx, cname in enumerate(["Candidate_B", "Candidate_C"]):
        vdf = val_dfs[cname]
        y_v = vdf["TARGET"].values
        p_raw = vdf["raw_prob"].values
        p_plt = vdf["platt_pd_final"].values
        p_iso = vdf["isotonic_pd_final"].values
        vm = diag["candidates"][cname]["untouched_validation"]

        # Full range panel
        ax = axes[row_idx, 0]
        pt_r, pp_r = calibration_curve(y_v, p_raw, n_bins=10, strategy="quantile")
        pt_p, pp_p = calibration_curve(y_v, p_plt, n_bins=10, strategy="quantile")
        pt_i, pp_i = calibration_curve(y_v, p_iso, n_bins=10, strategy="quantile")
        ax.plot([0, 0.85], [0, 0.85], "k--", linewidth=1.2, label="Perfect Calibration")
        ax.plot(pp_r, pt_r, "o-", color="#D9534F", label=f"Raw (Brier={vm['raw']['prob_metrics']['brier']:.5f})")
        ax.plot(pp_p, pt_p, "s-", color="#2E7D32", label=f"Platt-Logit (Brier={vm['platt']['prob_metrics']['brier']:.5f})")
        ax.plot(pp_i, pt_i, "^-", color="#1976D2", label=f"Isotonic (Brier={vm['isotonic']['prob_metrics']['brier']:.5f})")
        ax.set_title(f"{cname}: Validation Reliability Curve (Full, 10 Quantile Bins)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability / PD")
        ax.set_ylabel("Observed Default Rate")
        ax.set_xlim(-0.02, 0.85)
        ax.set_ylim(-0.02, 0.45)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Zoomed calibrated panel
        axz = axes[row_idx, 1]
        axz.plot([0, 0.32], [0, 0.32], "k--", linewidth=1.2, label="Perfect Calibration (y=x)")
        axz.plot(
            pp_p, pt_p, "s-", color="#2E7D32", linewidth=2,
            label=f"Platt (ECE_q={vm['platt']['prob_metrics']['ece_quantile_10']:.4f}, ECE_ew={vm['platt']['prob_metrics']['ece_equal_width_10']:.4f})",
        )
        axz.plot(
            pp_i, pt_i, "^-", color="#1976D2", linewidth=1.8, alpha=0.9,
            label=f"Isotonic (ECE_q={vm['isotonic']['prob_metrics']['ece_quantile_10']:.4f}, ECE_ew={vm['isotonic']['prob_metrics']['ece_equal_width_10']:.4f})",
        )
        axz.axvline(BAYES_THRESHOLD, color="#E65100", linestyle=":", linewidth=1.6, label=f"Bayes Cutoff ({BAYES_THRESHOLD:.4f})")
        axz.set_title(f"{cname}: Zoomed Calibrated PD Reliability (0–32%)", fontsize=10.5, fontweight="bold")
        axz.set_xlabel("Mean Predicted Calibrated PD")
        axz.set_ylabel("Observed Default Rate")
        axz.set_xlim(0.0, 0.32)
        axz.set_ylim(0.0, 0.32)
        axz.legend(loc="upper left", fontsize=8.0)
        axz.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Step 6 Remediation v1: Untouched Validation Reliability Curves (Candidate B & C)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_loss_and_stability(nested_results: Dict[str, Any], diag: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for col_idx, cname in enumerate(["Candidate_B", "Candidate_C"]):
        res = nested_results[cname]
        cal_grid = res["cal_grid"]
        t_sum = res["thresh_summary"]

        # Row 0: Platt loss curve (scaled to per-applicant loss for fold comparability)
        ax = axes[0, col_idx]
        n_outer_tr = np.array([fr["n_outer_tr"] for fr in res["fold_records"]], dtype=np.float64)
        curves_per_app = np.array([c / n_tr for c, n_tr in zip(res["curves"]["outer_tr_platt"], n_outer_tr)])
        for k in range(len(curves_per_app)):
            ax.plot(cal_grid, curves_per_app[k], alpha=0.45, linewidth=1.2, label=f"Outer Fold {k+1} inner OOF")
        ax.plot(cal_grid, curves_per_app.mean(axis=0), color="#1B5E20", linewidth=2.2, label="Mean inner-OOF curve")
        ax.axvline(BAYES_THRESHOLD, color="#E65100", linestyle=":", linewidth=1.8, label=f"Bayes={BAYES_THRESHOLD:.4f}")
        ax.axvline(t_sum["platt"]["median"], color="#2E7D32", linestyle="--", linewidth=1.8, label=f"Fold median={t_sum['platt']['median']:.4f}")
        ax.axvline(LEGACY_CAL_THRESHOLD, color="#6A1B9A", linestyle="-.", linewidth=1.5, label=f"Legacy={LEGACY_CAL_THRESHOLD:.3f}")
        ax.set_title(f"{cname} (Platt): Inner-OOF Illustrative Loss vs Threshold", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Calibrated PD Threshold")
        ax.set_ylabel("Illustrative Loss ($ / applicant)")
        ax.set_xlim(0.04, 0.13)
        y_slice = curves_per_app[:, (cal_grid >= 0.04) & (cal_grid <= 0.13)]
        ax.set_ylim(y_slice.min() - 25, y_slice.max() + 25)
        ax.legend(loc="upper right", fontsize=7.5)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Row 1: Fold-by-fold selected threshold comparison (Platt vs Isotonic)
        ax2 = axes[1, col_idx]
        folds = np.arange(1, OUTER_N_SPLITS + 1)
        ax2.plot(folds, t_sum["platt"]["fold_thresholds"], "s-", color="#2E7D32", linewidth=2, markersize=7, label="Platt inner-selected t_k*")
        ax2.plot(folds, t_sum["isotonic"]["fold_thresholds"], "^-", color="#1976D2", linewidth=2, markersize=7, label="Isotonic inner-selected t_k*")
        ax2.axhline(BAYES_THRESHOLD, color="#E65100", linestyle=":", linewidth=1.8, label=f"Bayes cutoff ({BAYES_THRESHOLD:.4f})")
        ax2.axhline(LEGACY_CAL_THRESHOLD, color="#6A1B9A", linestyle="-.", linewidth=1.4, label=f"Legacy Step 6 ({LEGACY_CAL_THRESHOLD:.3f})")
        ax2.set_title(f"{cname}: Outer-Fold Selected Threshold Stability", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Outer Fold Index")
        ax2.set_ylabel("Selected Calibrated PD Threshold")
        ax2.set_xticks(folds)
        ax2.legend(loc="best", fontsize=8.0)
        ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Step 6 Remediation v1: Loss-Curve Flatness & Threshold Stability (Illustrative USD 60k / USD 5k Costs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_optimism_bias_comparison(bias_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for idx, cname in enumerate(["Candidate_B", "Candidate_C"]):
        ax = axes[idx]
        sub = bias_df[bias_df["Candidate"] == cname].copy()
        methods = ["raw", "platt", "isotonic"]
        x = np.arange(len(methods))
        w = 0.25

        in_samp = [float(sub[sub["Method"] == m]["InSample_Loss_Per_Applicant"].iloc[0]) for m in methods]
        nested = [float(sub[sub["Method"] == m]["Nested_OOF_Loss_Per_Applicant"].iloc[0]) for m in methods]
        val_l = [float(sub[sub["Method"] == m]["Val_FoldMedian_Loss_Per_Applicant"].iloc[0]) for m in methods]

        b1 = ax.bar(x - w, in_samp, width=w, color="#EF9A9A", edgecolor="#B71C1C", label="Naive In-Sample (Train)")
        b2 = ax.bar(x, nested, width=w, color="#90CAF9", edgecolor="#0D47A1", label="Nested 5x5 OOF (Train Held-Out)")
        b3 = ax.bar(x + w, val_l, width=w, color="#A5D6A7", edgecolor="#1B5E20", label="Untouched Val (Fold-Median t)")

        for bars in [b1, b2, b3]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"${h:,.0f}", ha="center", va="bottom", fontsize=7.5)

        ymin = min(in_samp + nested + val_l) - 35
        ymax = max(in_samp + nested + val_l) + 35
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(["Raw", "Platt-Logit", "Isotonic"], fontsize=10, fontweight="bold")
        ax.set_ylabel("Illustrative Expected Loss ($ / applicant)")
        ax.set_title(f"{cname}: In-Sample vs Nested OOF vs Untouched Val", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.suptitle("Step 6 Remediation v1: Calibration & Threshold Optimism-Bias Diagnostic (Illustrative Costs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    print("=== STEP 6 REMEDIATION v1: NESTED 5x5 CALIBRATION & THRESHOLD SELECTION ===")

    # 0. Capture pre-run SHA-256 snapshot of all protected existing artifacts
    protected_paths = collect_protected_paths()
    pre_hashes = snapshot_hashes(protected_paths)
    print(f"Captured pre-run SHA-256 hashes for {len(pre_hashes)} protected existing artifacts.")

    # Create isolated versioned output directories
    for d in [MODELS_OUT_DIR, DATA_OUT_DIR, REPORTS_OUT_DIR, FIGURES_OUT_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen upstream metadata, datasets, models, and predictions
    s51_dir = BASE_DIR / "models" / "step5_1"
    data_dir = BASE_DIR / "data" / "processed"
    with open(s51_dir / "feature_lists.json", "r", encoding="utf-8") as f:
        feat_lists = json.load(f)
    with open(s51_dir / "step5_1_metadata.json", "r", encoding="utf-8") as f:
        s51_meta = json.load(f)

    # Read legacy raw thresholds from step5_1_metadata.json (not hardcoded)
    legacy_raw_thresholds: Dict[str, float] = {}
    for entry in s51_meta["candidates"]:
        if entry["Candidate"].startswith("Candidate_B"):
            legacy_raw_thresholds["Candidate_B"] = float(entry["Threshold"])
        elif entry["Candidate"].startswith("Candidate_C"):
            legacy_raw_thresholds["Candidate_C"] = float(entry["Threshold"])
    assert set(legacy_raw_thresholds.keys()) == {"Candidate_B", "Candidate_C"}

    X_val_raw = pd.read_parquet(data_dir / "val_processed.parquet")
    y_train_df = pd.read_parquet(data_dir / "train_target.parquet")
    y_val_df = pd.read_parquet(data_dir / "val_target.parquet")

    oof_B_df = pd.read_parquet(s51_dir / "candidate_b_oof_predictions.parquet")
    oof_C_df = pd.read_parquet(s51_dir / "candidate_c_oof_predictions.parquet")
    val_B_saved = pd.read_parquet(s51_dir / "candidate_b_val_predictions.parquet")
    val_C_saved = pd.read_parquet(s51_dir / "candidate_c_val_predictions.parquet")

    # 2. Strict ID, target, uniqueness, row-count & leakage checks
    print("\n=== 1. STRICT ALIGNMENT, UNIQUENESS, HYGIENE & INFERENCE VERIFICATION ===")
    assert y_train_df["SK_ID_CURR"].is_unique, "Duplicate SK_ID_CURR in train_target!"
    assert y_val_df["SK_ID_CURR"].is_unique, "Duplicate SK_ID_CURR in val_target!"
    assert len(X_val_raw) == len(y_val_df), "val_processed row count != val_target row count!"

    train_ids = set(y_train_df["SK_ID_CURR"].tolist())
    val_ids = set(y_val_df["SK_ID_CURR"].tolist())
    id_overlap = len(train_ids & val_ids)
    assert id_overlap == 0, f"Validation leakage detected: SK_ID_CURR overlap={id_overlap}"

    for label, df, ref in [
        ("oof_B_df", oof_B_df, y_train_df),
        ("oof_C_df", oof_C_df, y_train_df),
        ("val_B_saved", val_B_saved, y_val_df),
        ("val_C_saved", val_C_saved, y_val_df),
    ]:
        assert len(df) == len(ref), f"{label} row count mismatch: {len(df)} != {len(ref)}"
        assert df["SK_ID_CURR"].is_unique, f"Duplicate SK_ID_CURR in {label}!"
        assert np.array_equal(df["SK_ID_CURR"].values, ref["SK_ID_CURR"].values), f"SK_ID_CURR order mismatch in {label}!"
        assert np.array_equal(df["TARGET"].values, ref["TARGET"].values), f"TARGET mismatch in {label}!"

    assert_valid_probabilities(oof_B_df["oof_prob"].values, "oof_B_df.oof_prob")
    assert_valid_probabilities(oof_C_df["oof_prob"].values, "oof_C_df.oof_prob")
    assert_valid_probabilities(val_B_saved["y_prob"].values, "val_B_saved.y_prob")
    assert_valid_probabilities(val_C_saved["y_prob"].values, "val_C_saved.y_prob")

    # Feature schema & model inference parity verification
    X_val_clean = X_val_raw.copy()
    X_val_clean.columns = [re.sub(r"[^A-Za-z0-9_]+", "_", c) for c in X_val_raw.columns]

    model_B = joblib.load(s51_dir / "lightgbm_candidate_b_no_marital.joblib")
    model_C = joblib.load(s51_dir / "lightgbm_candidate_c_no_marital_no_age.joblib")
    cols_B = feat_lists["Candidate_B_features_180"]
    cols_C = feat_lists["Candidate_C_features_177"]

    assert model_B.n_features_in_ == 180 and list(model_B.feature_name_) == cols_B
    assert model_C.n_features_in_ == 177 and list(model_C.feature_name_) == cols_C
    assert "NAME_FAMILY_STATUS_TE" not in cols_B and not any("gender" in c.lower() for c in cols_B)
    assert not any(c in cols_C for c in ["NAME_FAMILY_STATUS_TE", "AGE_YEARS", "DAYS_BIRTH", "EMPLOYED_TO_AGE_RATIO"])

    val_prob_B = model_B.predict_proba(X_val_clean[cols_B])[:, 1]
    val_prob_C = model_C.predict_proba(X_val_clean[cols_C])[:, 1]
    assert_valid_probabilities(val_prob_B, "model_B.val_prob")
    assert_valid_probabilities(val_prob_C, "model_C.val_prob")

    diff_B = float(np.max(np.abs(val_prob_B - val_B_saved["y_prob"].values)))
    diff_C = float(np.max(np.abs(val_prob_C - val_C_saved["y_prob"].values)))
    assert diff_B <= INFERENCE_PARITY_TOL, f"Candidate B inference drift: {diff_B:.3e}"
    assert diff_C <= INFERENCE_PARITY_TOL, f"Candidate C inference drift: {diff_C:.3e}"

    y_train = y_train_df["TARGET"].values.astype(np.int64)
    y_val = y_val_df["TARGET"].values.astype(np.int64)
    train_sk_ids = y_train_df["SK_ID_CURR"].values
    val_sk_ids = y_val_df["SK_ID_CURR"].values

    print(f"Train rows={len(y_train):,} (default={y_train.mean():.6f}) | Val rows={len(y_val):,} (default={y_val.mean():.6f})")
    print(f"SK_ID_CURR overlap={id_overlap} | Duplicates=0 | TARGET alignment=EXACT (B & C, OOF & Val)")
    print(f"Inference parity max abs diff: B={diff_B:.2e}, C={diff_C:.2e} (tol={INFERENCE_PARITY_TOL:.1e})")
    print(f"Legacy raw thresholds from step5_1_metadata.json: B={legacy_raw_thresholds['Candidate_B']:.4f}, C={legacy_raw_thresholds['Candidate_C']:.4f}")

    # 3. Run nested 5x5 CV, holdout 60/40 diagnostic, naive reference & untouched val evaluation
    diagnostics: Dict[str, Any] = {
        "version": VERSION_TAG,
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "config": {
            "cost_fn_illustrative": COST_FN,
            "cost_fp_illustrative": COST_FP,
            "cost_ratio": COST_FN / COST_FP,
            "bayes_threshold": BAYES_THRESHOLD,
            "cost_disclaimer": "Illustrative, unvalidated assumptions ONLY — NOT empirically validated bank LGD/EAD/opportunity costs.",
            "logit_eps": LOGIT_EPS,
            "outer_n_splits": OUTER_N_SPLITS,
            "outer_random_state": OUTER_RANDOM_STATE,
            "inner_n_splits": INNER_N_SPLITS,
            "inner_seed_offset": INNER_SEED_OFFSET,
            "holdout_test_size": HOLDOUT_TEST_SIZE,
            "holdout_random_state": HOLDOUT_RANDOM_STATE,
            "legacy_cal_threshold": LEGACY_CAL_THRESHOLD,
            "legacy_raw_thresholds": legacy_raw_thresholds,
            "tie_breaking": {
                "calibrated": "Nearest tied minimum-loss threshold to BAYES_THRESHOLD (lower on secondary tie).",
                "raw": "Lower-median of tied minimum-loss thresholds.",
            },
        },
        "integrity_checks": {
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "train_default_rate": float(y_train.mean()),
            "val_default_rate": float(y_val.mean()),
            "sk_id_overlap": int(id_overlap),
            "duplicates_found": 0,
            "target_alignment_verified": True,
            "oof_and_val_prob_hygiene_verified": True,
            "candidate_b_features": len(cols_B),
            "candidate_c_features": len(cols_C),
            "max_inference_diff_b": diff_B,
            "max_inference_diff_c": diff_C,
        },
        "limitations": [
            "Step 5.1 did NOT persist base-model CV fold IDs in candidate_{b,c}_oof_predictions.parquet.",
            "Preprocessing (preprocess_data.py) used a single 5-fold OOF target-encoding pass on train.",
            "Therefore, while calibration and threshold selection are strictly nested within the persisted OOF arrays and completely isolated from the untouched validation set, this remediation does NOT claim complete end-to-end nested independence across preprocessing, base-model training, calibration, and thresholding.",
            "COST_FN=$60,000 and COST_FP=$5,000 are illustrative assumptions, not validated business costs.",
            "This report does NOT certify fairness approval, regulatory compliance (e.g., 12 CFR § 1002.6(b)(2) / ECOA / SR 11-7), or production readiness.",
        ],
        "candidates": {},
    }

    nested_results: Dict[str, Any] = {}
    val_dfs: Dict[str, pd.DataFrame] = {}
    prob_rows: List[Dict[str, Any]] = []
    thresh_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    bias_rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []

    for cname, oof_p, val_p in [
        ("Candidate_B", oof_B_df["oof_prob"].values, val_prob_B),
        ("Candidate_C", oof_C_df["oof_prob"].values, val_prob_C),
    ]:
        print(f"\n=== 2. PROCESSING {cname} ===")
        leg_raw_t = legacy_raw_thresholds[cname]
        prefix = cname.lower()

        # A. Strictly nested 5x5 CV
        nested = run_nested_calibration_cv(
            oof_raw_prob=oof_p,
            y_train=y_train,
            sk_ids=train_sk_ids,
            candidate_name=cname,
            legacy_raw_thresh=leg_raw_t,
        )
        nested_results[cname] = nested

        # B. Separate 60/40 holdout sensitivity diagnostic
        holdout_res, holdout_art = run_holdout_6040_diagnostic(
            oof_raw_prob=oof_p,
            y_train=y_train,
            val_raw_prob=val_p,
            y_val=y_val,
            candidate_name=cname,
            legacy_raw_thresh=leg_raw_t,
        )

        # C. Naive in-sample reference (strictly for optimism-bias measurement)
        naive_res = run_naive_insample_reference(oof_p, y_train, leg_raw_t)

        # D. Final train-only calibrators fitted on full 246,008 training OOF (zero val access)
        platt_final, platt_final_meta = fit_platt_logit(oof_p, y_train)
        iso_final, iso_final_meta = fit_isotonic_calibrator(oof_p, y_train)

        val_platt_final, clip_lo_vf, clip_hi_vf = predict_platt_logit(platt_final, val_p)
        val_iso_final = iso_final.predict(val_p)
        assert_valid_probabilities(val_iso_final, f"{cname}.val_iso_final")
        platt_final_meta.update({"n_clipped_low_val": clip_lo_vf, "n_clipped_high_val": clip_hi_vf})

        val_rank_chk = verify_platt_rank_preservation(
            y_val, val_p, val_platt_final, platt_final_meta, f"{cname}/final_val"
        )

        # 5-fold mean ensemble stability cross-check (never selected using y_val)
        val_platt_fold_mean = np.mean(
            [predict_platt_logit(c, val_p)[0] for c in nested["outer_calibrators"]["platt"]],
            axis=0,
        )
        val_iso_fold_mean = np.mean(
            [c.predict(val_p) for c in nested["outer_calibrators"]["isotonic"]],
            axis=0,
        )
        assert_valid_probabilities(val_platt_fold_mean, f"{cname}.val_platt_fold_mean")
        assert_valid_probabilities(val_iso_fold_mean, f"{cname}.val_iso_fold_mean")

        ensemble_diff = {
            "platt_max_abs_diff_final_vs_fold_mean": float(np.max(np.abs(val_platt_final - val_platt_fold_mean))),
            "platt_mean_abs_diff_final_vs_fold_mean": float(np.mean(np.abs(val_platt_final - val_platt_fold_mean))),
            "isotonic_max_abs_diff_final_vs_fold_mean": float(np.max(np.abs(val_iso_final - val_iso_fold_mean))),
            "isotonic_mean_abs_diff_final_vs_fold_mean": float(np.mean(np.abs(val_iso_final - val_iso_fold_mean))),
        }

        # Locked train-only thresholds for untouched validation evaluation
        t_med_raw = nested["thresh_summary"]["raw"]["median"]
        t_med_platt = nested["thresh_summary"]["platt"]["median"]
        t_med_iso = nested["thresh_summary"]["isotonic"]["median"]

        t_pool_raw = nested["pooled_nested_metrics"]["raw"]["single_level_oof_thresh"]
        t_pool_platt = nested["pooled_nested_metrics"]["platt"]["single_level_oof_thresh"]
        t_pool_iso = nested["pooled_nested_metrics"]["isotonic"]["single_level_oof_thresh"]

        val_eval = {
            "raw": {
                "prob_metrics": compute_probability_metrics(y_val, val_p),
                "at_nested_fold_median": eval_at_threshold(y_val, val_p, t_med_raw),
                "at_single_level_oof": eval_at_threshold(y_val, val_p, t_pool_raw),
                "at_holdout_6040": holdout_res["methods"]["raw"]["val_thresh_metrics"],
                "at_legacy_step6": eval_at_threshold(y_val, val_p, leg_raw_t),
            },
            "platt": {
                "prob_metrics": compute_probability_metrics(y_val, val_platt_final),
                "prob_metrics_fold_mean_check": compute_probability_metrics(y_val, val_platt_fold_mean),
                "at_nested_fold_median": eval_at_threshold(y_val, val_platt_final, t_med_platt),
                "at_single_level_oof": eval_at_threshold(y_val, val_platt_final, t_pool_platt),
                "at_holdout_6040": eval_at_threshold(y_val, val_platt_final, holdout_res["methods"]["platt"]["selected_thresh_40pct"]),
                "at_bayes_benchmark": eval_at_threshold(y_val, val_platt_final, BAYES_THRESHOLD),
                "at_legacy_step6_075": eval_at_threshold(y_val, val_platt_final, LEGACY_CAL_THRESHOLD),
            },
            "isotonic": {
                "prob_metrics": compute_probability_metrics(y_val, val_iso_final),
                "prob_metrics_fold_mean_check": compute_probability_metrics(y_val, val_iso_fold_mean),
                "at_nested_fold_median": eval_at_threshold(y_val, val_iso_final, t_med_iso),
                "at_single_level_oof": eval_at_threshold(y_val, val_iso_final, t_pool_iso),
                "at_holdout_6040": eval_at_threshold(y_val, val_iso_final, holdout_res["methods"]["isotonic"]["selected_thresh_40pct"]),
                "at_bayes_benchmark": eval_at_threshold(y_val, val_iso_final, BAYES_THRESHOLD),
                "at_legacy_step6_075": eval_at_threshold(y_val, val_iso_final, LEGACY_CAL_THRESHOLD),
            },
        }

        # Summarize all 32 Platt rank checks per candidate (25 inner + 5 outer + 1 final + 1 holdout6040)
        all_rank_checks = nested["platt_rank_checks"] + [
            val_rank_chk,
            holdout_res["platt_rank_checks"]["thresh40"],
            holdout_res["platt_rank_checks"]["val"],
        ]
        n_pos_slope = sum(1 for r in all_rank_checks if r["positive_slope"])
        n_auc_ok = sum(1 for r in all_rank_checks if r["roc_auc_preserved"])
        max_auc_diff = max(r["abs_roc_auc_diff"] for r in all_rank_checks)

        # Persist model & calibrator artifacts
        joblib.dump(platt_final, MODELS_OUT_DIR / f"{prefix}_platt_final.joblib")
        joblib.dump(iso_final, MODELS_OUT_DIR / f"{prefix}_isotonic_final.joblib")
        joblib.dump(nested["outer_calibrators"], MODELS_OUT_DIR / f"{prefix}_outer_fold_calibrators.joblib")
        joblib.dump(holdout_art, MODELS_OUT_DIR / f"{prefix}_holdout6040_calibrators.joblib")

        # Persist prediction datasets
        nested["nested_oof_df"].to_parquet(
            DATA_OUT_DIR / f"{prefix}_nested_oof_predictions.parquet", index=False
        )
        val_out_df = pd.DataFrame({
            "SK_ID_CURR": val_sk_ids,
            "TARGET": y_val,
            "raw_prob": val_p,
            "platt_pd_final": val_platt_final,
            "isotonic_pd_final": val_iso_final,
            "platt_pd_fold_mean": val_platt_fold_mean,
            "isotonic_pd_fold_mean": val_iso_fold_mean,
        })
        val_out_df.to_parquet(DATA_OUT_DIR / f"{prefix}_val_calibrated_v1.parquet", index=False)
        val_dfs[cname] = val_out_df

        # Assemble diagnostics dict
        diagnostics["candidates"][cname] = {
            "legacy_raw_threshold": leg_raw_t,
            "final_fit_meta": {"platt": platt_final_meta, "isotonic": iso_final_meta},
            "ensemble_stability_val": ensemble_diff,
            "platt_sign_and_rank_summary": {
                "total_checks": len(all_rank_checks),
                "positive_slope_count": n_pos_slope,
                "roc_auc_preserved_count": n_auc_ok,
                "max_abs_roc_auc_diff": float(max_auc_diff),
                "any_unexpected_sign": n_pos_slope != len(all_rank_checks),
            },
            "platt_final_val_rank_check": val_rank_chk,
            "nested_5x5": {
                "threshold_summary": nested["thresh_summary"],
                "pooled_nested_metrics": nested["pooled_nested_metrics"],
                "fold_records": nested["fold_records"],
                "inner_platt_slope_min": float(min(d["slope"] for d in nested["inner_platt_diagnostics"])),
                "inner_platt_slope_max": float(max(d["slope"] for d in nested["inner_platt_diagnostics"])),
                "inner_platt_all_positive_slope": all(d["positive_slope"] for d in nested["inner_platt_diagnostics"]),
                "inner_iso_all_monotone": all(d["is_monotone_non_decreasing"] for d in nested["inner_iso_diagnostics"]),
                "inner_iso_unique_outputs_mean": float(np.mean([d["n_unique_outputs_on_fit"] for d in nested["inner_iso_diagnostics"]])),
            },
            "holdout_6040_diagnostic": holdout_res,
            "naive_insample_reference": naive_res,
            "untouched_validation": val_eval,
        }

        # Populate CSV rows
        for m_key in ["raw", "platt", "isotonic"]:
            # Probability metrics table
            for stage, pm in [
                ("Naive_InSample_Train", naive_res[m_key]["prob_metrics"]),
                ("Nested_5x5_OOF_Train", nested["pooled_nested_metrics"][m_key]["prob_metrics"]),
                ("Holdout_6040_Thresh40", holdout_res["methods"][m_key]["thresh40_prob_metrics"]),
                ("Untouched_Val_FinalFit", val_eval[m_key]["prob_metrics"]),
            ]:
                prob_rows.append({"Candidate": cname, "Method": m_key, "Stage": stage, **pm})

            if m_key in ("platt", "isotonic"):
                prob_rows.append({
                    "Candidate": cname,
                    "Method": m_key,
                    "Stage": "Untouched_Val_FoldMeanCheck",
                    **val_eval[m_key]["prob_metrics_fold_mean_check"],
                })
                prob_rows.append({
                    "Candidate": cname,
                    "Method": m_key,
                    "Stage": "Untouched_Val_Holdout6040Fit",
                    **holdout_res["methods"][m_key]["val_prob_metrics"],
                })

            # Threshold metrics table
            t_entries = [
                ("Naive_InSample_Train_Fine", naive_res[m_key]["thresh_metrics_fine"]),
                ("Nested_5x5_OOF_FoldSpecificT", nested["pooled_nested_metrics"][m_key]["thresh_metrics_nested_fold_t"]),
                ("Holdout_6040_Thresh40", holdout_res["methods"][m_key]["thresh40_thresh_metrics"]),
                ("Untouched_Val_NestedFoldMedian", val_eval[m_key]["at_nested_fold_median"]),
                ("Untouched_Val_SingleLevelOOF", val_eval[m_key]["at_single_level_oof"]),
                ("Untouched_Val_Holdout6040", val_eval[m_key]["at_holdout_6040"]),
            ]
            if m_key == "raw":
                t_entries.append(("Untouched_Val_LegacyStep6", val_eval[m_key]["at_legacy_step6"]))
            else:
                t_entries.append(("Untouched_Val_Bayes_7_69pct", val_eval[m_key]["at_bayes_benchmark"]))
                t_entries.append(("Untouched_Val_LegacyStep6_075", val_eval[m_key]["at_legacy_step6_075"]))

            for policy_lbl, tm in t_entries:
                thresh_rows.append({"Candidate": cname, "Method": m_key, "Policy_Stage": policy_lbl, **tm})

            # Fold stability table
            for fr in nested["fold_records"]:
                fm = fr[m_key]
                row = {
                    "Candidate": cname,
                    "Method": m_key,
                    "Outer_Fold": fr["outer_fold"],
                    "N_Outer_Tr": fr["n_outer_tr"],
                    "N_Outer_Va": fr["n_outer_va"],
                    "Outer_Va_Default_Rate": fr["outer_va_default_rate"],
                    "Inner_Selected_Thresh": fm["inner_selected_thresh"],
                    "Inner_Min_Loss_M": fm["inner_min_loss_m"],
                    "Inner_N_Ties": fm["inner_n_ties"],
                    "Outer_Va_Loss_M": fm["thresh_metrics"]["expected_loss_m"],
                    "Outer_Va_Loss_Per_Applicant": fm["thresh_metrics"]["loss_per_applicant"],
                    "Outer_Va_Precision": fm["thresh_metrics"]["precision"],
                    "Outer_Va_Recall": fm["thresh_metrics"]["recall"],
                    "Outer_Va_F1": fm["thresh_metrics"]["f1"],
                    "Outer_Va_ROC_AUC": fm["prob_metrics"]["roc_auc"],
                    "Outer_Va_PR_AUC": fm["prob_metrics"]["pr_auc"],
                    "Outer_Va_Brier": fm["prob_metrics"]["brier"],
                    "Outer_Va_LogLoss": fm["prob_metrics"]["log_loss"],
                    "Outer_Va_ECE_EW10": fm["prob_metrics"]["ece_equal_width_10"],
                    "Outer_Va_ECE_Q10": fm["prob_metrics"]["ece_quantile_10"],
                }
                if m_key == "platt":
                    row["Platt_Slope"] = fm["outer_fit_meta"]["slope"]
                    row["Platt_Intercept"] = fm["outer_fit_meta"]["intercept"]
                    row["Platt_Positive_Slope"] = fm["outer_fit_meta"]["positive_slope"]
                    row["Platt_Clip_Low_Eval"] = fm["outer_fit_meta"]["n_clipped_low_eval"]
                    row["Platt_Clip_High_Eval"] = fm["outer_fit_meta"]["n_clipped_high_eval"]
                    row["Iso_Unique_Outputs"] = np.nan
                elif m_key == "isotonic":
                    row["Platt_Slope"] = np.nan
                    row["Platt_Intercept"] = np.nan
                    row["Platt_Positive_Slope"] = np.nan
                    row["Platt_Clip_Low_Eval"] = np.nan
                    row["Platt_Clip_High_Eval"] = np.nan
                    row["Iso_Unique_Outputs"] = fm["outer_fit_meta"]["n_unique_outputs_on_fit"]
                else:
                    row["Platt_Slope"] = np.nan
                    row["Platt_Intercept"] = np.nan
                    row["Platt_Positive_Slope"] = np.nan
                    row["Platt_Clip_Low_Eval"] = np.nan
                    row["Platt_Clip_High_Eval"] = np.nan
                    row["Iso_Unique_Outputs"] = np.nan
                fold_rows.append(row)

            # Optimism bias table
            in_loss_pa = naive_res[m_key]["thresh_metrics_fine"]["loss_per_applicant"]
            ne_loss_pa = nested["pooled_nested_metrics"][m_key]["thresh_metrics_nested_fold_t"]["loss_per_applicant"]
            va_loss_pa = val_eval[m_key]["at_nested_fold_median"]["loss_per_applicant"]
            in_brier = naive_res[m_key]["prob_metrics"]["brier"]
            ne_brier = nested["pooled_nested_metrics"][m_key]["prob_metrics"]["brier"]
            va_brier = val_eval[m_key]["prob_metrics"]["brier"]
            in_ll = naive_res[m_key]["prob_metrics"]["log_loss"]
            ne_ll = nested["pooled_nested_metrics"][m_key]["prob_metrics"]["log_loss"]
            va_ll = val_eval[m_key]["prob_metrics"]["log_loss"]
            in_ece_q = naive_res[m_key]["prob_metrics"]["ece_quantile_10"]
            ne_ece_q = nested["pooled_nested_metrics"][m_key]["prob_metrics"]["ece_quantile_10"]
            va_ece_q = val_eval[m_key]["prob_metrics"]["ece_quantile_10"]
            bias_rows.append({
                "Candidate": cname,
                "Method": m_key,
                "InSample_Thresh": naive_res[m_key]["in_sample_thresh_fine"],
                "Nested_FoldMedian_Thresh": nested["thresh_summary"][m_key]["median"],
                "Nested_Thresh_Std": nested["thresh_summary"][m_key]["std"],
                "InSample_Loss_Per_Applicant": in_loss_pa,
                "Nested_OOF_Loss_Per_Applicant": ne_loss_pa,
                "Val_FoldMedian_Loss_Per_Applicant": va_loss_pa,
                "Optimism_Loss_PA_NestedMinusInSample": ne_loss_pa - in_loss_pa,
                "Optimism_Loss_M_TrainScaled_NestedMinusInSample": (ne_loss_pa - in_loss_pa) * len(y_train) / 1e6,
                "ValMinusNested_Loss_PA": va_loss_pa - ne_loss_pa,
                "InSample_Brier": in_brier,
                "Nested_Brier": ne_brier,
                "Val_Brier": va_brier,
                "Optimism_Brier_NestedMinusInSample": ne_brier - in_brier,
                "InSample_LogLoss": in_ll,
                "Nested_LogLoss": ne_ll,
                "Val_LogLoss": va_ll,
                "Optimism_LogLoss_NestedMinusInSample": ne_ll - in_ll,
                "InSample_ECE_Q10": in_ece_q,
                "Nested_ECE_Q10": ne_ece_q,
                "Val_ECE_Q10": va_ece_q,
                "Optimism_ECE_Q10_NestedMinusInSample": ne_ece_q - in_ece_q,
            })

            # Separate 60/40 sensitivity table
            hm = holdout_res["methods"][m_key]
            sens_rows.append({
                "Candidate": cname,
                "Method": m_key,
                "N_CalFit_60pct": holdout_res["n_cal_fit_60pct"],
                "N_ThreshSelect_40pct": holdout_res["n_thresh_select_40pct"],
                "Holdout_Selected_Thresh": hm["selected_thresh_40pct"],
                "Nested_FoldMedian_Thresh": nested["thresh_summary"][m_key]["median"],
                "Thresh_Diff_HoldoutMinusNested": hm["selected_thresh_40pct"] - nested["thresh_summary"][m_key]["median"],
                "Holdout40_Loss_Per_Applicant": hm["thresh40_thresh_metrics"]["loss_per_applicant"],
                "Val_Loss_M_At_Holdout_T": hm["val_thresh_metrics"]["expected_loss_m"],
                "Val_Loss_M_At_NestedMedian_T": val_eval[m_key]["at_nested_fold_median"]["expected_loss_m"],
                "Val_Brier_6040": hm["val_prob_metrics"]["brier"],
                "Val_Brier_FinalFit": val_eval[m_key]["prob_metrics"]["brier"],
                "Val_LogLoss_6040": hm["val_prob_metrics"]["log_loss"],
                "Val_ECE_Q10_6040": hm["val_prob_metrics"]["ece_quantile_10"],
            })

        # Console summary
        print(f"  Platt sign/rank checks: {n_pos_slope}/{len(all_rank_checks)} positive slope | {n_auc_ok}/{len(all_rank_checks)} ROC-AUC preserved (max diff={max_auc_diff:.2e})")
        print(f"  Fold-median locked thresholds: Raw={t_med_raw:.4f}, Platt={t_med_platt:.6f}, Isotonic={t_med_iso:.6f}")
        print(
            f"  Untouched Val Loss (Fold-Median t, illustrative): "
            f"Raw=${val_eval['raw']['at_nested_fold_median']['expected_loss_m']:.3f}M | "
            f"Platt=${val_eval['platt']['at_nested_fold_median']['expected_loss_m']:.3f}M | "
            f"Isotonic=${val_eval['isotonic']['at_nested_fold_median']['expected_loss_m']:.3f}M"
        )
        print(
            f"  Untouched Val Loss (Bayes 7.69% benchmark): "
            f"Platt=${val_eval['platt']['at_bayes_benchmark']['expected_loss_m']:.3f}M | "
            f"Isotonic=${val_eval['isotonic']['at_bayes_benchmark']['expected_loss_m']:.3f}M"
        )
        print(
            f"  Untouched Val ROC/PR/Brier/LogLoss: "
            f"Raw=({val_eval['raw']['prob_metrics']['roc_auc']:.5f}, {val_eval['raw']['prob_metrics']['pr_auc']:.5f}, {val_eval['raw']['prob_metrics']['brier']:.5f}, {val_eval['raw']['prob_metrics']['log_loss']:.5f}) | "
            f"Platt=({val_eval['platt']['prob_metrics']['roc_auc']:.5f}, {val_eval['platt']['prob_metrics']['pr_auc']:.5f}, {val_eval['platt']['prob_metrics']['brier']:.5f}, {val_eval['platt']['prob_metrics']['log_loss']:.5f}) | "
            f"Iso=({val_eval['isotonic']['prob_metrics']['roc_auc']:.5f}, {val_eval['isotonic']['prob_metrics']['pr_auc']:.5f}, {val_eval['isotonic']['prob_metrics']['brier']:.5f}, {val_eval['isotonic']['prob_metrics']['log_loss']:.5f})"
        )

    # 4. Save CSV tables
    prob_df = pd.DataFrame(prob_rows)
    thresh_df = pd.DataFrame(thresh_rows)
    fold_df = pd.DataFrame(fold_rows)
    bias_df = pd.DataFrame(bias_rows)
    sens_df = pd.DataFrame(sens_rows)

    prob_df.to_csv(REPORTS_OUT_DIR / "step6_remediation_probability_metrics_v1.csv", index=False)
    thresh_df.to_csv(REPORTS_OUT_DIR / "step6_remediation_threshold_metrics_v1.csv", index=False)
    fold_df.to_csv(REPORTS_OUT_DIR / "step6_remediation_fold_stability_v1.csv", index=False)
    bias_df.to_csv(REPORTS_OUT_DIR / "step6_remediation_optimism_bias_v1.csv", index=False)
    sens_df.to_csv(REPORTS_OUT_DIR / "step6_remediation_sensitivity_6040_v1.csv", index=False)

    # 5. Save figures (24, 25, 26)
    plot_reliability_curves(val_dfs, diagnostics, FIGURES_OUT_DIR / "24_remediation_reliability_curves_b_vs_c.png")
    plot_threshold_loss_and_stability(nested_results, diagnostics, FIGURES_OUT_DIR / "25_remediation_threshold_loss_and_fold_stability.png")
    plot_optimism_bias_comparison(bias_df, FIGURES_OUT_DIR / "26_remediation_optimism_bias_comparison.png")

    # 6. Save JSON diagnostics
    diagnostics["elapsed_seconds"] = float(time.time() - t_start)
    with open(MODELS_OUT_DIR / "remediation_diagnostics_v1.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    # 7. Verify post-run SHA-256 immutability of all protected existing artifacts
    post_hashes = snapshot_hashes(protected_paths)
    changed_files = [k for k in pre_hashes if pre_hashes[k] != post_hashes.get(k)]
    missing_files = [k for k in pre_hashes if k not in post_hashes]
    added_protected = [k for k in post_hashes if k not in pre_hashes]
    assert not changed_files, f"PROTECTED ARTIFACTS MODIFIED: {changed_files}"
    assert not missing_files, f"PROTECTED ARTIFACTS MISSING: {missing_files}"
    assert not added_protected, f"UNEXPECTED FILES IN PROTECTED DIRS: {added_protected}"

    # Hash all generated outputs in versioned dirs (excluding the manifest itself)
    created_files: List[Path] = []
    for d in [MODELS_OUT_DIR, DATA_OUT_DIR, REPORTS_OUT_DIR]:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.name != "integrity_manifest_sha256.json":
                created_files.append(p)
    created_hashes = snapshot_hashes(created_files)

    manifest = {
        "version": VERSION_TAG,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protected_artifact_count": len(pre_hashes),
        "protected_immutability_verified": True,
        "changed_protected_files": changed_files,
        "missing_protected_files": missing_files,
        "added_protected_files": added_protected,
        "protected_pre_run_sha256": pre_hashes,
        "protected_post_run_sha256": post_hashes,
        "created_outputs_sha256": created_hashes,
    }
    with open(MODELS_OUT_DIR / "integrity_manifest_sha256.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== COMPLETE ({diagnostics['elapsed_seconds']:.2f}s) ===")
    print(f"Protected artifacts verified unchanged: {len(pre_hashes)}/{len(pre_hashes)} (SHA-256 exact match)")
    print(f"Generated outputs hashed in manifest: {len(created_hashes)}")


if __name__ == "__main__":
    main()
