"""
Automated Verification & Audit Test Suite for Step 6 Remediation v1.

Run with:
    C:\\Users\\Alka\\anaconda3\\python.exe -m unittest scripts/step6/test_step6_remediation_v1.py -v
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import step6_calibration_threshold_remediation_v1 as rem


class TestStep6RemediationV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.diag_path = rem.MODELS_OUT_DIR / "remediation_diagnostics_v1.json"
        cls.manifest_path = rem.MODELS_OUT_DIR / "integrity_manifest_sha256.json"
        with open(cls.diag_path, "r", encoding="utf-8") as f:
            cls.diag = json.load(f)
        with open(cls.manifest_path, "r", encoding="utf-8") as f:
            cls.manifest = json.load(f)

        cls.y_train_df = pd.read_parquet(rem.BASE_DIR / "data" / "processed" / "train_target.parquet")
        cls.y_val_df = pd.read_parquet(rem.BASE_DIR / "data" / "processed" / "val_target.parquet")
        cls.oof_B_raw = pd.read_parquet(rem.BASE_DIR / "models" / "step5_1" / "candidate_b_oof_predictions.parquet")
        cls.oof_C_raw = pd.read_parquet(rem.BASE_DIR / "models" / "step5_1" / "candidate_c_oof_predictions.parquet")
        cls.val_B_raw = pd.read_parquet(rem.BASE_DIR / "models" / "step5_1" / "candidate_b_val_predictions.parquet")
        cls.val_C_raw = pd.read_parquet(rem.BASE_DIR / "models" / "step5_1" / "candidate_c_val_predictions.parquet")

        cls.nested_B = pd.read_parquet(rem.DATA_OUT_DIR / "candidate_b_nested_oof_predictions.parquet")
        cls.nested_C = pd.read_parquet(rem.DATA_OUT_DIR / "candidate_c_nested_oof_predictions.parquet")
        cls.val_cal_B = pd.read_parquet(rem.DATA_OUT_DIR / "candidate_b_val_calibrated_v1.parquet")
        cls.val_cal_C = pd.read_parquet(rem.DATA_OUT_DIR / "candidate_c_val_calibrated_v1.parquet")

        cls.prob_csv = pd.read_csv(rem.REPORTS_OUT_DIR / "step6_remediation_probability_metrics_v1.csv")
        cls.thresh_csv = pd.read_csv(rem.REPORTS_OUT_DIR / "step6_remediation_threshold_metrics_v1.csv")
        cls.fold_csv = pd.read_csv(rem.REPORTS_OUT_DIR / "step6_remediation_fold_stability_v1.csv")
        cls.bias_csv = pd.read_csv(rem.REPORTS_OUT_DIR / "step6_remediation_optimism_bias_v1.csv")
        cls.sens_csv = pd.read_csv(rem.REPORTS_OUT_DIR / "step6_remediation_sensitivity_6040_v1.csv")

    # 1. Immutability of protected existing artifacts
    def test_01_protected_artifacts_sha256_immutable(self) -> None:
        self.assertTrue(self.manifest["protected_immutability_verified"])
        self.assertEqual(self.manifest["changed_protected_files"], [])
        self.assertEqual(self.manifest["missing_protected_files"], [])
        self.assertEqual(self.manifest["added_protected_files"], [])
        self.assertEqual(
            self.manifest["protected_pre_run_sha256"],
            self.manifest["protected_post_run_sha256"],
        )
        # Re-hash live files on disk right now
        for rel_path, expected_hash in self.manifest["protected_pre_run_sha256"].items():
            full_path = rem.BASE_DIR / rel_path
            self.assertTrue(full_path.exists(), f"Missing protected file: {rel_path}")
            self.assertEqual(rem.sha256_file(full_path), expected_hash, f"Hash mismatch: {rel_path}")

    # 2. Expected generated artifact files exist and match manifest hashes
    def test_02_generated_pipeline_artifacts_exist_and_match_manifest(self) -> None:
        expected_rel = [
            "models/step6_remediation_v1/candidate_b_platt_final.joblib",
            "models/step6_remediation_v1/candidate_b_isotonic_final.joblib",
            "models/step6_remediation_v1/candidate_c_platt_final.joblib",
            "models/step6_remediation_v1/candidate_c_isotonic_final.joblib",
            "models/step6_remediation_v1/candidate_b_outer_fold_calibrators.joblib",
            "models/step6_remediation_v1/candidate_c_outer_fold_calibrators.joblib",
            "models/step6_remediation_v1/candidate_b_holdout6040_calibrators.joblib",
            "models/step6_remediation_v1/candidate_c_holdout6040_calibrators.joblib",
            "models/step6_remediation_v1/remediation_diagnostics_v1.json",
            "models/step6_remediation_v1/integrity_manifest_sha256.json",
            "data/processed/step6_remediation_v1/candidate_b_nested_oof_predictions.parquet",
            "data/processed/step6_remediation_v1/candidate_c_nested_oof_predictions.parquet",
            "data/processed/step6_remediation_v1/candidate_b_val_calibrated_v1.parquet",
            "data/processed/step6_remediation_v1/candidate_c_val_calibrated_v1.parquet",
            "reports/step6_remediation_v1/step6_remediation_probability_metrics_v1.csv",
            "reports/step6_remediation_v1/step6_remediation_threshold_metrics_v1.csv",
            "reports/step6_remediation_v1/step6_remediation_fold_stability_v1.csv",
            "reports/step6_remediation_v1/step6_remediation_optimism_bias_v1.csv",
            "reports/step6_remediation_v1/step6_remediation_sensitivity_6040_v1.csv",
            "reports/step6_remediation_v1/figures/24_remediation_reliability_curves_b_vs_c.png",
            "reports/step6_remediation_v1/figures/25_remediation_threshold_loss_and_fold_stability.png",
            "reports/step6_remediation_v1/figures/26_remediation_optimism_bias_comparison.png",
        ]
        for rel in expected_rel:
            p = rem.BASE_DIR / rel
            self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing or empty: {rel}")
            if rel in self.manifest["created_outputs_sha256"]:
                self.assertEqual(
                    rem.sha256_file(p),
                    self.manifest["created_outputs_sha256"][rel],
                    f"Output hash mismatch: {rel}",
                )

    # 3. ID uniqueness, disjointness, ordering & target alignment
    def test_03_id_and_target_alignment(self) -> None:
        self.assertTrue(self.y_train_df["SK_ID_CURR"].is_unique)
        self.assertTrue(self.y_val_df["SK_ID_CURR"].is_unique)
        overlap = set(self.y_train_df["SK_ID_CURR"]) & set(self.y_val_df["SK_ID_CURR"])
        self.assertEqual(len(overlap), 0)

        for name, df, ref in [
            ("oof_B_raw", self.oof_B_raw, self.y_train_df),
            ("oof_C_raw", self.oof_C_raw, self.y_train_df),
            ("nested_B", self.nested_B, self.y_train_df),
            ("nested_C", self.nested_C, self.y_train_df),
            ("val_B_raw", self.val_B_raw, self.y_val_df),
            ("val_C_raw", self.val_C_raw, self.y_val_df),
            ("val_cal_B", self.val_cal_B, self.y_val_df),
            ("val_cal_C", self.val_cal_C, self.y_val_df),
        ]:
            self.assertEqual(len(df), len(ref), f"{name} length mismatch")
            self.assertTrue(df["SK_ID_CURR"].is_unique, f"{name} duplicate IDs")
            np.testing.assert_array_equal(df["SK_ID_CURR"].values, ref["SK_ID_CURR"].values)
            np.testing.assert_array_equal(df["TARGET"].values, ref["TARGET"].values)

    # 4. Data hygiene on all saved probabilities & binary predictions
    def test_04_probability_hygiene_and_fold_coverage(self) -> None:
        for df, prob_cols in [
            (self.nested_B, ["oof_raw_prob", "nested_oof_platt_pd", "nested_oof_isotonic_pd"]),
            (self.nested_C, ["oof_raw_prob", "nested_oof_platt_pd", "nested_oof_isotonic_pd"]),
        ]:
            for col in prob_cols:
                rem.assert_valid_probabilities(df[col].values, col)
            self.assertEqual(set(df["outer_fold"].unique()), {1, 2, 3, 4, 5})
            for pcol in ["pred_nested_raw", "pred_nested_platt", "pred_nested_iso"]:
                self.assertTrue(set(df[pcol].unique()).issubset({0, 1}))

        for df in [self.val_cal_B, self.val_cal_C]:
            for col in ["raw_prob", "platt_pd_final", "isotonic_pd_final", "platt_pd_fold_mean", "isotonic_pd_fold_mean"]:
                rem.assert_valid_probabilities(df[col].values, col)

    # 5. Feature governance & inference parity (no retraining)
    def test_05_feature_governance_and_inference_parity(self) -> None:
        self.assertLessEqual(self.diag["integrity_checks"]["max_inference_diff_b"], rem.INFERENCE_PARITY_TOL)
        self.assertLessEqual(self.diag["integrity_checks"]["max_inference_diff_c"], rem.INFERENCE_PARITY_TOL)
        with open(rem.BASE_DIR / "models" / "step5_1" / "feature_lists.json", "r", encoding="utf-8") as f:
            fl = json.load(f)
        mB = joblib.load(rem.BASE_DIR / "models" / "step5_1" / "lightgbm_candidate_b_no_marital.joblib")
        mC = joblib.load(rem.BASE_DIR / "models" / "step5_1" / "lightgbm_candidate_c_no_marital_no_age.joblib")
        self.assertEqual(mB.n_features_in_, 180)
        self.assertEqual(mC.n_features_in_, 177)
        self.assertEqual(list(mB.feature_name_), fl["Candidate_B_features_180"])
        self.assertEqual(list(mC.feature_name_), fl["Candidate_C_features_177"])
        X_val_raw = pd.read_parquet(rem.BASE_DIR / "data" / "processed" / "val_processed.parquet")
        X_val_clean = X_val_raw.copy()
        X_val_clean.columns = [re.sub(r"[^A-Za-z0-9_]+", "_", c) for c in X_val_raw.columns]
        pB = mB.predict_proba(X_val_clean[fl["Candidate_B_features_180"]])[:, 1]
        pC = mC.predict_proba(X_val_clean[fl["Candidate_C_features_177"]])[:, 1]
        np.testing.assert_allclose(pB, self.val_cal_B["raw_prob"].values, rtol=0, atol=1e-12)
        np.testing.assert_allclose(pC, self.val_cal_C["raw_prob"].values, rtol=0, atol=1e-12)

    # 6. Vectorized loss curve matches sklearn confusion_matrix exactly
    def test_06_vectorized_loss_matches_sklearn(self) -> None:
        rng = np.random.RandomState(7)
        y = rng.randint(0, 2, size=500)
        p = rng.uniform(0.0, 1.0, size=500)
        # Inject exact ties on grid points
        p[:20] = 0.075
        p[20:40] = 0.07692307692307693
        grid = np.array([0.05, 0.075, rem.BAYES_THRESHOLD, 0.10, 0.25, 0.50, 0.90])
        vec_losses = rem.compute_loss_curve_vectorized(y, p, grid)
        for i, t in enumerate(grid):
            preds = (p >= t).astype(int)
            _, fp, fn, _ = confusion_matrix(y, preds, labels=[0, 1]).ravel()
            expected = fn * rem.COST_FN + fp * rem.COST_FP
            self.assertEqual(vec_losses[i], expected, f"Mismatch at t={t}")

    # 7. Platt sign check gate & monotonicity verification
    def test_07_platt_sign_check_and_negative_slope_guard(self) -> None:
        for cname in ["Candidate_B", "Candidate_C"]:
            s = self.diag["candidates"][cname]["platt_sign_and_rank_summary"]
            self.assertFalse(s["any_unexpected_sign"], f"{cname}: unexpected Platt slope sign!")
            self.assertEqual(s["positive_slope_count"], s["total_checks"])
            self.assertEqual(s["roc_auc_preserved_count"], s["total_checks"])
            self.assertLessEqual(s["max_abs_roc_auc_diff"], rem.ROC_AUC_PRESERVATION_TOL)

        # Synthetic negative-slope test: verify guard does NOT assert ROC-AUC preservation
        rng = np.random.RandomState(0)
        y_inv = np.concatenate([np.ones(200, dtype=int), np.zeros(200, dtype=int)])
        p_inv = np.clip(np.concatenate([rng.uniform(0.05, 0.4, 200), rng.uniform(0.6, 0.95, 200)]), 0.01, 0.99)
        with np.errstate(all="ignore"):
            import warnings as _w
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                lr_neg, meta_neg = rem.fit_platt_logit(p_inv, y_inv)
        self.assertFalse(meta_neg["positive_slope"])
        self.assertTrue(len(caught) >= 1)
        p_neg_out, _, _ = rem.predict_platt_logit(lr_neg, p_inv)
        chk = rem.verify_platt_rank_preservation(y_inv, p_inv, p_neg_out, meta_neg, "unit_test_negative")
        self.assertFalse(chk["checked_preservation"])
        self.assertFalse(chk["roc_auc_preserved"])

    # 8. Isotonic monotonicity on validation & outer fold calibrators
    def test_08_isotonic_monotonicity(self) -> None:
        for prefix, df in [("candidate_b", self.val_cal_B), ("candidate_c", self.val_cal_C)]:
            p_sorted = np.sort(df["raw_prob"].values)
            iso_final = joblib.load(rem.MODELS_OUT_DIR / f"{prefix}_isotonic_final.joblib")
            self.assertTrue(np.all(np.diff(iso_final.predict(p_sorted)) >= -1e-12))
            outer = joblib.load(rem.MODELS_OUT_DIR / f"{prefix}_outer_fold_calibrators.joblib")
            for iso_k in outer["isotonic"]:
                self.assertTrue(np.all(np.diff(iso_k.predict(p_sorted)) >= -1e-12))

    # 9. Leakage test: mutating validation labels cannot affect holdout/final calibrators or thresholds
    def test_09_validation_label_mutation_invariance(self) -> None:
        oof_p = self.oof_B_raw["oof_prob"].values
        y_tr = self.y_train_df["TARGET"].values
        val_p = self.val_B_raw["y_prob"].values
        y_val = self.y_val_df["TARGET"].values
        y_val_flipped = 1 - y_val

        res_orig, art_orig = rem.run_holdout_6040_diagnostic(oof_p, y_tr, val_p, y_val, "B_orig", 0.47)
        res_flip, art_flip = rem.run_holdout_6040_diagnostic(oof_p, y_tr, val_p, y_val_flipped, "B_flip", 0.47)

        self.assertEqual(res_orig["platt_fit_meta"]["slope"], res_flip["platt_fit_meta"]["slope"])
        self.assertEqual(res_orig["platt_fit_meta"]["intercept"], res_flip["platt_fit_meta"]["intercept"])
        for m in ["raw", "platt", "isotonic"]:
            self.assertEqual(
                res_orig["methods"][m]["selected_thresh_40pct"],
                res_flip["methods"][m]["selected_thresh_40pct"],
            )
        np.testing.assert_array_equal(art_orig["platt_60"].coef_, art_flip["platt_60"].coef_)

    # 10. Nested outer-fold isolation: mutating outer_va_k labels leaves inner preds, t_k*, and outer_tr_k calibrator bit-identical
    def test_10_outer_fold_isolation_invariant(self) -> None:
        oof_p = self.oof_B_raw["oof_prob"].values
        y_tr = self.y_train_df["TARGET"].values.copy()
        outer_skf = StratifiedKFold(n_splits=rem.OUTER_N_SPLITS, shuffle=True, random_state=rem.OUTER_RANDOM_STATE)
        outer_tr_idx, outer_va_idx = next(outer_skf.split(oof_p, y_tr))

        # Fixed split: flip every label in outer_va_1; outer_tr_1 must remain untouched
        y_tr_mut = y_tr.copy()
        y_tr_mut[outer_va_idx] = 1 - y_tr_mut[outer_va_idx]

        cal_grid = rem.build_calibrated_grid(rem.LEGACY_CAL_THRESHOLD)

        def run_outer_tr_only(y_vec: np.ndarray):
            p_otr = oof_p[outer_tr_idx]
            y_otr = y_vec[outer_tr_idx]
            in_skf = StratifiedKFold(n_splits=rem.INNER_N_SPLITS, shuffle=True, random_state=rem.INNER_SEED_OFFSET + 1)
            in_oof = np.zeros(len(outer_tr_idx), dtype=np.float64)
            for it, iv in in_skf.split(p_otr, y_otr):
                pl_i, _ = rem.fit_platt_logit(p_otr[it], y_otr[it])
                in_oof[iv], _, _ = rem.predict_platt_logit(pl_i, p_otr[iv])
            t_star, loss_star, _, _ = rem.select_optimal_threshold(y_otr, in_oof, cal_grid, "calibrated")
            pl_outer, meta = rem.fit_platt_logit(p_otr, y_otr)
            return in_oof, t_star, loss_star, meta["slope"], meta["intercept"]

        o1 = run_outer_tr_only(y_tr)
        o2 = run_outer_tr_only(y_tr_mut)
        np.testing.assert_array_equal(o1[0], o2[0])
        self.assertEqual(o1[1:], o2[1:])

        # Also assert this matches the saved outer fold 1 Platt diagnostics
        f1_diag = self.diag["candidates"]["Candidate_B"]["nested_5x5"]["fold_records"][0]["platt"]
        self.assertEqual(o1[1], f1_diag["inner_selected_thresh"])
        self.assertAlmostEqual(o1[3], f1_diag["outer_fit_meta"]["slope"], places=14)
        self.assertAlmostEqual(o1[4], f1_diag["outer_fit_meta"]["intercept"], places=14)

    # 11. Full reproducibility / determinism check against saved Candidate B nested parquet
    def test_11_reproducibility_determinism(self) -> None:
        rerun = rem.run_nested_calibration_cv(
            oof_raw_prob=self.oof_B_raw["oof_prob"].values,
            y_train=self.y_train_df["TARGET"].values,
            sk_ids=self.y_train_df["SK_ID_CURR"].values,
            candidate_name="Candidate_B",
            legacy_raw_thresh=self.diag["candidates"]["Candidate_B"]["legacy_raw_threshold"],
        )
        np.testing.assert_array_equal(
            rerun["nested_oof_df"]["nested_oof_platt_pd"].values,
            self.nested_B["nested_oof_platt_pd"].values,
        )
        np.testing.assert_array_equal(
            rerun["nested_oof_df"]["nested_oof_isotonic_pd"].values,
            self.nested_B["nested_oof_isotonic_pd"].values,
        )
        np.testing.assert_array_equal(
            rerun["nested_oof_df"]["pred_nested_platt"].values,
            self.nested_B["pred_nested_platt"].values,
        )
        np.testing.assert_array_equal(
            rerun["nested_oof_df"]["pred_nested_iso"].values,
            self.nested_B["pred_nested_iso"].values,
        )

    # 12. Confusion matrix & metric arithmetic consistency in CSV outputs
    def test_12_threshold_csv_arithmetic_consistency(self) -> None:
        for _, r in self.thresh_csv.iterrows():
            tn, fp, fn, tp = int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"])
            n = int(r["n_rows"])
            self.assertEqual(tn + fp + fn + tp, n)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            loss = fn * rem.COST_FN + fp * rem.COST_FP
            self.assertAlmostEqual(r["precision"], prec, places=12)
            self.assertAlmostEqual(r["recall"], rec, places=12)
            self.assertAlmostEqual(r["f1"], f1, places=12)
            self.assertAlmostEqual(r["expected_loss_dollars"], loss, places=6)
            self.assertAlmostEqual(r["expected_loss_m"], loss / 1e6, places=12)
            self.assertAlmostEqual(r["loss_per_applicant"], loss / n, places=10)

    # 13. 60/40 holdout split coverage & isolation metadata
    def test_13_holdout_6040_diagnostic_consistency(self) -> None:
        train_n = len(self.y_train_df)
        for _, r in self.sens_csv.iterrows():
            self.assertEqual(int(r["N_CalFit_60pct"]) + int(r["N_ThreshSelect_40pct"]), train_n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
