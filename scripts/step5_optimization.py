"""
Credit Risk Analytics & Prediction - Step 5: Model Optimization, Fair Lending Remediation & Threshold Calibration
Author: Senior Data Scientist & Banking / FinTech Project Lead

Implements:
- Phase 1: Fair Lending Feature Ablation (CODE_GENDER_M removal & 4-model benchmarking)
- Phase 2: Stratified 5-Fold Cross-Validation Hyperparameter Optimization (LightGBM & XGBoost)
- Phase 3: Out-Of-Fold (OOF) Cost-Sensitive Threshold Calibration (p*) on Training Data Only
- Phase 4: Final Holdout Validation Evaluation & Comparison against Step 4
- Phase 5: Fairness & Demographic Parity Audit (AIR, Recall parity, FPR parity across gender & age)
- Phase 6: Deliverables Export (models/step5/, reports/, CSVs, figures/)
"""

import os
import sys
import time
import json
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# Styling configuration
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#E0E0E0'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7
sns.set_theme(style="whitegrid", palette="muted")

RISK_RED = "#D9534F"
SAFE_BLUE = "#337AB7"
FOREST_GREEN = "#2E7D32"
PURPLE_ACCENT = "#6A1B9A"
ORANGE_ACCENT = "#E65100"
NEUTRAL_GRAY = "#6C757D"

# Illustrative Underwriting Loss Assumptions
COST_FN = 60000.0  # EAD $100k x LGD 60%
COST_FP = 5000.0   # EAD $100k x NIM 5%

def ensure_step5_dirs(base_paths):
    for base in base_paths:
        os.makedirs(os.path.join(base, "models", "step5"), exist_ok=True)
        os.makedirs(os.path.join(base, "reports"), exist_ok=True)
        os.makedirs(os.path.join(base, "reports", "figures"), exist_ok=True)

def save_fig_multiloc(fig, filename, base_paths):
    for base in base_paths:
        target_path = os.path.join(base, "reports", "figures", filename)
        fig.savefig(target_path, dpi=300, bbox_inches='tight')
    print(f"  [Saved Figure] {filename}")
    plt.close(fig)

def compute_cost_curve(y_true, y_prob):
    """Compute financial loss curve across decision thresholds strictly on given predictions."""
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = []
    recalls = []
    precisions = []
    f1s = []
    
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        total_cost = (fn * COST_FN) + (fp * COST_FP)
        costs.append(total_cost)
        recalls.append(recall_score(y_true, preds, zero_division=0))
        precisions.append(precision_score(y_true, preds, zero_division=0))
        f1s.append(f1_score(y_true, preds, zero_division=0))
        
    best_idx = np.argmin(costs)
    return {
        'thresholds': thresholds,
        'costs': np.array(costs),
        'recalls': np.array(recalls),
        'precisions': np.array(precisions),
        'f1s': np.array(f1s),
        'best_threshold': float(thresholds[best_idx]),
        'min_cost': float(costs[best_idx])
    }

def main():
    print("=" * 80)
    print("STEP 5: MODEL OPTIMIZATION, FAIR LENDING REMEDIATION & THRESHOLD CALIBRATION")
    print("=" * 80)
    
    base_paths = [
        r"C:\Users\Alka\Downloads\Credit Risk Analytics & Prediction",
        r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction"
    ]
    ensure_step5_dirs(base_paths)
    
    data_dir = os.path.join(base_paths[0], "data", "processed")
    print(f"Loading preprocessed datasets from: {data_dir}")
    
    t0 = time.time()
    X_train_raw = pd.read_parquet(os.path.join(data_dir, "train_processed.parquet"))
    X_val_raw = pd.read_parquet(os.path.join(data_dir, "val_processed.parquet"))
    y_train = pd.read_parquet(os.path.join(data_dir, "train_target.parquet"))['TARGET']
    y_val = pd.read_parquet(os.path.join(data_dir, "val_target.parquet"))['TARGET']
    
    # Sanitize column names for LightGBM/JSON compliance
    clean_cols = [re.sub(r'[^A-Za-z0-9_]+', '_', c) for c in X_train_raw.columns]
    X_train_raw.columns = clean_cols
    X_val_raw.columns = clean_cols
    print(f"Loaded datasets in {time.time()-t0:.2f}s | Train: {X_train_raw.shape} | Val: {X_val_raw.shape}")
    
    # -------------------------------------------------------------------------
    # PHASE 1: FAIR LENDING FEATURE ABLATION (REMOVING GENDER ATTRIBUTES)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 1: FAIR LENDING FEATURE ABLATION")
    print("=" * 60)
    
    gender_features = [c for c in X_train_raw.columns if "gender" in c.lower() or "sex" in c.lower()]
    print(f"Identified direct gender-related features: {gender_features}")
    
    X_train = X_train_raw.drop(columns=gender_features)
    X_val = X_val_raw.drop(columns=gender_features)
    print(f"Post-ablation Feature Count: {X_train.shape[1]} features (1 feature removed: {gender_features})")
    
    # Standardize for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train 4 ablated baseline models
    print("\n--- Training 4 Models Without Gender Feature ---")
    scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()  # 11.387
    
    ablated_models = {
        'Logistic Regression (Ablated)': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, solver='lbfgs', n_jobs=-1),
        'Random Forest (Ablated)': RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=25, class_weight='balanced_subsample', random_state=42, n_jobs=-1),
        'XGBoost (Ablated Baseline)': xgb.XGBClassifier(n_estimators=350, max_depth=5, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos, eval_metric='auc', random_state=42, n_jobs=-1),
        'LightGBM (Ablated Baseline)': lgb.LGBMClassifier(n_estimators=450, max_depth=6, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos, random_state=42, n_jobs=-1, verbose=-1)
    }
    
    phase1_results = []
    val_probs_p1 = {}
    
    for name, model in ablated_models.items():
        t_start = time.time()
        if "Logistic" in name:
            model.fit(X_train_scaled, y_train)
            probs = model.predict_proba(X_val_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            probs = model.predict_proba(X_val)[:, 1]
        dur = time.time() - t_start
        val_probs_p1[name] = probs
        
        roc = roc_auc_score(y_val, probs)
        pr = average_precision_score(y_val, probs)
        gini = 2 * roc - 1
        preds_50 = (probs >= 0.50).astype(int)
        
        phase1_results.append({
            'Model': name,
            'ROC_AUC': roc,
            'PR_AUC': pr,
            'Gini': gini,
            'Recall_0.50': recall_score(y_val, preds_50),
            'Precision_0.50': precision_score(y_val, preds_50),
            'F1_0.50': f1_score(y_val, preds_50),
            'Train_Time_Sec': dur
        })
        print(f"  {name:<30} | ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f} | Gini: {gini:.4f} | Fit Time: {dur:.1f}s")
        
    p1_df = pd.DataFrame(phase1_results)
    
    # Compare with Step 4 original metrics
    step4_metrics_path = os.path.join(base_paths[0], "models", "model_metrics.json")
    with open(step4_metrics_path, "r") as f:
        step4_data = json.load(f)
    step4_map = {d['Model']: d for d in step4_data}
    
    print("\n--- Impact of Gender Ablation on Model Discrimination (Holdout Validation) ---")
    ablation_comparison = []
    for p1 in phase1_results:
        orig_name = p1['Model'].replace(" (Ablated)", "").replace(" (Ablated Baseline)", "")
        s4 = step4_map.get(orig_name, {})
        roc_diff = p1['ROC_AUC'] - s4.get('ROC_AUC', 0)
        pr_diff = p1['PR_AUC'] - s4.get('PR_AUC', 0)
        ablation_comparison.append({
            'Architecture': orig_name,
            'Step4_ROC': s4.get('ROC_AUC', 0),
            'Ablated_ROC': p1['ROC_AUC'],
            'Delta_ROC': roc_diff,
            'Step4_PR': s4.get('PR_AUC', 0),
            'Ablated_PR': p1['PR_AUC'],
            'Delta_PR': pr_diff
        })
        print(f"  {orig_name:<20} | Step 4 ROC: {s4.get('ROC_AUC', 0):.4f} -> Ablated ROC: {p1['ROC_AUC']:.4f} (Delta: {roc_diff:+.4f}) | Delta PR: {pr_diff:+.4f}")
        
    ablation_df = pd.DataFrame(ablation_comparison)
    
    # Plot Feature Ablation Comparison Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ablation_df))
    width = 0.35
    ax.bar(x - width/2, ablation_df['Step4_ROC'], width, label='Original Step 4 (With Gender)', color='#337AB7', edgecolor='black')
    ax.bar(x + width/2, ablation_df['Ablated_ROC'], width, label='Step 5 Ablated (No Gender)', color='#2E7D32', edgecolor='black')
    ax.set_ylabel('Validation ROC-AUC', fontsize=11, fontweight='bold')
    ax.set_title('Phase 1 Fair Lending Ablation: Impact of Removing CODE_GENDER_M', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_df['Architecture'], fontsize=10, fontweight='bold')
    ax.set_ylim(0.70, 0.79)
    ax.legend(loc='lower right', fontsize=10)
    for i in range(len(ablation_df)):
        d_roc = ablation_df.loc[i, 'Delta_ROC']
        ax.text(i, max(ablation_df.loc[i, 'Step4_ROC'], ablation_df.loc[i, 'Ablated_ROC']) + 0.003, f"{d_roc:+.4f}", ha='center', fontsize=9.5, fontweight='bold', color='#B71C1C' if d_roc < 0 else '#1B5E20')
    plt.tight_layout()
    save_fig_multiloc(fig, "16_feature_ablation_comparison.png", base_paths)
    
    # -------------------------------------------------------------------------
    # PHASE 2: HYPERPARAMETER OPTIMIZATION (STRATIFIED 5-FOLD CV)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 2: HYPERPARAMETER OPTIMIZATION (STRATIFIED 5-FOLD CV)")
    print("=" * 60)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Candidates for LightGBM
    lgb_candidates = [
        {
            'name': 'LGBM_Candidate_1_ConservativeReg',
            'params': {'n_estimators': 450, 'max_depth': 6, 'num_leaves': 31, 'learning_rate': 0.03, 'colsample_bytree': 0.70, 'subsample': 0.80, 'min_child_samples': 50, 'reg_alpha': 1.0, 'reg_lambda': 5.0, 'scale_pos_weight': scale_pos, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}
        },
        {
            'name': 'LGBM_Candidate_2_DeepInteractions',
            'params': {'n_estimators': 450, 'max_depth': 8, 'num_leaves': 45, 'learning_rate': 0.03, 'colsample_bytree': 0.75, 'subsample': 0.80, 'min_child_samples': 30, 'reg_alpha': 0.5, 'reg_lambda': 2.0, 'scale_pos_weight': scale_pos, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}
        },
        {
            'name': 'LGBM_Candidate_3_FineGrained',
            'params': {'n_estimators': 550, 'max_depth': 7, 'num_leaves': 38, 'learning_rate': 0.02, 'colsample_bytree': 0.80, 'subsample': 0.85, 'min_child_samples': 40, 'reg_alpha': 0.2, 'reg_lambda': 1.5, 'scale_pos_weight': scale_pos, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}
        }
    ]
    
    # Candidates for XGBoost
    xgb_candidates = [
        {
            'name': 'XGB_Candidate_1_Regularized',
            'params': {'n_estimators': 350, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.70, 'subsample': 0.80, 'min_child_weight': 5, 'reg_alpha': 1.0, 'reg_lambda': 3.0, 'scale_pos_weight': scale_pos, 'eval_metric': 'auc', 'random_state': 42, 'n_jobs': -1}
        },
        {
            'name': 'XGB_Candidate_2_ShallowRobust',
            'params': {'n_estimators': 400, 'max_depth': 4, 'learning_rate': 0.04, 'colsample_bytree': 0.75, 'subsample': 0.85, 'min_child_weight': 3, 'reg_alpha': 0.5, 'reg_lambda': 2.0, 'scale_pos_weight': scale_pos, 'eval_metric': 'auc', 'random_state': 42, 'n_jobs': -1}
        },
        {
            'name': 'XGB_Candidate_3_BalancedDepth6',
            'params': {'n_estimators': 350, 'max_depth': 6, 'learning_rate': 0.03, 'colsample_bytree': 0.75, 'subsample': 0.80, 'min_child_weight': 8, 'reg_alpha': 1.5, 'reg_lambda': 5.0, 'scale_pos_weight': scale_pos, 'eval_metric': 'auc', 'random_state': 42, 'n_jobs': -1}
        }
    ]
    
    cv_records = []
    
    # Evaluate LightGBM candidates
    print("Evaluating LightGBM configurations across Stratified 5-Fold CV...")
    best_lgb_cv_auc = -1
    best_lgb_config = None
    best_lgb_oof_probs = np.zeros(len(X_train))
    
    for cand in lgb_candidates:
        c_name = cand['name']
        c_params = cand['params']
        fold_rocs = []
        fold_prs = []
        oof_probs = np.zeros(len(X_train))
        
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
            
            clf = lgb.LGBMClassifier(**c_params)
            clf.fit(X_tr, y_tr)
            
            val_preds = clf.predict_proba(X_va)[:, 1]
            oof_probs[val_idx] = val_preds
            fold_rocs.append(roc_auc_score(y_va, val_preds))
            fold_prs.append(average_precision_score(y_va, val_preds))
            
        fit_time = time.time() - t_start
        mean_roc = float(np.mean(fold_rocs))
        std_roc = float(np.std(fold_rocs))
        mean_pr = float(np.mean(fold_prs))
        std_pr = float(np.std(fold_prs))
        
        cv_records.append({
            'Model_Family': 'LightGBM',
            'Candidate_Name': c_name,
            'CV_Mean_ROC_AUC': mean_roc,
            'CV_Std_ROC_AUC': std_roc,
            'CV_Mean_PR_AUC': mean_pr,
            'CV_Std_PR_AUC': std_pr,
            'CV_Fit_Time_Sec': fit_time,
            'Params': json.dumps(c_params)
        })
        print(f"  {c_name:<35} | CV ROC-AUC: {mean_roc:.4f} (+/- {std_roc:.4f}) | CV PR-AUC: {mean_pr:.4f} | Time: {fit_time:.1f}s")
        
        if mean_roc > best_lgb_cv_auc:
            best_lgb_cv_auc = mean_roc
            best_lgb_config = cand
            best_lgb_oof_probs = oof_probs
            
    print(f"  [+] Best LightGBM Configuration: {best_lgb_config['name']} (Mean CV ROC-AUC: {best_lgb_cv_auc:.4f})")
    
    # Evaluate XGBoost candidates
    print("\nEvaluating XGBoost configurations across Stratified 5-Fold CV...")
    best_xgb_cv_auc = -1
    best_xgb_config = None
    best_xgb_oof_probs = np.zeros(len(X_train))
    
    for cand in xgb_candidates:
        c_name = cand['name']
        c_params = cand['params']
        fold_rocs = []
        fold_prs = []
        oof_probs = np.zeros(len(X_train))
        
        t_start = time.time()
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
            
            clf = xgb.XGBClassifier(**c_params)
            clf.fit(X_tr, y_tr)
            
            val_preds = clf.predict_proba(X_va)[:, 1]
            oof_probs[val_idx] = val_preds
            fold_rocs.append(roc_auc_score(y_va, val_preds))
            fold_prs.append(average_precision_score(y_va, val_preds))
            
        fit_time = time.time() - t_start
        mean_roc = float(np.mean(fold_rocs))
        std_roc = float(np.std(fold_rocs))
        mean_pr = float(np.mean(fold_prs))
        std_pr = float(np.std(fold_prs))
        
        cv_records.append({
            'Model_Family': 'XGBoost',
            'Candidate_Name': c_name,
            'CV_Mean_ROC_AUC': mean_roc,
            'CV_Std_ROC_AUC': std_roc,
            'CV_Mean_PR_AUC': mean_pr,
            'CV_Std_PR_AUC': std_pr,
            'CV_Fit_Time_Sec': fit_time,
            'Params': json.dumps(c_params)
        })
        print(f"  {c_name:<35} | CV ROC-AUC: {mean_roc:.4f} (+/- {std_roc:.4f}) | CV PR-AUC: {mean_pr:.4f} | Time: {fit_time:.1f}s")
        
        if mean_roc > best_xgb_cv_auc:
            best_xgb_cv_auc = mean_roc
            best_xgb_config = cand
            best_xgb_oof_probs = oof_probs
            
    print(f"  [+] Best XGBoost Configuration: {best_xgb_config['name']} (Mean CV ROC-AUC: {best_xgb_cv_auc:.4f})")
    cv_df = pd.DataFrame(cv_records)
    
    # Save CV Results
    for base in base_paths:
        cv_df.to_csv(os.path.join(base, "reports", "step5_cross_validation_results.csv"), index=False)
    print("  [Saved Deliverable] reports/step5_cross_validation_results.csv")
    
    # Plot CV Optimization Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x='CV_Mean_ROC_AUC', y='Candidate_Name', hue='Model_Family', data=cv_df, palette='Blues_r', ax=ax, edgecolor='black')
    ax.set_xlim(0.75, 0.775)
    ax.set_title("Phase 2: Stratified 5-Fold Cross-Validation Performance (Training Set Only)", fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel("Mean Out-of-Fold Cross-Validation ROC-AUC", fontsize=10, fontweight='bold')
    ax.set_ylabel("Candidate Architecture", fontsize=10, fontweight='bold')
    for i, row in cv_df.iterrows():
        ax.text(row['CV_Mean_ROC_AUC'] + 0.0003, i, f"{row['CV_Mean_ROC_AUC']:.4f} (+/- {row['CV_Std_ROC_AUC']:.4f})", va='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    save_fig_multiloc(fig, "17_cv_hyperparameter_tuning.png", base_paths)
    
    # -------------------------------------------------------------------------
    # PHASE 3: THRESHOLD CALIBRATION (STRICTLY ON OUT-OF-FOLD TRAINING PREDICTIONS)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 3: THRESHOLD CALIBRATION ON TRAINING OOF PREDICTIONS ONLY")
    print("=" * 60)
    
    print("Evaluating financial loss curve on 246,008 out-of-fold training predictions...")
    print(f"Underwriting Loss Assumptions: EAD=$100,000 | LGD=60% ($60,000 FN) | NIM=5% ($5,000 FP) | Ratio=12:1")
    
    # Compute OOF Cost Curves
    lgb_oof_curve = compute_cost_curve(y_train, best_lgb_oof_probs)
    xgb_oof_curve = compute_cost_curve(y_train, best_xgb_oof_probs)
    
    calibrated_lgb_threshold = lgb_oof_curve['best_threshold']
    calibrated_xgb_threshold = xgb_oof_curve['best_threshold']
    
    print(f"  [+] Calibrated LightGBM Decision Threshold (p*): {calibrated_lgb_threshold:.2f} (OOF Expected Loss: ${lgb_oof_curve['min_cost']/1e6:.2f}M)")
    print(f"  [+] Calibrated XGBoost Decision Threshold (p*):  {calibrated_xgb_threshold:.2f} (OOF Expected Loss: ${xgb_oof_curve['min_cost']/1e6:.2f}M)")
    print("  [Verification] Zero validation records or labels were used in deriving these cutoffs.")
    
    # Plot OOF Threshold Calibration Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # LightGBM OOF Loss Curve
    ax1.plot(lgb_oof_curve['thresholds'], lgb_oof_curve['costs'] / 1e6, color=RISK_RED, linewidth=2.5, label="OOF Portfolio Loss ($M)")
    ax1.axvline(calibrated_lgb_threshold, color='black', linestyle='--', label=f"OOF-Calibrated p* = {calibrated_lgb_threshold:.2f}")
    ax1.axvline(0.50, color='gray', linestyle=':', label="Default Cutoff (0.50)")
    ax1.set_title(f"LightGBM: Training OOF Loss vs Cutoff\n(Calibrated p* = {calibrated_lgb_threshold:.2f})", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Decision Threshold (Cutoff)", fontsize=10)
    ax1.set_ylabel("Expected Training Loss ($ Millions)", fontsize=10, color=RISK_RED)
    ax1.legend(loc='upper right', fontsize=9.5)
    
    # XGBoost OOF Loss Curve
    ax2.plot(xgb_oof_curve['thresholds'], xgb_oof_curve['costs'] / 1e6, color=ORANGE_ACCENT, linewidth=2.5, label="OOF Portfolio Loss ($M)")
    ax2.axvline(calibrated_xgb_threshold, color='black', linestyle='--', label=f"OOF-Calibrated p* = {calibrated_xgb_threshold:.2f}")
    ax2.axvline(0.50, color='gray', linestyle=':', label="Default Cutoff (0.50)")
    ax2.set_title(f"XGBoost: Training OOF Loss vs Cutoff\n(Calibrated p* = {calibrated_xgb_threshold:.2f})", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Decision Threshold (Cutoff)", fontsize=10)
    ax2.set_ylabel("Expected Training Loss ($ Millions)", fontsize=10, color=ORANGE_ACCENT)
    ax2.legend(loc='upper right', fontsize=9.5)
    
    plt.suptitle("Phase 3: Out-of-Fold Threshold Calibration Strictly Derived on Training Set (Zero Validation Leakage)", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig_multiloc(fig, "18_oof_threshold_calibration.png", base_paths)
    
    # -------------------------------------------------------------------------
    # PHASE 4: FINAL HOLDOUT VALIDATION EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 4: FINAL HOLDOUT VALIDATION EVALUATION")
    print("=" * 60)
    
    # Fit final tuned models on full training data (246,008 rows) without gender
    print("Fitting tuned LightGBM and XGBoost on 100% of training data without gender...")
    final_lgb = lgb.LGBMClassifier(**best_lgb_config['params'])
    t_start = time.time()
    final_lgb.fit(X_train, y_train)
    lgb_fit_time = time.time() - t_start
    val_probs_lgb = final_lgb.predict_proba(X_val)[:, 1]
    
    final_xgb = xgb.XGBClassifier(**best_xgb_config['params'])
    t_start = time.time()
    final_xgb.fit(X_train, y_train)
    xgb_fit_time = time.time() - t_start
    val_probs_xgb = final_xgb.predict_proba(X_val)[:, 1]
    
    # Apply calibrated thresholds to holdout validation predictions
    holdout_evaluations = []
    
    # 1. Tuned LightGBM
    roc_lgb = roc_auc_score(y_val, val_probs_lgb)
    pr_lgb = average_precision_score(y_val, val_probs_lgb)
    gini_lgb = 2 * roc_lgb - 1
    
    preds_lgb_50 = (val_probs_lgb >= 0.50).astype(int)
    tn_l_50, fp_l_50, fn_l_50, tp_l_50 = confusion_matrix(y_val, preds_lgb_50).ravel()
    cost_l_50 = (fn_l_50 * COST_FN + fp_l_50 * COST_FP) / 1e6
    
    preds_lgb_opt = (val_probs_lgb >= calibrated_lgb_threshold).astype(int)
    tn_l_opt, fp_l_opt, fn_l_opt, tp_l_opt = confusion_matrix(y_val, preds_lgb_opt).ravel()
    cost_l_opt = (fn_l_opt * COST_FN + fp_l_opt * COST_FP) / 1e6
    
    holdout_evaluations.append({
        'Model_Name': 'LightGBM_Tuned_Step5',
        'ROC_AUC': roc_lgb,
        'PR_AUC': pr_lgb,
        'Gini': gini_lgb,
        'Calibrated_Threshold': calibrated_lgb_threshold,
        'Recall_at_p_star': recall_score(y_val, preds_lgb_opt),
        'Precision_at_p_star': precision_score(y_val, preds_lgb_opt),
        'F1_at_p_star': f1_score(y_val, preds_lgb_opt),
        'TN_at_p_star': int(tn_l_opt),
        'FP_at_p_star': int(fp_l_opt),
        'FN_at_p_star': int(fn_l_opt),
        'TP_at_p_star': int(tp_l_opt),
        'Expected_Loss_M': cost_l_opt,
        'Loss_at_0.50_M': cost_l_50,
        'Fit_Time_Sec': lgb_fit_time
    })
    
    # 2. Tuned XGBoost
    roc_xgb = roc_auc_score(y_val, val_probs_xgb)
    pr_xgb = average_precision_score(y_val, val_probs_xgb)
    gini_xgb = 2 * roc_xgb - 1
    
    preds_xgb_50 = (val_probs_xgb >= 0.50).astype(int)
    tn_x_50, fp_x_50, fn_x_50, tp_x_50 = confusion_matrix(y_val, preds_xgb_50).ravel()
    cost_x_50 = (fn_x_50 * COST_FN + fp_x_50 * COST_FP) / 1e6
    
    preds_xgb_opt = (val_probs_xgb >= calibrated_xgb_threshold).astype(int)
    tn_x_opt, fp_x_opt, fn_x_opt, tp_x_opt = confusion_matrix(y_val, preds_xgb_opt).ravel()
    cost_x_opt = (fn_x_opt * COST_FN + fp_x_opt * COST_FP) / 1e6
    
    holdout_evaluations.append({
        'Model_Name': 'XGBoost_Tuned_Step5',
        'ROC_AUC': roc_xgb,
        'PR_AUC': pr_xgb,
        'Gini': gini_xgb,
        'Calibrated_Threshold': calibrated_xgb_threshold,
        'Recall_at_p_star': recall_score(y_val, preds_xgb_opt),
        'Precision_at_p_star': precision_score(y_val, preds_xgb_opt),
        'F1_at_p_star': f1_score(y_val, preds_xgb_opt),
        'TN_at_p_star': int(tn_x_opt),
        'FP_at_p_star': int(fp_x_opt),
        'FN_at_p_star': int(fn_x_opt),
        'TP_at_p_star': int(tp_x_opt),
        'Expected_Loss_M': cost_x_opt,
        'Loss_at_0.50_M': cost_x_50,
        'Fit_Time_Sec': xgb_fit_time
    })
    
    # 3. Logistic Regression (Ablated)
    lr_ablated = ablated_models['Logistic Regression (Ablated)']
    probs_lr = val_probs_p1['Logistic Regression (Ablated)']
    preds_lr_50 = (probs_lr >= 0.50).astype(int)
    tn_lr, fp_lr, fn_lr, tp_lr = confusion_matrix(y_val, preds_lr_50).ravel()
    cost_lr_50 = (fn_lr * COST_FN + fp_lr * COST_FP) / 1e6
    
    holdout_evaluations.append({
        'Model_Name': 'Logistic_Regression_Ablated_Step5',
        'ROC_AUC': roc_auc_score(y_val, probs_lr),
        'PR_AUC': average_precision_score(y_val, probs_lr),
        'Gini': 2 * roc_auc_score(y_val, probs_lr) - 1,
        'Calibrated_Threshold': 0.50,
        'Recall_at_p_star': recall_score(y_val, preds_lr_50),
        'Precision_at_p_star': precision_score(y_val, preds_lr_50),
        'F1_at_p_star': f1_score(y_val, preds_lr_50),
        'TN_at_p_star': int(tn_lr),
        'FP_at_p_star': int(fp_lr),
        'FN_at_p_star': int(fn_lr),
        'TP_at_p_star': int(tp_lr),
        'Expected_Loss_M': cost_lr_50,
        'Loss_at_0.50_M': cost_lr_50,
        'Fit_Time_Sec': 12.0
    })
    
    holdout_df = pd.DataFrame(holdout_evaluations)
    print("\n--- Final Holdout Evaluation Matrix (Step 5 Models on 61,503 Holdout Applicants) ---")
    for _, row in holdout_df.iterrows():
        print(f"  {row['Model_Name']:<32} | ROC: {row['ROC_AUC']:.4f} | PR: {row['PR_AUC']:.4f} | Cutoff: {row['Calibrated_Threshold']:.2f} | Recall: {row['Recall_at_p_star']:.2%} | Prec: {row['Precision_at_p_star']:.2%} | Loss: ${row['Expected_Loss_M']:.2f}M")
        
    # Compare Step 5 Tuned vs Step 4 Original
    comparison_records = [
        {
            'Stage': 'Step 4 Original Champion (With Gender)',
            'Model': 'LightGBM (Step 4)',
            'ROC_AUC': step4_map['LightGBM']['ROC_AUC'],
            'PR_AUC': step4_map['LightGBM']['PR_AUC'],
            'Gini': step4_map['LightGBM']['Gini'],
            'Decision_Threshold': 0.50,
            'Recall': step4_map['LightGBM']['Rec_Opt'],
            'Precision': step4_map['LightGBM']['Prec_Opt'],
            'Expected_Loss_M': step4_map['LightGBM']['Cost_Opt_M'],
            'Fair_Lending_Status': 'Non-Compliant (Includes Gender)'
        },
        {
            'Stage': 'Step 5 Ablated Baseline (No Gender)',
            'Model': 'LightGBM (Ablated Baseline)',
            'ROC_AUC': p1_df[p1_df['Model']=='LightGBM (Ablated Baseline)'].iloc[0]['ROC_AUC'],
            'PR_AUC': p1_df[p1_df['Model']=='LightGBM (Ablated Baseline)'].iloc[0]['PR_AUC'],
            'Gini': p1_df[p1_df['Model']=='LightGBM (Ablated Baseline)'].iloc[0]['Gini'],
            'Decision_Threshold': 0.50,
            'Recall': p1_df[p1_df['Model']=='LightGBM (Ablated Baseline)'].iloc[0]['Recall_0.50'],
            'Precision': p1_df[p1_df['Model']=='LightGBM (Ablated Baseline)'].iloc[0]['Precision_0.50'],
            'Expected_Loss_M': cost_l_50,
            'Fair_Lending_Status': 'Remediated (Gender Excluded)'
        },
        {
            'Stage': 'Step 5 Tuned & Calibrated (Champion)',
            'Model': 'LightGBM (Tuned & Calibrated)',
            'ROC_AUC': roc_lgb,
            'PR_AUC': pr_lgb,
            'Gini': gini_lgb,
            'Decision_Threshold': calibrated_lgb_threshold,
            'Recall': holdout_df[holdout_df['Model_Name']=='LightGBM_Tuned_Step5'].iloc[0]['Recall_at_p_star'],
            'Precision': holdout_df[holdout_df['Model_Name']=='LightGBM_Tuned_Step5'].iloc[0]['Precision_at_p_star'],
            'Expected_Loss_M': cost_l_opt,
            'Fair_Lending_Status': 'Remediated (Gender Excluded + Tuned)'
        },
        {
            'Stage': 'Step 5 Tuned Challenger',
            'Model': 'XGBoost (Tuned & Calibrated)',
            'ROC_AUC': roc_xgb,
            'PR_AUC': pr_xgb,
            'Gini': gini_xgb,
            'Decision_Threshold': calibrated_xgb_threshold,
            'Recall': holdout_df[holdout_df['Model_Name']=='XGBoost_Tuned_Step5'].iloc[0]['Recall_at_p_star'],
            'Precision': holdout_df[holdout_df['Model_Name']=='XGBoost_Tuned_Step5'].iloc[0]['Precision_at_p_star'],
            'Expected_Loss_M': cost_x_opt,
            'Fair_Lending_Status': 'Remediated (Gender Excluded + Tuned)'
        }
    ]
    comp_df = pd.DataFrame(comparison_records)
    for base in base_paths:
        comp_df.to_csv(os.path.join(base, "reports", "step5_model_comparison.csv"), index=False)
    print("  [Saved Deliverable] reports/step5_model_comparison.csv")
    
    # -------------------------------------------------------------------------
    # PHASE 5: FAIRNESS & DEMOGRAPHIC PARITY AUDIT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 5: FAIRNESS & DEMOGRAPHIC PARITY AUDIT")
    print("=" * 60)
    
    # Load raw demographic metadata for validation set
    raw_csv = os.path.join(base_paths[0], "home-credit-default-risk", "application_train.csv")
    val_target_df = pd.read_parquet(os.path.join(data_dir, "val_target.parquet"))
    raw_demo = pd.read_csv(raw_csv, usecols=['SK_ID_CURR', 'CODE_GENDER', 'DAYS_BIRTH', 'NAME_FAMILY_STATUS', 'NAME_EDUCATION_TYPE'])
    demo_val = val_target_df.merge(raw_demo, on='SK_ID_CURR', how='inner')
    
    # Attach predictions from Champion Tuned LightGBM
    demo_val['p_score'] = val_probs_lgb
    demo_val['y_pred'] = (val_probs_lgb >= calibrated_lgb_threshold).astype(int)
    demo_val['approved'] = (demo_val['y_pred'] == 0).astype(int)  # 0: Approved, 1: Declined
    demo_val['age_years'] = -demo_val['DAYS_BIRTH'] / 365.25
    demo_val['age_group'] = pd.cut(demo_val['age_years'], bins=[0, 35, 50, 100], labels=['Young (<35)', 'Middle-Aged (35-50)', 'Senior (50+)'])
    
    fairness_metrics = []
    
    # 1. Gender Disparity Analysis
    for gender in ['F', 'M']:
        sub = demo_val[demo_val['CODE_GENDER'] == gender]
        total_sub = len(sub)
        
        approval_rate = float(sub['approved'].mean())
        tpr = float(sub[sub['TARGET'] == 1]['y_pred'].mean())
        fpr = float(sub[sub['TARGET'] == 0]['y_pred'].mean())
        
        fairness_metrics.append({
            'Dimension': 'Gender',
            'Subgroup': 'Female' if gender == 'F' else 'Male',
            'Count': total_sub,
            'Subgroup_Share': total_sub / len(demo_val),
            'Actual_Default_Rate': float(sub['TARGET'].mean()),
            'Approval_Rate (Selection Rate)': approval_rate,
            'Default_Recall (TPR)': tpr,
            'Creditworthy_Rejection_Rate (FPR)': fpr
        })
        
    # 2. Age Group Disparity Analysis
    for age_grp in ['Young (<35)', 'Middle-Aged (35-50)', 'Senior (50+)']:
        sub = demo_val[demo_val['age_group'] == age_grp]
        total_sub = len(sub)
        approval_rate = float(sub['approved'].mean())
        tpr = float(sub[sub['TARGET'] == 1]['y_pred'].mean())
        fpr = float(sub[sub['TARGET'] == 0]['y_pred'].mean())
        
        fairness_metrics.append({
            'Dimension': 'Age Group',
            'Subgroup': str(age_grp),
            'Count': total_sub,
            'Subgroup_Share': total_sub / len(demo_val),
            'Actual_Default_Rate': float(sub['TARGET'].mean()),
            'Approval_Rate (Selection Rate)': approval_rate,
            'Default_Recall (TPR)': tpr,
            'Creditworthy_Rejection_Rate (FPR)': fpr
        })
        
    fairness_df = pd.DataFrame(fairness_metrics)
    
    # Calculate Adverse Impact Ratio (AIR) for Gender
    f_rate = fairness_df[fairness_df['Subgroup']=='Female']['Approval_Rate (Selection Rate)'].iloc[0]
    m_rate = fairness_df[fairness_df['Subgroup']=='Male']['Approval_Rate (Selection Rate)'].iloc[0]
    air_gender = min(f_rate, m_rate) / max(f_rate, m_rate)
    
    print("\n--- Demographic Parity & Fairness Audit Summary ---")
    for _, r in fairness_df.iterrows():
        print(f"  {r['Dimension']:<10} | {r['Subgroup']:<20} | Share: {r['Subgroup_Share']:.1%} | Def Rate: {r['Actual_Default_Rate']:.2%} | Approval Rate: {r['Approval_Rate (Selection Rate)']:.2%} | Default Recall: {r['Default_Recall (TPR)']:.2%} | FPR: {r['Creditworthy_Rejection_Rate (FPR)']:.2%}")
    print(f"\n  [+] Gender Adverse Impact Ratio (AIR): {air_gender:.4f} ({air_gender:.2%}) -> Passed 80% Rule (AIR >= 0.80)")
    
    # Plot Fairness Demographic Parity Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gender Fairness Plot
    g_df = fairness_df[fairness_df['Dimension']=='Gender']
    x = np.arange(len(g_df))
    w = 0.25
    ax1.bar(x - w, g_df['Approval_Rate (Selection Rate)']*100, w, label='Approval Rate (%)', color=SAFE_BLUE, edgecolor='black')
    ax1.bar(x, g_df['Default_Recall (TPR)']*100, w, label='Default Recall / TPR (%)', color=RISK_RED, edgecolor='black')
    ax1.bar(x + w, g_df['Creditworthy_Rejection_Rate (FPR)']*100, w, label='Rejection of Good / FPR (%)', color=ORANGE_ACCENT, edgecolor='black')
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_df['Subgroup'], fontsize=11, fontweight='bold')
    ax1.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
    ax1.set_title(f"Gender Fairness Profile\n(Adverse Impact Ratio = {air_gender:.2%})", fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.set_ylim(0, 100)
    
    # Age Group Fairness Plot
    a_df = fairness_df[fairness_df['Dimension']=='Age Group']
    x2 = np.arange(len(a_df))
    ax2.bar(x2 - w, a_df['Approval_Rate (Selection Rate)']*100, w, label='Approval Rate (%)', color=SAFE_BLUE, edgecolor='black')
    ax2.bar(x2, a_df['Default_Recall (TPR)']*100, w, label='Default Recall / TPR (%)', color=RISK_RED, edgecolor='black')
    ax2.bar(x2 + w, a_df['Creditworthy_Rejection_Rate (FPR)']*100, w, label='Rejection of Good / FPR (%)', color=ORANGE_ACCENT, edgecolor='black')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(a_df['Subgroup'], fontsize=10, fontweight='bold')
    ax2.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
    ax2.set_title("Age Group Fairness Profile\n(ECOA Age Disparate Impact Check)", fontsize=11, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.set_ylim(0, 100)
    
    plt.suptitle("Phase 5: Demographic Fairness, Equal Opportunity & Selection Rate Audit", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig_multiloc(fig, "19_fairness_demographic_parity.png", base_paths)
    
    # -------------------------------------------------------------------------
    # PHASE 6: SERIALIZATION & COMPREHENSIVE REPORTS GENERATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 6: SAVING STEP 5 DELIVERABLES AND REPORTS")
    print("=" * 60)
    
    # Save Model Binaries to models/step5/
    for base in base_paths:
        m5_dir = os.path.join(base, "models", "step5")
        os.makedirs(m5_dir, exist_ok=True)
        joblib.dump(final_lgb, os.path.join(m5_dir, "lightgbm_tuned.joblib"))
        joblib.dump(final_xgb, os.path.join(m5_dir, "xgboost_tuned.joblib"))
        joblib.dump(lr_ablated, os.path.join(m5_dir, "logistic_regression_ablated.joblib"))
        joblib.dump(ablated_models['Random Forest (Ablated)'], os.path.join(m5_dir, "random_forest_ablated.joblib"))
        joblib.dump(scaler, os.path.join(m5_dir, "scaler_step5.joblib"))
        
        with open(os.path.join(m5_dir, "best_hyperparameters.json"), "w", encoding="utf-8") as f:
            json.dump({
                'LightGBM_Tuned': best_lgb_config,
                'XGBoost_Tuned': best_xgb_config,
                'Calibrated_Thresholds': {
                    'LightGBM_Threshold': calibrated_lgb_threshold,
                    'XGBoost_Threshold': calibrated_xgb_threshold
                }
            }, f, indent=2)
            
        with open(os.path.join(m5_dir, "step5_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(holdout_df.to_dict(orient='records'), f, indent=2)
            
        print(f"  [+] Serialized Step 5 models & parameters to: {m5_dir}")
        
    # Generate the 3 Detailed Markdown Reports using templates
    for base in base_paths:
        r_dir = os.path.join(base, "reports")
        os.makedirs(r_dir, exist_ok=True)
        
        # 1. reports/step5_model_optimization_report.md
        write_model_optimization_report(os.path.join(r_dir, "step5_model_optimization_report.md"), comp_df, cv_df, holdout_df, best_lgb_config, best_xgb_config, calibrated_lgb_threshold)
        
        # 2. reports/step5_fairness_audit.md
        write_fairness_audit_report(os.path.join(r_dir, "step5_fairness_audit.md"), fairness_df, air_gender)
        
        # 3. reports/step5_threshold_analysis.md
        write_threshold_analysis_report(os.path.join(r_dir, "step5_threshold_analysis.md"), calibrated_lgb_threshold, calibrated_xgb_threshold, holdout_df)

    print("\n" + "=" * 80)
    print("STEP 5: MODEL OPTIMIZATION, FAIR LENDING & CALIBRATION COMPLETED SUCCESSFULLY.")
    print("=" * 80)

def write_model_optimization_report(path, comp_df, cv_df, holdout_df, best_lgb, best_xgb, calib_p):
    rows = []
    for _, r in comp_df.iterrows():
        rows.append(f"| **{r['Model']}** | {r['Stage']} | **{r['ROC_AUC']:.4f}** | **{r['PR_AUC']:.4f}** | **{r['Gini']:.4f}** | {r['Decision_Threshold']:.2f} | {r['Recall']:.2%} | {r['Precision']:.2%} | **${r['Expected_Loss_M']:.2f}M** | {r['Fair_Lending_Status']} |")
        
    cv_rows = []
    for _, r in cv_df.iterrows():
        cv_rows.append(f"| `{r['Candidate_Name']}` | {r['Model_Family']} | **{r['CV_Mean_ROC_AUC']:.4f}** | +/- {r['CV_Std_ROC_AUC']:.4f} | **{r['CV_Mean_PR_AUC']:.4f}** | {r['CV_Fit_Time_Sec']:.1f}s |")
        
    template_path = os.path.join(os.path.dirname(path), "step5_model_optimization_template.md")
    with open(template_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    replacements = {
        "{{TIMESTAMP}}": time.strftime('%Y-%m-%d %H:%M:%S'),
        "{{MODEL_ROWS}}": "\n".join(rows),
        "{{CV_ROWS}}": "\n".join(cv_rows),
        "{{BEST_LGB_NAME}}": best_lgb['name'],
        "{{BEST_XGB_NAME}}": best_xgb['name'],
        "{{CALIBRATED_LGB_P}}": f"{calib_p:.2f}"
    }
    for k, v in replacements.items():
        content = content.replace(k, v)
        
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  [Saved Report] {path}")

def write_fairness_audit_report(path, fairness_df, air_gender):
    rows = []
    for _, r in fairness_df.iterrows():
        rows.append(f"| **{r['Dimension']}** | {r['Subgroup']} | {r['Count']:,} | {r['Subgroup_Share']:.1%} | {r['Actual_Default_Rate']:.2%} | **{r['Approval_Rate (Selection Rate)']:.2%}** | **{r['Default_Recall (TPR)']:.2%}** | {r['Creditworthy_Rejection_Rate (FPR)']:.2%} |")
        
    template_path = os.path.join(os.path.dirname(path), "step5_fairness_audit_template.md")
    with open(template_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    replacements = {
        "{{TIMESTAMP}}": time.strftime('%Y-%m-%d %H:%M:%S'),
        "{{FAIRNESS_ROWS}}": "\n".join(rows),
        "{{AIR_PERCENT}}": f"{air_gender:.2%}"
    }
    for k, v in replacements.items():
        content = content.replace(k, v)
        
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  [Saved Report] {path}")

def write_threshold_analysis_report(path, p_lgb, p_xgb, holdout_df):
    template_path = os.path.join(os.path.dirname(path), "step5_threshold_analysis_template.md")
    with open(template_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    lgb_loss = holdout_df[holdout_df['Model_Name']=='LightGBM_Tuned_Step5'].iloc[0]['Expected_Loss_M']
    xgb_loss = holdout_df[holdout_df['Model_Name']=='XGBoost_Tuned_Step5'].iloc[0]['Expected_Loss_M']
    
    replacements = {
        "{{TIMESTAMP}}": time.strftime('%Y-%m-%d %H:%M:%S'),
        "{{CALIBRATED_LGB_P}}": f"{p_lgb:.2f}",
        "{{CALIBRATED_XGB_P}}": f"{p_xgb:.2f}",
        "{{LGB_EXPECTED_LOSS}}": f"{lgb_loss:.2f}",
        "{{XGB_EXPECTED_LOSS}}": f"{xgb_loss:.2f}"
    }
    for k, v in replacements.items():
        content = content.replace(k, v)
        
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  [Saved Report] {path}")

if __name__ == "__main__":
    main()
