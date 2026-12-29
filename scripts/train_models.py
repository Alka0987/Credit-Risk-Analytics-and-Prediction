"""
Credit Risk Analytics & Prediction - Step 4: Model Development & Evaluation
Senior Data Scientist & Banking / FinTech Project Lead

This script trains, tunes, and evaluates four production-grade credit risk models:
1. Logistic Regression (Baseline)
2. Balanced Random Forest
3. XGBoost Classifier
4. LightGBM Classifier

Evaluates models on ROC-AUC, PR-AUC, Gini, Confusion Matrices,
performs cost-sensitive threshold optimization, and runs TreeSHAP interpretability.
"""

import os
import sys
import re
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import shap

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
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

# Banking Loss Assumptions
COST_FN = 60000.0  # Loss Given Default (~60% of average $100k credit exposure)
COST_FP = 5000.0   # Forfeited Net Interest Margin (~5% on false positive rejection)

def ensure_dirs(base_paths):
    for base in base_paths:
        os.makedirs(os.path.join(base, "models"), exist_ok=True)
        os.makedirs(os.path.join(base, "reports", "figures"), exist_ok=True)

def save_fig_multiloc(fig, filename, base_paths):
    for base in base_paths:
        target_path = os.path.join(base, "reports", "figures", filename)
        fig.savefig(target_path, dpi=300, bbox_inches='tight')
    print(f"  [Saved Figure] {filename}")
    plt.close(fig)

def compute_cost_curve(y_true, y_prob):
    """Compute financial loss curve across decision thresholds."""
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
    print("STEP 4: CREDIT RISK MODEL DEVELOPMENT & EVALUATION")
    print("=" * 80)
    
    base_paths = [
        r"C:\Users\Alka\Downloads\Credit Risk Analytics & Prediction",
        r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction"
    ]
    ensure_dirs(base_paths)
    
    data_dir = os.path.join(base_paths[0], "data", "processed")
    print(f"Loading preprocessed datasets from: {data_dir}")
    
    t0 = time.time()
    X_train = pd.read_parquet(os.path.join(data_dir, "train_processed.parquet"))
    X_val = pd.read_parquet(os.path.join(data_dir, "val_processed.parquet"))
    y_train = pd.read_parquet(os.path.join(data_dir, "train_target.parquet"))['TARGET']
    y_val = pd.read_parquet(os.path.join(data_dir, "val_target.parquet"))['TARGET']
    print(f"Loaded datasets in {time.time()-t0:.2f}s | Train: {X_train.shape} | Val: {X_val.shape}")
    
    # Sanitize column names for LightGBM JSON compliance
    clean_cols = [re.sub(r'[^A-Za-z0-9_]+', '_', c) for c in X_train.columns]
    X_train.columns = clean_cols
    X_val.columns = clean_cols
    print("Sanitized feature names for LightGBM/JSON compliance (0 special characters).")
    
    # Scale data for Logistic Regression
    print("Standardizing features for Logistic Regression baseline...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    models = {}
    preds_prob = {}
    train_times = {}
    
    # -------------------------------------------------------------
    # MODEL 1: LOGISTIC REGRESSION (BASELINE)
    # -------------------------------------------------------------
    print("\n--- 1. Training Logistic Regression (Baseline) ---")
    t_start = time.time()
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, solver='lbfgs', n_jobs=-1)
    lr.fit(X_train_scaled, y_train)
    train_times['Logistic Regression'] = time.time() - t_start
    models['Logistic Regression'] = lr
    preds_prob['Logistic Regression'] = lr.predict_proba(X_val_scaled)[:, 1]
    print(f"Logistic Regression trained in {train_times['Logistic Regression']:.2f}s.")
    
    # -------------------------------------------------------------
    # MODEL 2: BALANCED RANDOM FOREST
    # -------------------------------------------------------------
    print("\n--- 2. Training Balanced Random Forest ---")
    t_start = time.time()
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=25,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    train_times['Random Forest'] = time.time() - t_start
    models['Random Forest'] = rf
    preds_prob['Random Forest'] = rf.predict_proba(X_val)[:, 1]
    print(f"Random Forest trained in {train_times['Random Forest']:.2f}s.")
    
    # -------------------------------------------------------------
    # MODEL 3: XGBOOST CLASSIFIER
    # -------------------------------------------------------------
    print("\n--- 3. Training XGBoost Classifier ---")
    t_start = time.time()
    scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()  # exactly 11.387
    xgb_clf = xgb.XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1
    )
    xgb_clf.fit(X_train, y_train)
    train_times['XGBoost'] = time.time() - t_start
    models['XGBoost'] = xgb_clf
    preds_prob['XGBoost'] = xgb_clf.predict_proba(X_val)[:, 1]
    print(f"XGBoost trained in {train_times['XGBoost']:.2f}s.")
    
    # -------------------------------------------------------------
    # MODEL 4: LIGHTGBM CLASSIFIER
    # -------------------------------------------------------------
    print("\n--- 4. Training LightGBM Classifier ---")
    t_start = time.time()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    lgb_clf.fit(X_train, y_train)
    train_times['LightGBM'] = time.time() - t_start
    models['LightGBM'] = lgb_clf
    preds_prob['LightGBM'] = lgb_clf.predict_proba(X_val)[:, 1]
    print(f"LightGBM trained in {train_times['LightGBM']:.2f}s.")
    
    # -------------------------------------------------------------
    # 5. METRICS EVALUATION & BENCHMARK MATRIX
    # -------------------------------------------------------------
    print("\n--- 5. Evaluating All Models on Out-of-Sample Validation Data ---")
    results = []
    cost_curves = {}
    
    for name, probs in preds_prob.items():
        roc_auc = roc_auc_score(y_val, probs)
        pr_auc = average_precision_score(y_val, probs)
        gini = 2 * roc_auc - 1
        
        # Default 0.5 threshold
        preds_50 = (probs >= 0.5).astype(int)
        tn_50, fp_50, fn_50, tp_50 = confusion_matrix(y_val, preds_50).ravel()
        cost_50 = (fn_50 * COST_FN) + (fp_50 * COST_FP)
        
        # Cost-sensitive optimal threshold
        cc = compute_cost_curve(y_val, probs)
        cost_curves[name] = cc
        best_t = cc['best_threshold']
        preds_opt = (probs >= best_t).astype(int)
        tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_val, preds_opt).ravel()
        cost_opt = cc['min_cost']
        
        res = {
            'Model': name,
            'ROC_AUC': roc_auc,
            'PR_AUC': pr_auc,
            'Gini': gini,
            'Train_Time_Sec': train_times[name],
            # At 0.5 threshold
            'Prec_0.5': precision_score(y_val, preds_50, zero_division=0),
            'Rec_0.5': recall_score(y_val, preds_50, zero_division=0),
            'F1_0.5': f1_score(y_val, preds_50, zero_division=0),
            'Cost_0.5_M': cost_50 / 1e6,
            'FN_0.5': int(fn_50),
            'FP_0.5': int(fp_50),
            # At optimal threshold
            'Best_Threshold': best_t,
            'Prec_Opt': precision_score(y_val, preds_opt, zero_division=0),
            'Rec_Opt': recall_score(y_val, preds_opt, zero_division=0),
            'F1_Opt': f1_score(y_val, preds_opt, zero_division=0),
            'Cost_Opt_M': cost_opt / 1e6,
            'Cost_Savings_M': (cost_50 - cost_opt) / 1e6,
            'FN_Opt': int(fn_opt),
            'FP_Opt': int(fp_opt),
            'TP_Opt': int(tp_opt),
            'TN_Opt': int(tn_opt)
        }
        results.append(res)
        print(f"  {name:<20} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | Gini: {gini:.4f} | Best Threshold: {best_t:.2f} | Loss: ${cost_opt/1e6:.2f}M")
        
    res_df = pd.DataFrame(results)
    
    # -------------------------------------------------------------
    # 6. VISUALIZATION 1: ROC CURVES
    # -------------------------------------------------------------
    print("\n--- 6. Generating ROC Curves ---")
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {'Logistic Regression': NEUTRAL_GRAY, 'Random Forest': SAFE_BLUE, 'XGBoost': ORANGE_ACCENT, 'LightGBM': FOREST_GREEN}
    
    for name, probs in preds_prob.items():
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc_val = roc_auc_score(y_val, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=colors[name], linewidth=2.2)
        
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Random Guess (AUC = 0.5000)")
    ax.set_title("Receiver Operating Characteristic (ROC) Comparison", fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    save_fig_multiloc(fig, "10_roc_curves.png", base_paths)
    
    # -------------------------------------------------------------
    # 7. VISUALIZATION 2: PRECISION-RECALL CURVES
    # -------------------------------------------------------------
    print("\n--- 7. Generating Precision-Recall Curves ---")
    fig, ax = plt.subplots(figsize=(9, 7))
    baseline_def_rate = float(y_val.mean())
    
    for name, probs in preds_prob.items():
        prec, rec, _ = precision_recall_curve(y_val, probs)
        pr_val = average_precision_score(y_val, probs)
        ax.plot(rec, prec, label=f"{name} (PR-AUC = {pr_val:.4f})", color=colors[name], linewidth=2.2)
        
    ax.axhline(baseline_def_rate, color='red', linestyle='--', label=f"No-Skill Baseline ({baseline_def_rate:.2%})")
    ax.set_title("Precision-Recall (PR) Curves: Default Detection Power", fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Recall (Fraction of Actual Defaults Caught)", fontsize=11)
    ax.set_ylabel("Precision (Fraction of Predicted Defaults True)", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    save_fig_multiloc(fig, "11_pr_curves.png", base_paths)
    
    # -------------------------------------------------------------
    # 8. VISUALIZATION 3: 4-PANEL CONFUSION MATRICES
    # -------------------------------------------------------------
    print("\n--- 8. Generating Confusion Matrix Comparison ---")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for i, (name, probs) in enumerate(preds_prob.items()):
        row = res_df[res_df['Model'] == name].iloc[0]
        best_t = row['Best_Threshold']
        preds = (probs >= best_t).astype(int)
        cm = confusion_matrix(y_val, preds)
        
        sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False, ax=axes[i], annot_kws={"size": 13, "weight": "bold"})
        axes[i].set_title(f"{name}\n(Optimal Decision Cutoff: {best_t:.2f})", fontsize=12, fontweight='bold')
        axes[i].set_xlabel("Predicted Class (0: Repaid, 1: Default)", fontsize=10)
        axes[i].set_ylabel("Actual Class (0: Repaid, 1: Default)", fontsize=10)
        axes[i].set_xticklabels(['Repaid (0)', 'Default (1)'])
        axes[i].set_yticklabels(['Repaid (0)', 'Default (1)'])
        
        recall_pct = (row['TP_Opt'] / (row['TP_Opt'] + row['FN_Opt'])) * 100
        prec_pct = (row['TP_Opt'] / (row['TP_Opt'] + row['FP_Opt'])) * 100
        axes[i].text(0.5, -0.18, f"Recall: {recall_pct:.1f}% | Precision: {prec_pct:.1f}% | Total Loss: ${row['Cost_Opt_M']:.2f}M",
                     ha='center', va='center', transform=axes[i].transAxes, fontsize=9.5, fontweight='bold', color='#1B365D')
        
    plt.suptitle("Confusion Matrices at Cost-Optimal Thresholds ($60k False Negative vs $5k False Positive)", fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    save_fig_multiloc(fig, "12_confusion_matrices.png", base_paths)
    
    # -------------------------------------------------------------
    # 9. VISUALIZATION 4: THRESHOLD VS EXPECTED FINANCIAL LOSS CURVE
    # -------------------------------------------------------------
    print("\n--- 9. Generating Expected Loss vs Threshold Curve ---")
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    best_model_name = res_df.sort_values(by='PR_AUC', ascending=False).iloc[0]['Model']
    cc = cost_curves[best_model_name]
    
    ax1.plot(cc['thresholds'], cc['costs'] / 1e6, color=RISK_RED, linewidth=2.5, label="Total Expected Portfolio Loss ($M)")
    ax1.axvline(cc['best_threshold'], color='black', linestyle='--', label=f"Cost-Optimal Threshold = {cc['best_threshold']:.2f} (Loss: ${cc['min_cost']/1e6:.2f}M)")
    ax1.axvline(0.50, color='gray', linestyle=':', label=f"Standard Cutoff (0.50)")
    ax1.set_xlabel("Credit Decision Probability Cutoff (Threshold)", fontsize=11)
    ax1.set_ylabel("Total Expected Credit Loss ($ Millions)", fontsize=11, color=RISK_RED)
    ax1.tick_params(axis='y', labelcolor=RISK_RED)
    
    ax2 = ax1.twinx()
    ax2.plot(cc['thresholds'], cc['recalls'] * 100, color=SAFE_BLUE, linestyle='-.', alpha=0.8, label="Default Recall (%)")
    ax2.plot(cc['thresholds'], cc['precisions'] * 100, color=FOREST_GREEN, linestyle=':', alpha=0.8, label="Default Precision (%)")
    ax2.set_ylabel("Rate (%)", fontsize=11, color=SAFE_BLUE)
    ax2.tick_params(axis='y', labelcolor=SAFE_BLUE)
    ax2.grid(False)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9.5)
    ax1.set_title(f"Cost-Sensitive Cutoff Optimization ({best_model_name}): Minimizing Financial Losses", fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    save_fig_multiloc(fig, "14_threshold_cost_curve.png", base_paths)
    
    # -------------------------------------------------------------
    # 10. SHAP INTERPRETABILITY & FEATURE IMPORTANCE
    # -------------------------------------------------------------
    print("\n--- 10. Computing SHAP Feature Importance on LightGBM ---")
    # Use LightGBM for TreeSHAP
    lgb_best = models['LightGBM']
    
    # Sample 2,000 validation records for fast, exact TreeSHAP computation
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_val), size=2500, replace=False)
    X_val_sample = X_val.iloc[sample_indices]
    
    explainer = shap.TreeExplainer(lgb_best)
    shap_values = explainer.shap_values(X_val_sample)
    
    # In binary classification, shap_values is a matrix or list depending on lightgbm/shap version
    if isinstance(shap_values, list):
        shap_vals_matrix = shap_values[1]
    else:
        shap_vals_matrix = shap_values
        
    # SHAP Beeswarm Plot
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_vals_matrix, X_val_sample, max_display=15, show=False)
    plt.title("TreeSHAP Summary Plot: Top 15 Factors Driving Loan Default Propensity", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    save_fig_multiloc(plt.gcf(), "13_shap_summary.png", base_paths)
    
    # SHAP Mean Absolute Importance Bar Chart
    mean_abs_shap = np.abs(shap_vals_matrix).mean(axis=0)
    top_shap_df = pd.DataFrame({'feature': X_val.columns, 'importance': mean_abs_shap}).sort_values(by='importance', ascending=False).head(15)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=top_shap_df, hue='feature', palette='Blues_r', legend=False, ax=ax, edgecolor='black')
    ax.set_title("Global Feature Importance: Mean Absolute SHAP Value (Impact on Model Output)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)", fontsize=10)
    ax.set_ylabel("Risk Feature", fontsize=10)
    for i, v in enumerate(top_shap_df['importance']):
        ax.text(v + 0.005, i, f"{v:.4f}", va='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    save_fig_multiloc(fig, "15_shap_feature_importance.png", base_paths)
    
    # -------------------------------------------------------------
    # 11. SERIALIZE ALL MODELS & ARTIFACTS
    # -------------------------------------------------------------
    print("\n--- 11. Saving Trained Models & Metrics ---")
    metrics_export = res_df.to_dict(orient='records')
    
    for base in base_paths:
        m_dir = os.path.join(base, "models")
        os.makedirs(m_dir, exist_ok=True)
        joblib.dump(models['Logistic Regression'], os.path.join(m_dir, "logistic_regression.joblib"))
        joblib.dump(models['Random Forest'], os.path.join(m_dir, "random_forest.joblib"))
        joblib.dump(models['XGBoost'], os.path.join(m_dir, "xgboost_model.joblib"))
        joblib.dump(models['LightGBM'], os.path.join(m_dir, "lightgbm_model.joblib"))
        joblib.dump(scaler, os.path.join(m_dir, "scaler.joblib"))
        
        with open(os.path.join(m_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics_export, f, indent=2)
            
        # Top 15 SHAP features export
        top_shap_df.to_csv(os.path.join(m_dir, "top_shap_features.csv"), index=False)
        print(f"  [+] Saved trained models and metrics to: {m_dir}")
        
    # -------------------------------------------------------------
    # 12. GENERATE COMPREHENSIVE BUSINESS REPORT
    # -------------------------------------------------------------
    print("\n--- 12. Generating Comprehensive Model Evaluation Report ---")
    for base in base_paths:
        report_path = os.path.join(base, "reports", "model_evaluation_report.md")
        generate_model_report(report_path, res_df, top_shap_df, best_model_name)
        
    print("\n" + "=" * 80)
    print("STEP 4: MODEL DEVELOPMENT & EVALUATION COMPLETED SUCCESSFULLY.")
    print("=" * 80)

def generate_model_report(report_path, res_df, top_shap_df, best_model_name):
    """Write executive-ready markdown report reports/model_evaluation_report.md."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    # Table rows formatting
    table_rows = []
    for _, r in res_df.iterrows():
        table_rows.append(
            f"| **{r['Model']}** | **{r['ROC_AUC']:.4f}** | **{r['PR_AUC']:.4f}** | **{r['Gini']:.4f}** | "
            f"{r['Rec_0.5']:.2%} | {r['Prec_0.5']:.2%} | {r['Best_Threshold']:.2f} | "
            f"**{r['Rec_Opt']:.2%}** | {r['Prec_Opt']:.2%} | **${r['Cost_Opt_M']:.2f}M** | {r['Train_Time_Sec']:.1f}s |"
        )
        
    interpretations = {
        'EXT_SOURCES_WEIGHTED_MEAN': 'Composite bureau score; higher score indicates established creditworthiness',
        'EXT_SOURCE_2': 'External credit bureau rating 2; strong negative correlation with default',
        'EXT_SOURCE_3': 'External credit bureau rating 3; strong negative correlation with default',
        'EXT_SOURCE_1': 'External credit bureau rating 1; historical repayment reliability',
        'PAYMENT_RATE': 'Annuity-to-credit ratio; higher rates signal aggressive debt repayment burdens',
        'AGE_YEARS': 'Applicant age in years; younger borrowers exhibit higher early default frequency',
        'EMPLOYED_TO_AGE_RATIO': 'Career stability index; higher ratio denotes uninterrupted formal employment',
        'DAYS_BIRTH': 'Applicant age in days; strong predictor of life-stage financial stability',
        'DAYS_EMPLOYED': 'Duration of current tenure; short tenure signals employment volatility',
        'OCCUPATION_TYPE_TE': 'Target-encoded occupation risk; labor and drivers exhibit elevated default odds',
        'ORGANIZATION_TYPE_TE': 'Target-encoded employer sector risk; self-employed and transport carry risk',
        'AMT_ANNUITY': 'Annual installment obligation; strains monthly liquidity if oversized',
        'AMT_CREDIT': 'Total principal borrowed; higher exposure amplifies potential default magnitude',
        'ANNUITY_TO_INCOME': 'Debt service-to-income ratio (DTI); critical affordability indicator',
        'CREDIT_TO_INCOME': 'Total leverage multiplier; high ratios indicate over-leveraged borrowers',
        'DAYS_ID_PUBLISH': 'Recency of official identification document renewal',
        'DAYS_REGISTRATION': 'Stability of registered residential address over time'
    }
    shap_rows = []
    for rank, (_, r) in enumerate(top_shap_df.iterrows(), 1):
        feat = r['feature']
        imp = r['importance']
        desc = interpretations.get(feat, 'Engineered credit risk indicator / interaction term')
        shap_rows.append(f"| {rank} | `{feat}` | **{imp:.4f}** | {desc} |")
        
    template_candidates = [
        os.path.join(os.path.dirname(report_path), "model_evaluation_template.md"),
        r"C:\Users\Alka\OneDrive\Desktop\Credit Risk Analytics & Prediction\reports\model_evaluation_template.md",
        r"C:\Users\Alka\Downloads\Credit Risk Analytics & Prediction\reports\model_evaluation_template.md"
    ]
    template_text = None
    for tc in template_candidates:
        if os.path.exists(tc):
            with open(tc, "r", encoding="utf-8") as f:
                template_text = f.read()
            break
            
    if template_text is None:
        raise FileNotFoundError("Could not find reports/model_evaluation_template.md!")
        
    replacements = {
        "{{TIMESTAMP}}": time.strftime('%Y-%m-%d %H:%M:%S'),
        "{{TABLE_ROWS}}": "\n".join(table_rows),
        "{{SHAP_ROWS}}": "\n".join(shap_rows)
    }
    for k, v in replacements.items():
        template_text = template_text.replace(k, v)
        
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(template_text)
    print(f"  [Saved Report] {report_path}")

if __name__ == "__main__":
    main()
