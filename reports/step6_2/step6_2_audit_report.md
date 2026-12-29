# Step 6.2 - Scorecard, Policy and SHAP Audit Report
Audit date: 22 December 2026
Dataset: Home Credit Default Risk
Status: Internal validation checks completed
## 1. Scope
This report documents internal validation of Candidate B and Candidate C scorecard, calibrated PD, lending policy, risk segmentation and SHAP outputs. Original Step 6 artifacts were preserved.
## 2. Validation Dataset Integrity
Validation rows: 61,503 for both candidates.
Duplicate applicant IDs: 0 for both candidates.
Missing cells: 0 for both candidates.
Non-default cases: 56,538 for both candidates.
Default cases: 4,965 for both candidates.
## 3. Model Comparison
Candidate B: 180 features; ROC-AUC 0.768104; PR-AUC 0.255929; Brier 0.067230; Log Loss 0.243190; ECE 0.002840.
Candidate C: 177 features; ROC-AUC 0.765988; PR-AUC 0.255058; Brier 0.067321; Log Loss 0.243741; ECE 0.002673.
Candidate B has slightly stronger validation ranking, Brier and log-loss metrics. Candidate C has slightly lower ECE. Candidate B remains provisional; no final production model selection is declared.
## 4. Illustrative Lending Policy
Approve: calibrated PD below 6%, subject to standard verification.
Manual Review: calibrated PD from 6% to below 11%.
Manual Review escalation: low-PD applicants meeting documented escalation conditions.
Reject: calibrated PD of 11% or higher.
Escalation 1: AMT_CREDIT greater than  million.
Escalation 2: Missing EXT_SOURCE_1 combined with high PAYMENT_RATE.
## 5. Policy Outcomes
Candidate B: Approve 24,052; Manual Review 22,577; Reject 14,874; Total 61,503.
Candidate C: Approve 23,979; Manual Review 22,715; Reject 14,809; Total 61,503.
Candidate B Manual Review reasons: PD 6%-11% = 13,003; high exposure = 6,576; missing EXT_SOURCE_1 and high PAYMENT_RATE = 2,998.
Candidate C Manual Review reasons: PD 6%-11% = 13,131; high exposure = 6,597; missing EXT_SOURCE_1 and high PAYMENT_RATE = 2,987.
## 6. Policy Audit Results
PD >= 11% but not Reject: 0 for both candidates.
PD < 11% but Reject: 0 for both candidates.
PD >= 6% but Approve: 0 for both candidates.
Unexpected low-PD decisions: 0 for both candidates.
Manual Review with PD >= 11%: 0 for both candidates.
All tested policy checks passed. All low-PD Manual Review cases had documented escalation reasons.
## 7. Risk Segmentation
Candidate B: Low 29,391 (2.538% observed default); Moderate 15,438 (7.008%); High 11,092 (13.776%); Very High 5,582 (28.825%).
Candidate C: Low 29,255 (2.560% observed default); Moderate 15,614 (7.109%); High 11,118 (13.501%); Very High 5,516 (29.097%).
Both candidates show increasing observed default rates across risk bands.
## 8. Scorecard Validation
Base score: 600; Base PD: 5%; Base odds: 19:1; PDO: 40; Score range: 300-900.
Formula: Score = Offset + Factor * ln((1 - PD) / PD).
Scorecard reconciliation passed for all 61,503 applicants in both candidates, with zero mismatches.
## 9. SHAP Explainability
Candidate B global SHAP analysis identifies EXT_SOURCES_WEIGHTED_MEAN as the highest mean absolute SHAP importance feature.
SHAP describes model contributions, not causality.
Three applicant-level explanation cases were generated. All three had actual TARGET = 0; they must not be described as correctly identified defaults.
SHAP log-odds reconciliation passed for all three cases.
## 10. Limitations and Required Reviews
1. Policy thresholds and escalation conditions are illustrative and require business validation.
2. Cost assumptions are illustrative and require validation against actual lending economics.
3. Candidate B retains age-related information and requires fair-lending, legal and proxy-feature review.
4. Candidate C also requires fairness and proxy-feature assessment.
5. Internal checks do not establish regulatory compliance or production readiness.
6. Independent testing, drift monitoring, operational validation and governance approval remain necessary.
7. No final model selection is declared.
## 11. Conclusion
Step 6.2 internal validation checks were completed for Candidate B and Candidate C. The tested dataset integrity, policy rules, escalation reasons, scorecard reconciliation and SHAP reconciliation checks passed. Further reviews and validation remain necessary before any production use.

---
End of Report
