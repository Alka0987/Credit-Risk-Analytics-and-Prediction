# Step 9 – Final Model Selection Report

## 1. Final Selection

Selected model: Candidate_B_No_Marital_180feat

Fallback model: Candidate_C_No_Marital_No_Age_177feat

Calibration: Platt Scaling

The original model files have been preserved. Final copies are stored under `models/final/`.

## 2. Model Comparison

| Metric | Candidate B | Candidate C |
|---|---:|---:|
| Features | 180 | 177 |
| ROC-AUC | 0.76810 | 0.76599 |
| PR-AUC | 0.25593 | 0.25506 |
| Brier Score | 0.06723 | 0.06732 |
| Log Loss | 0.24319 | 0.24374 |
| ECE Equal Width | 0.00284 | 0.00267 |

Candidate B was selected because it achieved stronger ROC-AUC, PR-AUC, Brier Score and Log Loss on the same untouched validation split. Candidate C remains the fallback.

## 3. Selection Considerations

- Candidate B has stronger overall ranking and probability-calibration metrics.
- Candidate C has marginally lower equal-width ECE.
- Fairness and subgroup differences were reviewed in Step 7.
- Prediction and decision stability were reviewed in Step 8.
- No claim of eliminating bias or guaranteeing fairness is made.

## 4. Scorecard Configuration

- Base score: 600
- Base calibrated PD: 5%
- Points to Double the Odds (PDO): 40
- Score range: 300–900

## 5. Illustrative Decision Policy

- Approve: PD below 6%, subject to escalation checks.
- Manual Review: PD from 6% to below 11%, or escalation triggers.
- Reject: PD of 11% or higher.

This policy requires business, compliance and regulatory review before real-world use.

## 6. Final Artifacts

- `models/final/candidate_b/model.joblib`
- `models/final/candidate_b/platt_calibrator.joblib`
- `models/final/candidate_c/model.joblib`
- `models/final/candidate_c/platt_calibrator.joblib`
- `models/final/feature_lists.json`
- `models/final/scorecard_config.json`
- `models/final/final_model_manifest.json`

## 7. Validation Limitations

- Metrics are based on the existing untouched validation split.
- Independent external and temporal validation have not been established.
- Fairness diagnostics are not legal compliance certification.
- The decision policy is illustrative, not an approved lending policy.
- Production deployment requires additional testing, monitoring and governance.

## 8. Conclusion

Candidate B with Platt calibration is the selected model for the final project package. Candidate C is retained as a fallback. Step 9 documents the model selection and preserves the supporting artifacts.

