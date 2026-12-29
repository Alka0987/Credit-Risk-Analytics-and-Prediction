# Step 8 - Robustness and Stability Validation

## 1. Validation Dataset
- Candidate B: 61,503 applicants
- Candidate C: 61,503 applicants
- Same applicant IDs and TARGET values.
- No duplicate applicant IDs.
- No missing values in required columns.

## 2. Prediction Comparison
- Pearson correlation: 0.986981
- Spearman correlation: 0.987407
- Mean absolute PD difference: 0.007935
- Maximum absolute PD difference: 0.154457
- Risk-band agreement: 90.56%
- Policy decision agreement: 93.52%

## 3. Candidate Disagreement
- Total applicants: 61,503
- Applicants with any disagreement: 8,712
- Risk-band disagreements: 5,806
- Policy decision disagreements: 3,983
- Disagreement percentage: 14.17%

## 4. Default Rate Comparison
- Agreement group: 52,791 applicants
- Agreement group defaults: 4,207
- Agreement group default rate: 7.97%
- Disagreement group: 8,712 applicants
- Disagreement group defaults: 758
- Disagreement group default rate: 8.70%

## 5. Interpretation
- Both candidates show highly correlated PD predictions.
- Risk-band and policy decisions are not identical.
- The disagreement group has a 0.73 percentage-point higher observed default rate.
- Applicant-level disagreements require further review before final model selection.

## 6. Limitations
- This comparison uses the same validation holdout for both candidates.
- It is not temporal, out-of-time, or external stability validation.
- High correlation does not establish model reliability or fairness.
- No model or policy changes were made during this audit.

## 7. Conclusion
Candidate B and Candidate C demonstrate strong prediction correlation, with measurable differences in individual risk classifications and policy decisions. Further temporal and independent validation is recommended before deployment.
