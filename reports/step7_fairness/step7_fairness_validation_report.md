# Step 7 - Fairness Validation

## Scope
- Evaluated Candidate B and Candidate C on the Step 6.2 validation dataset.
- Approval rate is the percentage of applicants with policy_decision = Approve.
- AIR is each subgroup approval rate divided by the highest subgroup approval rate within that candidate.
- 80% is used only as a diagnostic four-fifths heuristic, not as proof of discrimination or legal compliance.
- This analysis does not establish fairness or unfairness and uses the existing validation holdout, not an external dataset.

## Gender Results
| Candidate   | Group   |   Applicants |   Defaults |   Default_Rate_% |   Approval_Rate_% |   AIR_% |
|:------------|:--------|-------------:|-----------:|-----------------:|------------------:|--------:|
| Candidate_B | F       |        40561 |       2836 |             6.99 |             42.97 |  100    |
| Candidate_B | M       |        20940 |       2129 |            10.17 |             31.61 |   73.56 |
| Candidate_C | F       |        40561 |       2836 |             6.99 |             42.77 |  100    |
| Candidate_C | M       |        20940 |       2129 |            10.17 |             31.66 |   74.02 |

## Age Results
| Candidate   | Group    |   Applicants |   Defaults |   Default_Rate_% |   Approval_Rate_% |   AIR_% |
|:------------|:---------|-------------:|-----------:|-----------------:|------------------:|--------:|
| Candidate_B | Under 35 |        16760 |       1793 |            10.7  |             29.53 |   57.62 |
| Candidate_B | 35-50    |        23935 |       1951 |             8.15 |             38.16 |   74.46 |
| Candidate_B | 50-62    |        15998 |        985 |             6.16 |             46.91 |   91.53 |
| Candidate_B | 62+      |         4810 |        236 |             4.91 |             51.25 |  100    |
| Candidate_C | Under 35 |        16760 |       1793 |            10.7  |             27.8  |   53.74 |
| Candidate_C | 35-50    |        23935 |       1951 |             8.15 |             39.21 |   75.8  |
| Candidate_C | 50-62    |        15998 |        985 |             6.16 |             46.54 |   89.97 |
| Candidate_C | 62+      |         4810 |        236 |             4.91 |             51.73 |  100    |

## Marital Status Results
| Candidate   | Group                |   Applicants |   Defaults |   Default_Rate_% |   Approval_Rate_% |   AIR_% |
|:------------|:---------------------|-------------:|-----------:|-----------------:|------------------:|--------:|
| Candidate_B | Civil marriage       |         5963 |        576 |             9.66 |             37.21 |   76.88 |
| Candidate_B | Married              |        39279 |       3010 |             7.66 |             38.71 |   79.98 |
| Candidate_B | Separated            |         3930 |        355 |             9.03 |             43.05 |   88.95 |
| Candidate_B | Single / not married |         9085 |        841 |             9.26 |             37.06 |   76.57 |
| Candidate_B | Widow                |         3246 |        183 |             5.64 |             48.4  |  100    |
| Candidate_C | Civil marriage       |         5963 |        576 |             9.66 |             36.59 |   74.23 |
| Candidate_C | Married              |        39279 |       3010 |             7.66 |             38.62 |   78.35 |
| Candidate_C | Separated            |         3930 |        355 |             9.03 |             43.89 |   89.04 |
| Candidate_C | Single / not married |         9085 |        841 |             9.26 |             36.33 |   73.71 |
| Candidate_C | Widow                |         3246 |        183 |             5.64 |             49.29 |  100    |

## Interpretation
- Review groups with AIR below 80% for potential approval-rate disparities.
- Differences may reflect risk patterns, model inputs, or correlated variables; further investigation is required.
- This audit does not change model features, model parameters, or policy thresholds.