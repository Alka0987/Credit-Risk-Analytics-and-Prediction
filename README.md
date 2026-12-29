# Credit Risk Analytics & Prediction

End-to-end machine learning project for credit default risk prediction using the Home Credit Default Risk dataset.

## Key Results
- Primary model: LightGBM Candidate B
- Features: 180
- Validation ROC-AUC: 0.7681
- Validation PR-AUC: 0.2559
- Calibration: Platt Scaling
- Alternative: Candidate C

## Project Workflow
EDA, preprocessing, feature engineering, model optimization, calibration, fairness validation, stability analysis, final selection and FastAPI deployment.

## API
See deployment/README.md for setup and usage.

## Dataset
https://www.kaggle.com/competitions/home-credit-default-risk

Raw and processed datasets are excluded.

## Limitations
Research prototype only. API expects 180 preprocessed numeric features. It is not production-ready for lending decisions.

## Author
Alka Kumari
GitHub: https://github.com/Alka0987
LinkedIn: https://linkedin.com/in/alka-kumari-999392321
