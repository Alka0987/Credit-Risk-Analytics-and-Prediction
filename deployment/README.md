# Credit Risk Prediction API

## Overview
FastAPI research prototype using Candidate B LightGBM model with Platt calibration.

## Model Details
- Selected model: Candidate B
- Input: Exactly 180 preprocessed numeric features
- Calibration: Platt scaling
- Output: Default probability, credit score and risk band

## Run API
```powershell
& "C:\Users\Alka\anaconda3\python.exe" -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8000
```

## API Endpoints
- GET /
- GET /health
- POST /predict

API documentation: http://127.0.0.1:8000/docs

## Run Tests
```powershell
& "C:\Users\Alka\anaconda3\python.exe" -m pytest deployment/tests/test_api.py -v
```

## Limitations
- Requires exactly 180 preprocessed features.
- Does not accept raw applicant data.
- Policy decisions are not evaluated.
- Research prototype only; not approved for real lending decisions.
- Production security and monitoring are not implemented.
