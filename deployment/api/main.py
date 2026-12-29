from pathlib import Path
import math
import json

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "final" / "candidate_b"

model = joblib.load(MODEL_DIR / "model.joblib")
calibrator = joblib.load(MODEL_DIR / "platt_calibrator.joblib")

FEATURES = list(model.feature_name_)

BASE_SCORE = 600.0
BASE_ODDS = 19.0
PDO = 40.0
FACTOR = PDO / math.log(2.0)
OFFSET = BASE_SCORE - FACTOR * math.log(BASE_ODDS)

app = FastAPI(
    title="Credit Risk Prediction API",
    description="Credit default prediction using Candidate B LightGBM and Platt calibration. Input requires exactly 180 preprocessed model features.",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "message": "Credit Risk Prediction API is running",
        "model": "Candidate B",
        "required_features": len(FEATURES)
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "calibrator_loaded": calibrator is not None,
        "feature_count": len(FEATURES)
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    supplied = request.features
    missing = sorted(set(FEATURES) - set(supplied))
    extra = sorted(set(supplied) - set(FEATURES))

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input must contain exactly the 180 model features.",
                "missing_features": missing,
                "extra_features": extra
            }
        )

    if not all(math.isfinite(float(supplied[name])) for name in FEATURES):
        raise HTTPException(
            status_code=422,
            detail="All feature values must be finite numbers."
        )

    try:
        input_df = pd.DataFrame(
            [[float(supplied[name]) for name in FEATURES]],
            columns=FEATURES
        )

        raw_pd = float(model.predict_proba(input_df)[0, 1])
        calibrated_pd = float(
            calibrator.predict_proba(
                np.array([[raw_pd]], dtype=float)
            )[0, 1]
        )

        clipped_pd = float(np.clip(calibrated_pd, 1e-6, 1 - 1e-6))
        odds = (1.0 - clipped_pd) / clipped_pd
        raw_score = OFFSET + FACTOR * math.log(odds)
        score = int(np.clip(np.rint(raw_score), 300, 900))

        if calibrated_pd < 0.05:
            risk_band = "Low Risk"
        elif calibrated_pd < 0.10:
            risk_band = "Moderate Risk"
        elif calibrated_pd < 0.20:
            risk_band = "High Risk"
        else:
            risk_band = "Very High Risk"

        return {
            "model": "Candidate_B_No_Marital_180feat",
            "raw_default_probability": round(raw_pd, 6),
            "calibrated_default_probability": round(calibrated_pd, 6),
            "credit_score": score,
            "risk_band": risk_band,
            "policy_decision": "Not evaluated",
            "policy_note": "Underwriting policy requires additional original applicant attributes and is not applied by this endpoint.",
            "disclaimer": "Research prototype only. Not for real lending decisions."
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


