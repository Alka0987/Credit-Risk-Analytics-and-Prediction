import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from deployment.api.main import app

client = TestClient(app)

@pytest.fixture
def valid_features():
    data = pd.read_parquet("data/processed/val_processed.parquet")
    features = json.load(open("models/final/feature_lists.json"))["Candidate_B_features_180"]
    row = data.iloc[0]
    return {
        name: float(row["WALLSMATERIAL_MODE_Stone,_brick"]
                    if name == "WALLSMATERIAL_MODE_Stone__brick"
                    else row[name])
        for name in features
    }

def test_root():
    response = client.get("/")
    assert response.status_code == 200

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_valid_prediction(valid_features):
    response = client.post("/predict", json={"features": valid_features})
    assert response.status_code == 200
    assert 0 <= response.json()["calibrated_default_probability"] <= 1

def test_missing_feature(valid_features):
    valid_features.pop(next(iter(valid_features)))
    response = client.post("/predict", json={"features": valid_features})
    assert response.status_code == 422

def test_extra_feature(valid_features):
    valid_features["EXTRA_FEATURE"] = 1.0
    response = client.post("/predict", json={"features": valid_features})
    assert response.status_code == 422
