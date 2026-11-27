import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serve import app

client = TestClient(app)

@pytest.fixture(scope="session", autouse=True)
def train_model():
    """Ensure the model is trained before any tests run."""
    model_path = Path("model.joblib")
    if not model_path.exists():
        # Run train.py to generate the model
        result = subprocess.run(["python", "train.py"], capture_output=True, text=True)
        assert result.returncode == 0, f"Training failed: {result.stderr}"
    yield
    # Cleanup (optional)
    if model_path.exists():
        model_path.unlink()

def test_prediction_success():
    # Example from Iris dataset: setosa features
    payload = {"features": [5.1, 3.5, 1.4, 0.2]}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    # For setosa the class is 0
    assert data["prediction"] == 0

def test_prediction_invalid_feature_length():
    payload = {"features": [5.1, 3.5]}  # Too short
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert response.json()["detail"] == "Expected 4 features for Iris dataset"
