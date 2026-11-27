import joblib
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

MODEL_PATH = Path("model.joblib")
if not MODEL_PATH.exists():
    raise RuntimeError("Model file not found. Run train.py first.")

model = joblib.load(MODEL_PATH)

class PredictRequest(BaseModel):
    features: List[float]

class PredictResponse(BaseModel):
    prediction: int

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.features) != 4:
        raise HTTPException(status_code=400, detail="Expected 4 features for Iris dataset")
    pred = model.predict([req.features])
    return PredictResponse(prediction=int(pred[0]))
