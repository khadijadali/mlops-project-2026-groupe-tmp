"""API d'inférence : prédiction du churn client."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from churnguard.api.schemas import CustomerFeatures, PredictionResponse
from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
EVALUATION_PATH = Path(os.getenv("EVALUATION_PATH", "reports/evaluation.json"))
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_threshold() -> float:
    if EVALUATION_PATH.exists():
        report = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        return round(float(report.get("threshold", 0.5)), 4)
    return 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    app.state.threshold = load_threshold()
    yield


app = FastAPI(title="ChurnGuard API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    row = row.astype({c: "float64" for c in NUMERIC_FEATURES})
    proba = float(model.predict_proba(row)[0, 1])
    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn=proba >= app.state.threshold,
        threshold=app.state.threshold,
    )
