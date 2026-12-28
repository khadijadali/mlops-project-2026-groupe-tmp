"""API d'inférence : prédiction du churn client."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CollectorRegistry, Counter
from prometheus_client.openmetrics.exposition import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)

from churnguard.api.schemas import (
    BatchPredictionResponse,
    BatchRequest,
    CustomerFeatures,
    PredictionResponse,
)
from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnguard.monitoring.metrics import build_registry

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
EVALUATION_PATH = Path(os.getenv("EVALUATION_PATH", "reports/evaluation.json"))
DRIFT_PATH = Path(os.getenv("DRIFT_PATH", "reports/drift_report.json"))
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PREDICTIONS = Counter(
    "churnguard_predictions", "Nombre de prédictions servies", registry=None
)
CHURN_PREDICTIONS = Counter(
    "churnguard_churn_predictions", "Prédictions de churn", registry=None
)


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


@app.get("/metrics")
def metrics() -> Response:
    """Métriques Prometheus : prédictions servies et dérive la plus récente."""
    registry = CollectorRegistry()
    if DRIFT_PATH.exists():
        report = json.loads(DRIFT_PATH.read_text(encoding="utf-8"))
        registry = build_registry(report)
    registry.register(PREDICTIONS)
    registry.register(CHURN_PREDICTIONS)
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    row = row.astype({c: "float64" for c in NUMERIC_FEATURES})
    proba = float(model.predict_proba(row)[0, 1])
    churn = proba >= app.state.threshold
    PREDICTIONS.inc()
    if churn:
        CHURN_PREDICTIONS.inc()
    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn=churn,
        threshold=app.state.threshold,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchRequest) -> BatchPredictionResponse:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    rows = pd.DataFrame([c.model_dump() for c in request.customers])[FEATURES]
    rows = rows.astype({c: "float64" for c in NUMERIC_FEATURES})
    probas = model.predict_proba(rows)[:, 1]
    threshold = app.state.threshold
    results = [
        PredictionResponse(
            churn_probability=round(float(p), 4),
            churn=bool(p >= threshold),
            threshold=threshold,
        )
        for p in probas
    ]
    PREDICTIONS.inc(len(results))
    CHURN_PREDICTIONS.inc(sum(r.churn for r in results))
    return BatchPredictionResponse(predictions=results)
