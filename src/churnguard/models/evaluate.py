"""Évaluation finale sur le jeu de test et seuil de décision selon le coût métier."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/model.joblib")
OUT_PATH = Path("reports/evaluation.json")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def net_gain(y_true, proba, threshold, contact_cost, customer_value, save_rate):
    """Gain net d'une campagne : on contacte les clients dont proba >= seuil."""
    y_true = np.asarray(y_true)
    contacted = np.asarray(proba) >= threshold
    saved = contacted & (y_true == 1)
    return float(
        save_rate * customer_value * saved.sum() - contact_cost * contacted.sum()
    )


def best_threshold(y_true, proba, **costs):
    grid = np.linspace(0.05, 0.95, 91)
    gains = [net_gain(y_true, proba, t, **costs) for t in grid]
    best = int(np.argmax(gains))
    return float(grid[best]), float(gains[best])


def classification_metrics(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
    }


def main() -> None:
    costs = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["business"]
    model = joblib.load(MODEL_PATH)
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    proba_val = model.predict_proba(val[FEATURES])[:, 1]
    proba_test = model.predict_proba(test[FEATURES])[:, 1]

    threshold, val_gain = best_threshold(val[TARGET], proba_val, **costs)
    y_test = test[TARGET]

    report = {
        "threshold": threshold,
        "val_net_gain": val_gain,
        "test_metrics_at_threshold": classification_metrics(
            y_test, proba_test, threshold
        ),
        "test_metrics_at_0.5": classification_metrics(y_test, proba_test, 0.5),
        "test_net_gain_model": net_gain(y_test, proba_test, threshold, **costs),
        "test_net_gain_contact_everyone": net_gain(
            y_test, np.ones(len(y_test)), 0.5, **costs
        ),
        "test_net_gain_contact_nobody": 0.0,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
