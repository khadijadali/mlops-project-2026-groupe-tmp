"""Entraînement de plusieurs modèles avec suivi MLflow et Model Registry."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("reports/metrics.json")
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "churnguard"
REGISTERED_MODEL = "churnguard-churn"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def get_models(p: dict) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            C=p["logreg_C"], max_iter=1000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=p["rf_n_estimators"],
            max_depth=p["rf_max_depth"],
            class_weight="balanced",
            random_state=p["seed"],
            n_jobs=-1,
        ),
    }


def evaluate(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
    }


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["train"]
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    best = None
    for name, estimator in get_models(params).items():
        pipe = build_pipeline(estimator)
        with mlflow.start_run(run_name=name):
            pipe.fit(train[FEATURES], train[TARGET])
            metrics = evaluate(val[TARGET], pipe.predict_proba(val[FEATURES])[:, 1])
            mlflow.log_param("model", name)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            proba = pipe.predict_proba(val[FEATURES])[:, 1]
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(
                val[TARGET], (proba >= 0.5).astype(int), ax=ax
            )
            mlflow.log_figure(fig, "confusion_matrix.png")
            plt.close(fig)
            model_info = mlflow.sklearn.log_model(
                pipe, name="model", skops_trusted_types=TRUSTED_TYPES
            )
        print(f"{name}: {metrics}")
        if best is None or metrics["roc_auc"] > best[2]["roc_auc"]:
            best = (name, pipe, metrics, model_info.model_uri)

    name, pipe, metrics, model_uri = best
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps({"model": name, **metrics}, indent=2), encoding="utf-8"
    )

    version = mlflow.register_model(model_uri, REGISTERED_MODEL)
    MlflowClient().set_registered_model_alias(
        REGISTERED_MODEL, "champion", version.version
    )
    print(
        f"Meilleur modèle (validation) : {name} "
        f"-> {REGISTERED_MODEL} v{version.version} (alias champion)"
    )


if __name__ == "__main__":
    main()
