"""Flows Prefect : entraînement orchestré et boucle de réentraînement sur dérive."""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task

from churnguard.config import TARGET
from churnguard.data import clean as clean_stage
from churnguard.data import split as split_stage
from churnguard.models import evaluate as evaluate_stage
from churnguard.models import train as train_module
from churnguard.models.train import FEATURES
from churnguard.monitoring import run_drift
from churnguard.monitoring.simulator import DriftSimulator

DATA_DIR = Path("data/processed")
PARAMS_PATH = Path("params.yaml")
CANDIDATE_PATH = Path("models/candidate.joblib")


@task(retries=2, retry_delay_seconds=5)
def clean_data() -> str:
    clean_stage.main()
    return str(clean_stage.OUT_PATH)


@task(retries=2, retry_delay_seconds=5)
def split_data(clean_path: str) -> str:
    split_stage.main()
    return str(DATA_DIR)


@task(retries=2, retry_delay_seconds=5)
def train_models(data_dir: str) -> str:
    train_module.main()
    return str(train_module.MODEL_PATH)


@task(retries=1, retry_delay_seconds=5)
def evaluate_model(model_path: str) -> dict:
    evaluate_stage.main()
    report = json.loads(evaluate_stage.OUT_PATH.read_text(encoding="utf-8"))
    return {
        "threshold": report["threshold"],
        "test_roc_auc": report["test_metrics_at_threshold"]["roc_auc"],
        "test_net_gain": report["test_net_gain_model"],
    }


@task(retries=3, retry_delay_seconds=[5, 15, 30])
def measure_drift(intensity: float) -> dict:
    return run_drift.run(intensity)


@task(retries=1, retry_delay_seconds=10)
def make_html_report(intensity: float) -> str:
    from churnguard.monitoring import evidently_report

    return str(evidently_report.generate(intensity))


@task(retries=1, retry_delay_seconds=10)
def retrain_candidate(intensity: float) -> dict:
    """Entraîne un candidat sur train + données dérivées, puis le compare au champion
    sur une validation dérivée. Le candidat devient champion seulement s'il est
    meilleur."""
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))["train"]
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    drifted_train = DriftSimulator(intensity, seed=1).apply(train)
    drifted_val = DriftSimulator(intensity, seed=2).apply(val)
    new_train = pd.concat([train, drifted_train], ignore_index=True)

    champion = joblib.load(train_module.MODEL_PATH)
    champion_metrics = train_module.evaluate(
        drifted_val[TARGET], champion.predict_proba(drifted_val[FEATURES])[:, 1]
    )

    best = None
    for name, estimator in train_module.get_models(params).items():
        pipe = train_module.build_pipeline(estimator)
        pipe.fit(new_train[FEATURES], new_train[TARGET])
        metrics = train_module.evaluate(
            drifted_val[TARGET], pipe.predict_proba(drifted_val[FEATURES])[:, 1]
        )
        if best is None or metrics["roc_auc"] > best[2]["roc_auc"]:
            best = (name, pipe, metrics)
    name, candidate, candidate_metrics = best
    promoted = candidate_metrics["roc_auc"] > champion_metrics["roc_auc"]

    mlflow.set_tracking_uri(train_module.TRACKING_URI)
    mlflow.set_experiment(train_module.EXPERIMENT)
    with mlflow.start_run(run_name="retrain-candidate"):
        mlflow.log_params({"model": name, "drift_intensity": intensity})
        mlflow.log_metrics(
            {
                "champion_roc_auc": champion_metrics["roc_auc"],
                "candidate_roc_auc": candidate_metrics["roc_auc"],
                "promoted": float(promoted),
            }
        )
        info = mlflow.sklearn.log_model(
            candidate, name="model", skops_trusted_types=train_module.TRUSTED_TYPES
        )
    if promoted:
        joblib.dump(candidate, train_module.MODEL_PATH)
        version = mlflow.register_model(info.model_uri, train_module.REGISTERED_MODEL)
        MlflowClient().set_registered_model_alias(
            train_module.REGISTERED_MODEL, "champion", version.version
        )
    return {
        "model": name,
        "promoted": promoted,
        "champion_roc_auc": round(champion_metrics["roc_auc"], 4),
        "candidate_roc_auc": round(candidate_metrics["roc_auc"], 4),
    }


@task(retries=1, retry_delay_seconds=5)
def refresh_threshold() -> float:
    """Recalcule le seuil métier du nouveau champion (reports/evaluation.json)."""
    evaluate_stage.main()
    report = json.loads(evaluate_stage.OUT_PATH.read_text(encoding="utf-8"))
    return report["threshold"]


@flow(name="churnguard-training", log_prints=True)
def training_flow() -> dict:
    """DAG d'entraînement : clean -> split -> train -> evaluate."""
    clean_path = clean_data()
    data_dir = split_data(clean_path)
    model_path = train_models(data_dir)
    return evaluate_model(model_path)


@flow(name="churnguard-monitoring", log_prints=True)
def monitoring_flow(intensity: float = 1.0, auto_retrain: bool = True) -> dict:
    """Mesure la dérive ; au-delà du seuil (30 % des variables), réentraîne."""
    logger = get_run_logger()
    report = measure_drift(intensity)
    logger.info("Variables en dérive : %.0f %%", 100 * report["drift_share"])
    result = {
        "drift_share": report["drift_share"],
        "alert": report["alert"],
        "retrained": False,
    }
    try:
        result["html_report"] = make_html_report(intensity)
    except Exception as error:  # noqa: BLE001  (le rapport ne bloque pas la boucle)
        logger.warning("Rapport Evidently indisponible : %s", error)
    if not report["alert"]:
        logger.info("Pas d'alerte : aucun réentraînement.")
        return result
    logger.warning("ALERTE : dérive au-dessus du seuil.")
    if auto_retrain:
        outcome = retrain_candidate(intensity)
        result.update(retrained=True, **outcome)
        if outcome["promoted"]:
            result["threshold"] = refresh_threshold()
            logger.info("Nouveau champion promu.")
        else:
            logger.info("Le champion actuel reste meilleur : pas de promotion.")
    return result


if __name__ == "__main__":
    monitoring_flow()
