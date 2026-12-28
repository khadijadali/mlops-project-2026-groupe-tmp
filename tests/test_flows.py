import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from prefect.testing.utilities import prefect_test_harness

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from churnguard.pipelines import flows


@pytest.fixture(autouse=True, scope="module")
def prefect_harness():
    with prefect_test_harness():
        yield


def make_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(10, 2, n) for c in NUMERIC_FEATURES})
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["E wallet", "Grocery", "other"], n)
    df[TARGET] = (df[NUMERIC_FEATURES[0]] + rng.normal(0, 1, n) > 10).astype(int)
    return df


def fake_drift(alert):
    return lambda intensity: {"drift_share": 0.5 if alert else 0.0, "alert": alert}


def test_no_retraining_without_alert(monkeypatch):
    monkeypatch.setattr(flows, "measure_drift", fake_drift(False))
    monkeypatch.setattr(flows, "make_html_report", lambda intensity: "report.html")

    def forbidden(intensity):
        raise AssertionError("réentraînement inattendu")

    monkeypatch.setattr(flows, "retrain_candidate", forbidden)
    result = flows.monitoring_flow(intensity=0.0)
    assert result["alert"] is False
    assert result["retrained"] is False


def test_alert_triggers_retraining_and_promotion(monkeypatch):
    monkeypatch.setattr(flows, "measure_drift", fake_drift(True))
    monkeypatch.setattr(flows, "make_html_report", lambda intensity: "report.html")
    monkeypatch.setattr(
        flows,
        "retrain_candidate",
        lambda intensity: {
            "model": "random_forest",
            "promoted": True,
            "champion_roc_auc": 0.7,
            "candidate_roc_auc": 0.8,
        },
    )
    monkeypatch.setattr(flows, "refresh_threshold", lambda: 0.4)
    result = flows.monitoring_flow(intensity=1.0)
    assert result["retrained"] is True
    assert result["promoted"] is True
    assert result["threshold"] == 0.4


def test_report_failure_does_not_block_the_flow(monkeypatch):
    monkeypatch.setattr(flows, "measure_drift", fake_drift(False))

    def broken(intensity):
        raise RuntimeError("evidently indisponible")

    monkeypatch.setattr(flows, "make_html_report", broken)
    result = flows.monitoring_flow()
    assert "html_report" not in result


def test_retrain_candidate_compares_with_champion(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/processed").mkdir(parents=True)
    make_frame(seed=1).to_csv(tmp_path / "data/processed/train.csv", index=False)
    make_frame(seed=2).to_csv(tmp_path / "data/processed/val.csv", index=False)
    params = {"train": {"seed": 0, "logreg_C": 1.0, "rf_n_estimators": 20}}
    params["train"]["rf_max_depth"] = 4
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")

    train = pd.read_csv("data/processed/train.csv")
    champion = flows.train_module.build_pipeline(
        flows.train_module.get_models(params["train"])["logistic_regression"]
    ).fit(train[flows.FEATURES], train[TARGET])
    (tmp_path / "models").mkdir()
    joblib.dump(champion, "models/model.joblib")

    monkeypatch.setattr(
        flows.train_module, "MODEL_PATH", tmp_path / "models/model.joblib"
    )
    monkeypatch.setattr(
        flows.train_module,
        "TRACKING_URI",
        f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
    )
    result = flows.retrain_candidate.fn(intensity=1.0)
    assert set(result) == {"model", "promoted", "champion_roc_auc", "candidate_roc_auc"}
    assert isinstance(result["promoted"], bool)
