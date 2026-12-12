import json
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnguard.monitoring import run_drift
from churnguard.monitoring.drift import (
    compute_drift,
    psi_categorical,
    psi_numeric,
)
from churnguard.monitoring.simulator import DriftSimulator


def make_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(10, 2, n) for c in NUMERIC_FEATURES})
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    return df


def test_psi_is_small_without_shift():
    rng = np.random.default_rng(1)
    assert psi_numeric(rng.normal(size=5000), rng.normal(size=5000)) < 0.05


def test_psi_detects_numeric_shift():
    rng = np.random.default_rng(2)
    shifted = rng.normal(1, 1, 5000)
    assert psi_numeric(rng.normal(size=5000), shifted) > 0.2


def test_psi_detects_categorical_shift():
    ref = ["a"] * 500 + ["b"] * 500
    cur = ["a"] * 900 + ["b"] * 100
    assert psi_categorical(ref, cur) > 0.2


def test_no_alert_without_drift():
    report = compute_drift(make_frame(seed=0), make_frame(seed=1))
    assert report["alert"] is False
    assert report["drift_share"] < 0.1


def test_simulator_triggers_alert():
    production = DriftSimulator(intensity=1.0, seed=0).apply(make_frame(seed=1))
    report = compute_drift(make_frame(seed=0), production)
    assert report["alert"] is True
    assert "CashbackAmount" in report["drifted_features"]


def test_run_writes_report_and_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    make_frame(seed=0).to_csv("data/processed/train.csv", index=False)
    make_frame(seed=1).to_csv("data/processed/test.csv", index=False)
    report = run_drift.run(intensity=1.0)
    assert report["alert"] is True
    saved = Path("reports/drift_report.json").read_text(encoding="utf-8")
    assert json.loads(saved)["intensity"] == 1.0
    prom = Path("reports/drift_metrics.prom").read_text(encoding="utf-8")
    assert "churnguard_drift_share" in prom
