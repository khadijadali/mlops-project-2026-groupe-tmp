"""Tests des étapes du pipeline sur des données synthétiques."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from churnguard.data import clean as clean_module
from churnguard.data import split as split_module
from churnguard.models import evaluate as evaluate_module
from churnguard.models.train import FEATURES, build_pipeline, get_models
from churnguard.models.train import evaluate as train_evaluate


def make_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC_FEATURES})
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    noise = rng.normal(scale=0.5, size=n)
    df[TARGET] = (df[NUMERIC_FEATURES[0]] + noise > 0.5).astype(int)
    return df


def test_clean_main_merges_categories_and_drops_duplicates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4],
            "Churn": [0, 0, 1, 0],
            "Tenure": [5, 5, 7, 9],
            "PreferredLoginDevice": ["Phone", "Phone", "Computer", "Mobile Phone"],
            "PreferredPaymentMode": ["CC", "CC", "COD", "UPI"],
            "PreferedOrderCat": ["Mobile", "Mobile", "Fashion", "Grocery"],
        }
    )
    (tmp_path / "data" / "raw").mkdir(parents=True)
    with pd.ExcelWriter("data/raw/ecommerce_churn.xlsx") as writer:
        raw.to_excel(writer, sheet_name="E Comm", index=False)
    clean_module.main()
    out = pd.read_csv("data/processed/clean.csv")
    assert len(out) == 3
    assert "Phone" not in set(out["PreferredLoginDevice"])


def test_split_main_writes_three_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    df = make_frame(400, 3)
    df.insert(0, "CustomerID", range(400))
    df.to_csv("data/processed/clean.csv", index=False)
    params = {"split": {"val_size": 0.15, "test_size": 0.15, "seed": 42}}
    Path("params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    split_module.main()
    for name in ("train", "val", "test"):
        assert Path(f"data/processed/{name}.csv").exists()


def test_train_helpers():
    params = {"logreg_C": 1.0, "rf_n_estimators": 10, "rf_max_depth": 3, "seed": 0}
    assert set(get_models(params)) == {"logistic_regression", "random_forest"}
    metrics = train_evaluate(pd.Series([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.6]))
    assert metrics["roc_auc"] == 1.0


def test_evaluate_main_writes_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train = make_frame(300, 0)
    model = LogisticRegression(max_iter=500)
    pipe = build_pipeline(model).fit(train[FEATURES], train[TARGET])
    (tmp_path / "models").mkdir()
    joblib.dump(pipe, "models/model.joblib")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    make_frame(200, 1).to_csv("data/processed/val.csv", index=False)
    make_frame(200, 2).to_csv("data/processed/test.csv", index=False)
    costs = {"contact_cost": 5, "customer_value": 100, "save_rate": 0.3}
    Path("params.yaml").write_text(
        yaml.safe_dump({"business": costs}), encoding="utf-8"
    )
    evaluate_module.main()
    report = json.loads(Path("reports/evaluation.json").read_text(encoding="utf-8"))
    assert 0.05 <= report["threshold"] <= 0.95
    assert "test_metrics_at_threshold" in report
