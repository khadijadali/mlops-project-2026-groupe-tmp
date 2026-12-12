import numpy as np
import pandas as pd

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnguard.monitoring import evidently_report


def make_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(10, 2, n) for c in NUMERIC_FEATURES})
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    return df


def test_generate_writes_html_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    make_frame(seed=0).to_csv("data/processed/train.csv", index=False)
    make_frame(seed=1).to_csv("data/processed/test.csv", index=False)
    path = evidently_report.generate(1.0, path=tmp_path / "report.html")
    assert path.exists()
    assert path.stat().st_size > 1000
