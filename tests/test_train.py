import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnguard.models.train import FEATURES, build_pipeline


def make_data(n=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC_FEATURES})
    df.loc[:10, "Tenure"] = np.nan
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n)
    return df[FEATURES], rng.integers(0, 2, n)


def test_pipeline_handles_missing_values():
    X, y = make_data()
    pipe = build_pipeline(LogisticRegression(max_iter=200)).fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_pipeline_handles_unseen_category():
    X, y = make_data()
    pipe = build_pipeline(LogisticRegression(max_iter=200)).fit(X, y)
    X_new = X.head(3).copy()
    X_new.loc[X_new.index[0], "Gender"] = "inconnu"
    assert len(pipe.predict_proba(X_new)) == 3
