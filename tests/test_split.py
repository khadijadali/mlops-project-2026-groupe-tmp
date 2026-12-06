import numpy as np
import pandas as pd

from churnguard.data.split import split_data


def make_df(n=1000):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "CustomerID": range(n),
            "Churn": (rng.random(n) < 0.17).astype(int),
            "Tenure": rng.integers(0, 60, n),
        }
    )


def test_split_sizes_and_no_overlap():
    df = make_df()
    train, val, test = split_data(df, 0.15, 0.15, 42)
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(len(test) - 150) <= 1
    assert abs(len(val) - 150) <= 1
    assert not set(train.index) & set(test.index)
    assert not set(train.index) & set(val.index)
    assert not set(val.index) & set(test.index)


def test_split_is_stratified_and_drops_id():
    df = make_df()
    train, val, test = split_data(df, 0.15, 0.15, 42)
    rate = df["Churn"].mean()
    for part in (train, val, test):
        assert abs(part["Churn"].mean() - rate) < 0.02
        assert "CustomerID" not in part.columns
