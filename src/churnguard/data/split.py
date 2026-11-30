"""Découpage stratifié en train / validation / test."""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from churnguard.config import ID_COLUMN, TARGET

IN_PATH = Path("data/processed/clean.csv")
OUT_DIR = Path("data/processed")


def split_data(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    df = df.drop(columns=[ID_COLUMN])
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val[TARGET], random_state=seed
    )
    return train, val, test


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["split"]
    train, val, test = split_data(
        pd.read_csv(IN_PATH), params["val_size"], params["test_size"], params["seed"]
    )
    for name, part in {"train": train, "val": val, "test": test}.items():
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} lignes, churn = {part[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
