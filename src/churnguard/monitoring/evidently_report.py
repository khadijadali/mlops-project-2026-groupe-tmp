"""Rapport HTML de dérive avec Evidently AI."""

import argparse
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from churnguard.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from churnguard.monitoring.simulator import DriftSimulator

DATA_DIR = Path("data/processed")
HTML_PATH = Path("reports/drift_report.html")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_dataset(df: pd.DataFrame) -> Dataset:
    definition = DataDefinition(
        numerical_columns=NUMERIC_FEATURES,
        categorical_columns=CATEGORICAL_FEATURES,
    )
    return Dataset.from_pandas(df[FEATURES], data_definition=definition)


def generate(intensity: float = 1.0, seed: int = 42, path: Path = HTML_PATH) -> Path:
    reference = pd.read_csv(DATA_DIR / "train.csv")
    production = pd.read_csv(DATA_DIR / "test.csv")
    production = DriftSimulator(intensity, seed).apply(production)
    report = Report([DataDriftPreset()])
    snapshot = report.run(build_dataset(production), build_dataset(reference))
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intensity", type=float, default=1.0)
    args = parser.parse_args()
    print(f"Rapport écrit dans {generate(args.intensity)}")


if __name__ == "__main__":
    main()
