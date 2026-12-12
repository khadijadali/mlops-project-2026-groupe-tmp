"""Mesure la dérive entre l’entraînement et un flux de production simulé."""

import argparse
import json
from pathlib import Path

import pandas as pd

from churnguard.monitoring.drift import compute_drift
from churnguard.monitoring.metrics import write_metrics
from churnguard.monitoring.simulator import DriftSimulator

DATA_DIR = Path("data/processed")
REPORT_PATH = Path("reports/drift_report.json")
METRICS_PATH = Path("reports/drift_metrics.prom")


def run(intensity: float, seed: int = 42) -> dict:
    reference = pd.read_csv(DATA_DIR / "train.csv")
    production = pd.read_csv(DATA_DIR / "test.csv")
    production = DriftSimulator(intensity, seed).apply(production)
    report = compute_drift(reference, production)
    report["intensity"] = intensity
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_metrics(report, METRICS_PATH)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intensity", type=float, default=1.0)
    args = parser.parse_args()
    report = run(args.intensity)
    print(f"Variables en dérive : {report['drift_share']:.0%}")
    print(f"Alerte : {report['alert']}")
    print(f"Variables : {report['drifted_features']}")


if __name__ == "__main__":
    main()
