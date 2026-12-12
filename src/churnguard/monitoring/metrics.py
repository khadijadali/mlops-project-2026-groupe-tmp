"""Export des métriques de dérive au format OpenMetrics (Prometheus)."""

from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge
from prometheus_client.openmetrics.exposition import generate_latest


def build_registry(report: dict) -> CollectorRegistry:
    registry = CollectorRegistry()
    share = Gauge(
        "churnguard_drift_share",
        "Part des variables en dérive",
        registry=registry,
    )
    retrain = Gauge(
        "churnguard_retrain_recommended",
        "1 si le réentraînement est recommandé",
        registry=registry,
    )
    psi = Gauge(
        "churnguard_feature_psi",
        "PSI par variable",
        ["feature"],
        registry=registry,
    )
    psi_values = report.get("psi") or {
        name: info["psi"] for name, info in report.get("features", {}).items()
    }
    share.set(report.get("drift_share", 0.0))
    retrain.set(1 if report.get("retrain", report.get("alert", False)) else 0)
    for name, value in psi_values.items():
        psi.labels(feature=name).set(value)
    return registry


def write_metrics(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(generate_latest(build_registry(report)))
