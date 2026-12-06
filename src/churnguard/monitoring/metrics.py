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
    alert = Gauge(
        "churnguard_drift_alert",
        "1 si la dérive dépasse le seuil critique",
        registry=registry,
    )
    psi = Gauge(
        "churnguard_feature_psi",
        "PSI par variable",
        ["feature"],
        registry=registry,
    )
    share.set(report["drift_share"])
    alert.set(1 if report["alert"] else 0)
    for name, info in report["features"].items():
        psi.labels(feature=name).set(info["psi"])
    return registry


def write_metrics(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(generate_latest(build_registry(report)))
