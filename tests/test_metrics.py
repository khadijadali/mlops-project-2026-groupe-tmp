import json

from fastapi.testclient import TestClient

from churnguard.api import main as api_main
from churnguard.api.main import app


def test_metrics_endpoint_exposes_prometheus_format():
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert "churnguard_predictions_total" in response.text


def test_metrics_reads_drift_report(monkeypatch, tmp_path):
    report = {"psi": {"Tenure": 0.31}, "drift_share": 0.5, "retrain": True}
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(api_main, "DRIFT_PATH", path)
    with TestClient(app) as client:
        text = client.get("/metrics").text
    assert "churnguard_drift_share 0.5" in text
    assert "churnguard_retrain_recommended 1.0" in text
    assert 'churnguard_feature_psi{feature="Tenure"} 0.31' in text
