import pytest
from fastapi.testclient import TestClient

from churnguard.api import main as api_main
from churnguard.api.main import MODEL_PATH, app

SAMPLE = {
    "Tenure": 4,
    "PreferredLoginDevice": "Mobile Phone",
    "CityTier": 3,
    "WarehouseToHome": 15,
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Female",
    "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 4,
    "PreferedOrderCat": "Laptop & Accessory",
    "SatisfactionScore": 2,
    "MaritalStatus": "Single",
    "NumberOfAddress": 9,
    "Complain": 1,
    "OrderAmountHikeFromlastYear": 15,
    "CouponUsed": 1,
    "OrderCount": 2,
    "DaySinceLastOrder": 3,
    "CashbackAmount": 120,
}


def test_rejects_unknown_category():
    client = TestClient(app)
    payload = {**SAMPLE, "Gender": "Autre"}
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_out_of_range_value():
    client = TestClient(app)
    payload = {**SAMPLE, "SatisfactionScore": 9}
    assert client.post("/predict", json=payload).status_code == 422


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle non disponible")
def test_predict_returns_probability():
    with TestClient(app) as client:
        response = client.post("/predict", json=SAMPLE)
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["churn_probability"] <= 1
        assert isinstance(body["churn"], bool)


def test_predict_returns_503_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "MODEL_PATH", tmp_path / "absent.joblib")
    monkeypatch.setattr(api_main, "EVALUATION_PATH", tmp_path / "absent.json")
    with TestClient(app) as client:
        assert client.post("/predict", json=SAMPLE).status_code == 503


def test_predict_batch_rejects_empty_list():
    client = TestClient(app)
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle non disponible")
def test_predict_batch_returns_one_result_per_customer():

    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"customers": [SAMPLE, SAMPLE]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
