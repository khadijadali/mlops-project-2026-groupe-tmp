import numpy as np
import pandas as pd
import pytest

from churnguard.monitoring import concept_drift


@pytest.fixture
def sample_data():
    """Crée un dataset synthétique pour tester le Concept Drift."""
    n = 100

    return pd.DataFrame(
        {
            "Tenure": np.arange(1, n + 1),
            "CashbackAmount": np.arange(n, 0, -1),
            "Churn": [0] * 50 + [1] * 50,
        }
    )


def test_no_concept_drift(sample_data):
    """Une intensité nulle ne doit modifier aucune donnée."""
    result = concept_drift.simulate_concept_drift(
        sample_data,
        intensity=0,
    )

    pd.testing.assert_frame_equal(result, sample_data)


def test_concept_drift_changes_target(sample_data):
    """Une dérive doit modifier certains labels."""
    result = concept_drift.simulate_concept_drift(
        sample_data,
        intensity=1,
        seed=42,
    )

    assert (result["Churn"] != sample_data["Churn"]).sum() > 0


def test_features_remain_unchanged(sample_data):
    """Les variables explicatives doivent rester identiques."""
    result = concept_drift.simulate_concept_drift(
        sample_data,
        intensity=1,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        result[["Tenure", "CashbackAmount"]],
        sample_data[["Tenure", "CashbackAmount"]],
    )


def test_reproducibility(sample_data):
    """La même graine doit produire les mêmes résultats."""
    result1 = concept_drift.simulate_concept_drift(
        sample_data,
        intensity=0.5,
        seed=42,
    )

    result2 = concept_drift.simulate_concept_drift(
        sample_data,
        intensity=0.5,
        seed=42,
    )

    pd.testing.assert_frame_equal(result1, result2)


@pytest.mark.parametrize("intensity", [-0.1, 1.1, 2])
def test_invalid_intensity(sample_data, intensity):
    """Une intensité hors de [0, 1] doit provoquer une erreur."""
    with pytest.raises(ValueError):
        concept_drift.simulate_concept_drift(
            sample_data,
            intensity=intensity,
        )


def test_missing_target():
    """La cible Churn est obligatoire."""
    df = pd.DataFrame(
        {
            "Tenure": [1, 2, 3],
            "CashbackAmount": [100, 200, 300],
        }
    )

    with pytest.raises(ValueError):
        concept_drift.simulate_concept_drift(df, intensity=0.5)


def test_evaluation_metrics(sample_data, monkeypatch):
    """Vérifie la comparaison des performances avant/après dérive."""

    class DummyModel:
        def predict_proba(self, X):
            probabilities = X["Tenure"].to_numpy() / 101

            return np.column_stack(
                [
                    1 - probabilities,
                    probabilities,
                ]
            )

    monkeypatch.setattr(
        concept_drift,
        "FEATURES",
        ["Tenure", "CashbackAmount"],
    )

    report = concept_drift.evaluate_concept_drift(
        DummyModel(),
        sample_data,
        intensity=1,
        seed=42,
    )

    assert "baseline_metrics" in report
    assert "drift_metrics" in report
    assert "performance_degradation" in report

    assert report["changed_labels"] > 0
    assert report["concept_drift_detected"] is True
