"""Simulation et mesure du Concept Drift pour ChurnGuard.

Le Concept Drift modifie la relation entre les caractéristiques des clients
et la variable cible Churn, sans modifier les variables d'entrée.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from churnguard.config import TARGET
from churnguard.models.evaluate import FEATURES

DATA_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/model.joblib")
REPORT_PATH = Path("reports/concept_drift_report.json")


def simulate_concept_drift(
    df: pd.DataFrame,
    intensity: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Simule un changement de comportement dans un segment de clients.

    Les clients ayant une ancienneté faible et un cashback élevé
    deviennent plus susceptibles de quitter la plateforme.

    Les variables explicatives restent inchangées.
    """
    if not 0 <= intensity <= 1:
        raise ValueError("L'intensité doit être comprise entre 0 et 1.")

    result = df.copy()

    # Aucune modification si l'intensité est nulle.
    if intensity == 0:
        return result

    # Vérification de la cible uniquement si une simulation est demandée.
    if TARGET not in result.columns:
        raise ValueError(f"Colonne cible manquante : {TARGET}")

    required_columns = ["Tenure", "CashbackAmount"]

    missing_columns = [
        column for column in required_columns if column not in result.columns
    ]

    if missing_columns:
        raise ValueError(f"Colonnes manquantes pour la simulation : {missing_columns}")

    rng = np.random.default_rng(seed)

    tenure_median = result["Tenure"].median()
    cashback_median = result["CashbackAmount"].median()

    segment = (result["Tenure"] <= tenure_median) & (
        result["CashbackAmount"] >= cashback_median
    )

    eligible = result.index[segment & (result[TARGET] == 0)].to_numpy()

    change_rate = 0.8 * intensity
    n_changes = int(len(eligible) * change_rate)

    if n_changes > 0:
        selected = rng.choice(
            eligible,
            size=n_changes,
            replace=False,
        )
        result.loc[selected, TARGET] = 1

    return result


def calculate_metrics(y_true, probabilities, threshold: float = 0.5):
    """Calcule les métriques de classification."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def evaluate_concept_drift(
    model,
    reference: pd.DataFrame,
    intensity: float = 1.0,
    seed: int = 42,
) -> dict:
    """Compare les performances avant et après le Concept Drift."""

    drifted = simulate_concept_drift(
        reference,
        intensity=intensity,
        seed=seed,
    )

    # Les caractéristiques d'entrée ne changent pas.
    X = reference[FEATURES]

    # Le modèle conserve ses prédictions initiales.
    probabilities = model.predict_proba(X)[:, 1]

    # Évaluation avant dérive.
    baseline_metrics = calculate_metrics(
        reference[TARGET],
        probabilities,
    )

    # Évaluation après modification de la relation X -> Churn.
    drift_metrics = calculate_metrics(
        drifted[TARGET],
        probabilities,
    )

    # Calcul de la variation des performances.
    degradation = {
        metric: round(
            baseline_metrics[metric] - drift_metrics[metric],
            4,
        )
        for metric in baseline_metrics
    }

    report = {
        "drift_type": "Concept Drift",
        "intensity": intensity,
        "baseline_churn_rate": round(float(reference[TARGET].mean()), 4),
        "drifted_churn_rate": round(float(drifted[TARGET].mean()), 4),
        "changed_labels": int((reference[TARGET] != drifted[TARGET]).sum()),
        "baseline_metrics": baseline_metrics,
        "drift_metrics": drift_metrics,
        "performance_degradation": degradation,
        "concept_drift_detected": bool(
            degradation["recall"] > 0.01 or degradation["roc_auc"] > 0.01
        ),
    }

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Simulation et détection du Concept Drift."
    )
    parser.add_argument(
        "--intensity",
        type=float,
        default=1.0,
        help="Intensité du Concept Drift entre 0 et 1.",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not 0 <= args.intensity <= 1:
        parser.error("--intensity doit être comprise entre 0 et 1.")

    # Chargement des données et du modèle entraîné.
    test = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    # Évaluation du Concept Drift.
    report = evaluate_concept_drift(
        model,
        test,
        intensity=args.intensity,
        seed=args.seed,
    )

    # Sauvegarde du rapport.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n========== CONCEPT DRIFT ==========")
    print(f"Intensité : {args.intensity}")
    print(f"Churn initial : {report['baseline_churn_rate']:.2%}")
    print(f"Churn après dérive : {report['drifted_churn_rate']:.2%}")
    print(f"Labels modifiés : {report['changed_labels']}")

    print("\n--- Performances initiales ---")
    print(json.dumps(report["baseline_metrics"], indent=4))

    print("\n--- Performances après dérive ---")
    print(json.dumps(report["drift_metrics"], indent=4))

    print("\n--- Dégradation des performances ---")
    print(json.dumps(report["performance_degradation"], indent=4))

    print(
        "\nConcept Drift détecté :",
        report["concept_drift_detected"],
    )

    print(f"\nRapport sauvegardé : {REPORT_PATH}")


if __name__ == "__main__":
    main()
