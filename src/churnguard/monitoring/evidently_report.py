"""Rapport HTML Evidently pour le Data Drift et le suivi du Concept Drift."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from churnguard.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)
from churnguard.models.evaluate import FEATURES, MODEL_PATH
from churnguard.monitoring.concept_drift import (
    evaluate_concept_drift,
    simulate_concept_drift,
)
from churnguard.monitoring.simulator import DriftSimulator

DATA_DIR = Path("data/processed")
HTML_PATH = Path("reports/drift_report.html")
CONCEPT_REPORT_PATH = Path("reports/concept_drift_report.json")

# La cible est ajoutée aux colonnes catégorielles pour surveiller
# l'évolution de la distribution de Churn.
REPORT_FEATURES = FEATURES + [TARGET]


def build_dataset(df: pd.DataFrame):
    """Construit un Dataset Evidently avec les colonnes disponibles."""

    available_features = [column for column in REPORT_FEATURES if column in df.columns]

    missing_features = [column for column in FEATURES if column not in df.columns]

    if missing_features:
        raise ValueError(f"Variables explicatives manquantes : {missing_features}")

    dataset = df[available_features].copy()

    definition = DataDefinition(
        numerical_columns=[
            column for column in NUMERIC_FEATURES if column in dataset.columns
        ],
        categorical_columns=[
            column for column in CATEGORICAL_FEATURES if column in dataset.columns
        ],
    )

    return Dataset.from_pandas(
        dataset,
        data_definition=definition,
    )


def generate(
    intensity: float = 1.0,
    seed: int = 42,
    path: Path = HTML_PATH,
    concept_intensity: float = 0.0,
) -> Path:
    """Génère le rapport Evidently et le rapport de Concept Drift."""

    if not 0 <= concept_intensity <= 1:
        raise ValueError("concept_intensity doit être comprise entre 0 et 1.")

    reference = pd.read_csv(DATA_DIR / "train.csv")
    production = pd.read_csv(DATA_DIR / "test.csv")

    # 1. Simulation du Data Drift sur les variables d'entrée.
    production = DriftSimulator(intensity, seed).apply(production)

    # 2. Chargement du modèle entraîné.

    # 2. Vérification de la disponibilité du modèle.
    model_path = Path(MODEL_PATH)
    concept_report = None

    if model_path.is_file():
        model = joblib.load(model_path)

        # 3. Évaluation du Concept Drift.
        concept_report = evaluate_concept_drift(
            model,
            production,
            intensity=concept_intensity,
            seed=seed,
        )
    elif concept_intensity > 0:
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}. "
            "Impossible de mesurer la dégradation des performances."
        )
    else:
        print("Modèle absent : génération du rapport Data Drift uniquement.")

    # 4. Simulation des labels pour le rapport Evidently.
    production_with_concept = simulate_concept_drift(
        production,
        intensity=concept_intensity,
        seed=seed,
    )

    # 5. Rapport Evidently.
    report = Report([DataDriftPreset()])

    snapshot = report.run(
        build_dataset(production_with_concept),
        build_dataset(reference),
    )

    # 6. Sauvegarde du rapport HTML.
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))

    # Sauvegarde du rapport Concept Drift si le modèle existe.
    if concept_report is not None:
        CONCEPT_REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        CONCEPT_REPORT_PATH.write_text(
            json.dumps(concept_report, indent=4),
            encoding="utf-8",
        )

        print(
            "\nConcept Drift détecté :",
            concept_report["concept_drift_detected"],
        )
        print(
            "Dégradation Recall :",
            concept_report["performance_degradation"]["recall"],
        )
        print(
            "Dégradation ROC-AUC :",
            concept_report["performance_degradation"]["roc_auc"],
        )

    print(f"\nRapport Evidently : {path}")

    if concept_report is not None:
        print(f"Rapport Concept Drift : {CONCEPT_REPORT_PATH}")

    return path

    # 3. Évaluation du Concept Drift.
    concept_report = evaluate_concept_drift(
        model,
        production,
        intensity=concept_intensity,
        seed=seed,
    )

    # 4. Simulation des nouveaux labels pour le rapport Evidently.
    production_with_concept = simulate_concept_drift(
        production,
        intensity=concept_intensity,
        seed=seed,
    )

    # 5. Rapport Evidently : variables d'entrée et distribution de Churn.
    report = Report([DataDriftPreset()])

    snapshot = report.run(
        build_dataset(production_with_concept),
        build_dataset(reference),
    )

    # 6. Sauvegarde des rapports.
    path.parent.mkdir(parents=True, exist_ok=True)

    snapshot.save_html(str(path))

    CONCEPT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONCEPT_REPORT_PATH.write_text(
        json.dumps(concept_report, indent=4),
        encoding="utf-8",
    )

    print("\n========== MONITORING ==========")
    print(f"Data Drift intensity : {intensity}")
    print(f"Concept Drift intensity : {concept_intensity}")
    print(
        "Concept Drift détecté :",
        concept_report["concept_drift_detected"],
    )
    print(
        "Dégradation Recall :",
        concept_report["performance_degradation"]["recall"],
    )
    print(
        "Dégradation ROC-AUC :",
        concept_report["performance_degradation"]["roc_auc"],
    )

    print(f"\nRapport Evidently : {path}")
    print(f"Rapport Concept Drift : {CONCEPT_REPORT_PATH}")

    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitoring Data Drift et Concept Drift."
    )

    parser.add_argument(
        "--intensity",
        type=float,
        default=1.0,
        help="Intensité du Data Drift entre 0 et 1.",
    )

    parser.add_argument(
        "--concept-intensity",
        type=float,
        default=0.0,
        help="Intensité du Concept Drift entre 0 et 1.",
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not 0 <= args.intensity <= 1:
        parser.error("--intensity doit être comprise entre 0 et 1.")

    if not 0 <= args.concept_intensity <= 1:
        parser.error("--concept-intensity doit être comprise entre 0 et 1.")

    generate(
        intensity=args.intensity,
        seed=args.seed,
        concept_intensity=args.concept_intensity,
    )


if __name__ == "__main__":
    main()
