# ChurnGuard

[![CI](https://github.com/khadijadali/mlops-project-2026-groupe-tmp/actions/workflows/ci.yml/badge.svg)](https://github.com/khadijadali/mlops-project-2026-groupe-tmp/actions/workflows/ci.yml)

Plateforme MLOps de bout en bout qui prédit quels clients d'une boutique en ligne vont partir, pour cibler les offres de fidélisation. Projet du module MLOps et industrialisation de l'IA (TEK-UP, 2026-2027).

## Le problème

Une boutique en ligne perd des clients sans prévenir, et retenir un client coûte moins cher que d'en acquérir un nouveau. Le modèle prédit la probabilité de départ de chaque client. Au-dessus d'un seuil choisi selon un coût métier, le client reçoit une offre de fidélisation.

- Données : *E-Commerce Customer Churn* (Kaggle), 5 630 clients au départ, 5 073 après suppression de 557 profils en double, 18 variables (11 numériques, 7 catégorielles).
- Cible : `Churn` (1 si le client a quitté la plateforme), environ 16,6 % de clients partis.

## Résultats

| Modèle | ROC-AUC (validation) | PR-AUC | F1 | Rappel |
| --- | --- | --- | --- | --- |
| Régression logistique | 0,869 | 0,668 | 0,558 | 0,778 |
| Random Forest (retenu) | 0,986 | 0,946 | 0,870 | 0,873 |

Sur le jeu de test, au seuil de décision 0,43 : ROC-AUC 0,988, rappel 0,952, précision 0,769. Le seuil maximise un gain net simulé (hypothèses de démonstration : 5 par contact, 100 par client, 30 % de rétention) : +2 820, contre -25 si l'on contacte tout le monde.

## Architecture

```mermaid
flowchart LR
    RAW[Données brutes] -->|DVC| CLEAN[clean]
    CLEAN --> SPLIT[split]
    SPLIT --> TRAIN[train]
    TRAIN --> EVAL[evaluate]
    TRAIN -->|MLflow| REG[(Model Registry)]
    TRAIN --> API[API FastAPI]
    EVAL --> API
    API -->|/predict /health /metrics| USER[Clients de l'API]
    API --> DRIFT[Dérive KS, chi2, PSI]
    DRIFT -->|Prometheus| MON[Supervision]
    DRIFT -->|seuil 30 %| RETRAIN[Réentraînement]
    CI[GitHub Actions] -.-> API
```

## Reproduire en 3 commandes

```powershell
git clone https://github.com/khadijadali/mlops-project-2026-groupe-tmp.git
cd mlops-project-2026-groupe-tmp
poetry install
poetry run dvc remote modify --local shared gdrive_client_secret '<secret fourni par l equipe>'
poetry run dvc pull
poetry run pytest
```

Le stockage DVC est un dossier Google Drive partagé. Le secret du client OAuth est communiqué en privé et n'est jamais committé. La première commande `dvc pull` ouvre le navigateur pour se connecter.

## Pipeline DVC

Quatre étapes dans `dvc.yaml` : `clean`, `split`, `train`, `evaluate`. Les paramètres sont dans `params.yaml`.

```powershell
poetry run dvc repro
poetry run dvc dag
```

Les essais et le modèle champion (`churnguard-churn`, alias `champion`) sont suivis avec MLflow :

```powershell
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API

Trois routes : `GET /health`, `POST /predict` (validation Pydantic stricte), `GET /metrics` (format Prometheus).

```powershell
poetry run uvicorn churnguard.api.main:app
```

## Docker

Image multi-stage, légère, exécutée par un utilisateur non-root, avec un contrôle de santé.

```powershell
docker compose up -d
curl.exe -s http://localhost:8000/health
curl.exe -s http://localhost:8000/metrics
docker compose down
```

## Surveillance de la dérive

Le PSI, le test de Kolmogorov-Smirnov (variables numériques) et le test du khi-deux (variables catégorielles) comparent l'entraînement à un flux de production simulé. Une variable dérive si son PSI dépasse 0,2 ; une alerte est levée quand 30 % des variables dérivent.

```powershell
poetry run python -m churnguard.monitoring.run_drift --intensity 1
poetry run python -m churnguard.monitoring.evidently_report --intensity 1
```

Le rapport HTML Evidently est écrit dans `reports/drift_report.html`, et les métriques sont exposées par l'API.

## Qualité et intégration continue

À chaque pull request, GitHub Actions lance flake8, Black, Ruff et Pytest avec une couverture minimale de 75 %.

```powershell
poetry run black --check src tests
poetry run flake8 src tests
poetry run ruff check src tests
poetry run pytest --cov=churnguard --cov-fail-under=75
```

## Structure du dépôt

- `src/churnguard/` : code (données, modèles, API, surveillance)
- `tests/` : tests Pytest
- `dvc.yaml`, `params.yaml` : pipeline reproductible
- `Dockerfile`, `docker-compose.yml` : conteneurisation
- `.github/workflows/` : intégration continue
- `reports/` : métriques d'évaluation et rapports de dérive

## État d'avancement

| Composant | État |
| --- | --- |
| DVC (pipeline et stockage partagé) | Fait |
| MLflow (suivi et registre) | Fait |
| API FastAPI et Docker | Fait |
| CI GitHub Actions | Fait |
| Dérive, rapport Evidently, métriques Prometheus | Fait |
| Orchestration Prefect et réentraînement automatique | En cours |
| Rapport CML sur les pull requests | En cours |
| Déploiement Blue/Green | À faire |

## Équipe

Khadija Dali et Eya Gassmi, module MLOps et industrialisation de l'IA.