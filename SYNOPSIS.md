# FICHE DE CADRAGE : SYNOPSIS DU PROJET MLOPS (SESSION 2026–2027)

---

## 1. Informations Générales & Équipe

* **Titre du Projet :** ChurnGuard — Plateforme MLOps de prédiction de l'attrition client e-commerce
* **Taille du groupe :** 2 étudiantes (binôme)
* **Membres de l'équipe :**
  1. **Étudiant 1 (Lead Data & DVC) :** Dali Khadija — Email : `khadijadaly919@gmail.com`
  2. **Étudiant 2 (Lead Modeling & MLflow) :** Gassmi Eya — Email : `eyaguessmi99@gmail.com`
* **Lien vers le Dépôt GitHub :** `https://github.com/khadijadali/mlops-project-2026-groupe-tmp`

---

## 2. Problématique Métier & Cas d'Usage

* **Contexte Business :** Une plateforme e-commerce B2C perd des clients qui cessent d'acheter sans prévenir. Fidéliser un client coûte nettement moins cher qu'en acquérir un nouveau : l'enjeu est d'identifier à l'avance les clients à risque pour concentrer le budget de rétention sur eux.
* **Décision assistée ou automatisée :** L'API attribue à chaque client une probabilité de résiliation. Au-dessus d'un seuil de décision, le client est transmis à l'équipe marketing pour une offre de fidélisation (coupon, cashback, relance personnalisée). Le seuil est choisi pour maximiser le gain net de la campagne (coût de contact vs valeur d'un client conservé).
* **Objectif métier quantifié (KPI) :** Identifier au moins 70 % des clients qui vont réellement résilier (recall) tout en gardant une précision suffisante pour que le gain net de la campagne reste positif. Cibles à recalibrer après la baseline.

---

## 3. Formulation Machine Learning & Choix du Dataset

* **Type de problème ML :** Classification binaire déséquilibrée.
* **Variable Cible (`Target`) :** `Churn` — vaut 1 si le client a résilié (a quitté la plateforme), 0 s'il est resté. Répartition réelle : 4 682 clients restés (0) et 948 partis (1), soit 16,8 % de churn.
* **Source du Dataset :** E-Commerce Customer Churn (Kaggle), sujet 3 du Guide du Projet — `https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction`
* **Volume et dimensions :** 5 630 lignes, 20 colonnes (feuille `E Comm` d'un fichier Excel ; la feuille `Data Dict` décrit les variables). Colonne `CustomerID` exclue des features. Valeurs manquantes (251 à 307 par colonne, soit environ 4,5 à 5,5 %) sur 7 variables numériques (`Tenure`, `WarehouseToHome`, `HourSpendOnApp`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`), imputées dans le pipeline.
* **Variables prédictives clés :**
  * *Variables numériques (11) :* `Tenure`, `WarehouseToHome`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `SatisfactionScore`, `NumberOfAddress`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, `CashbackAmount`.
  * *Variables catégorielles (7) :* `PreferredLoginDevice`, `PreferredPaymentMode`, `Gender`, `PreferedOrderCat`, `MaritalStatus` (textuelles), plus `CityTier` et `Complain` (codées en entiers mais catégorielles).
* **Métriques ML cibles :** ROC-AUC ≥ 0.85, AUC-PR et recall ≥ 0.70 au seuil métier, F1-Score suivi, latence d'inférence < 150 ms. Split stratifié train / validation / test (classe positive minoritaire).
* **Limites connues :** dataset statique sans colonne de date : la dérive est simulée (section 5). Les valeurs manquantes sont imputées sur le jeu d'entraînement uniquement pour éviter toute fuite.

---

## 4. Architecture MLOps Prévisionnelle

| Composant MLOps | Outil & Configuration retenue |
|---|---|
| **Structure & qualité** | Architecture modulaire `src/`, Poetry, pre-commit (Ruff, Black, flake8) |
| **Versioning Données** | DVC avec remote storage (Google Drive ou DagsHub) ; étapes `dvc.yaml` : ingestion → nettoyage → split → features |
| **Tracking & Registry** | MLflow Tracking Server local (`http://127.0.0.1:5000`) & Model Registry (régression logistique, Random Forest, LightGBM ; promotion du meilleur modèle en `Production`) |
| **Microservice Inférence** | API REST FastAPI (`/predict`, `/health`, `/metrics`) avec documentation Swagger automatique |
| **Validation des données** | Schémas Pydantic stricts pour les payloads d'entrée (bornes sur ancienneté, cashback, score de satisfaction, énumérations pour les catégorielles) |
| **Packaging & Isolation** | Image Docker multi-stage non-root & `docker-compose.yml` (API, MLflow, Prometheus) |
| **Intégration Continue (CI)** | GitHub Actions : linting (`flake8`, `black`, Ruff) + Pytest (tests unitaires, tests d'intégration de l'API) |
| **Rapports CML** | Publication automatique des courbes et métriques en commentaire de PR |
| **Orchestration** | Prefect 3.x (tasks atomiques, flow d'entraînement, work pool) |
| **Déploiement Continu** | Stratégie Zero-Downtime **Blue/Green** (deux services API derrière un reverse proxy Nginx, bascule après validation du modèle candidat) |
| **Surveillance de Dérive** | Evidently AI + tests statistiques Kolmogorov-Smirnov (numériques), χ² (catégorielles) et calcul formel du PSI |
| **Export Métriques** | Format OpenMetrics Prometheus (`/metrics`) |
| **Boucle de Rétroaction** | Déclenchement automatique du réentraînement si `drift_share >= 0.30` |

---

## 5. Scénario de Dérive de Données (Data Drift) Simulé

* **Quelles variables vont dériver en production ?** Scénario « modification tarifaire et campagne concurrente » : hausse anormale du montant de commande (`OrderAmountHikeFromlastYear`) et du cashback, augmentation des jours depuis la dernière commande, baisse de l'ancienneté moyenne (afflux de nouveaux clients), et bascule de la répartition des modes de paiement et des catégories de commande préférées (refonte du catalogue).
* **Méthode d'injection de la dérive :** Module `DriftSimulator` appliquant un décalage gaussien (moyenne et écart-type) sur les variables numériques et une permutation des fréquences de modalités sur les variables catégorielles, avec une intensité paramétrable. Le jeu de référence (baseline) est le jeu d'entraînement ; le flux de production est le jeu de test transformé par le simulateur. Une variante par sous-population (par exemple un niveau de ville sur-représenté) servira de scénario complémentaire.
* **Seuil d'alerte :** PSI ≥ 0.20 sur une feature clé, ou proportion de variables en dérive (`drift_share`) ≥ 30 %.
* **Comportement autonome du système :** Émission d'une alerte via les métriques Prometheus, puis appel automatique du flow Prefect de réentraînement ; le nouveau modèle est évalué, enregistré dans le Model Registry MLflow et déployé en Blue/Green s'il dépasse le modèle en production.

---

## 6. Planning Prévisionnel & Validation Enseignant

* [ ] **Jalon 1 (S2) :** Dépôt initialisé, Synopsis validé, Dataset importé sous DVC
* [ ] **Jalon 2 (S4) :** Pipeline DVC + MLflow fonctionnels, 1ers tests Pytest
* [ ] **Jalon 3 (S5) :** API FastAPI opérationnelle, Dockerfile validé, Workflow CI actif
* [ ] **Jalon 4 (S6) :** Flow Prefect orchestré, Détection de drift & Prometheus
* [ ] **Jalon Final (S8) :** Tag `v1.0-release`, Rapport PDF et Soutenance

> **Avis de l'Enseignant :** `[  ] VALIDÉ  /  [  ] À REVOIR`  
> **Commentaires :**
