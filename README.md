# Atelier 3 — Pipeline Machine Learning avec Prefect

Ce projet transforme un notebook de classification des profils professionnels
en pipeline MLOps orchestré avec Prefect.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Exécution

```powershell
# Contrôles Black, Pylint, Bandit et Pytest
python pipeline_prefect.py --flow code

# Préparation, entraînement et sauvegarde du modèle
python pipeline_prefect.py --flow train

# Chargement et évaluation du modèle sauvegardé
python pipeline_prefect.py --flow evaluate

# Pipeline complet
python pipeline_prefect.py --flow all

# Démarrer l'API FastAPI avec Prefect
python pipeline_prefect.py --flow api
```

## Atelier 4 — API FastAPI

Le service est défini dans [app.py](app.py). Il charge le modèle sauvegardé
`artifacts/occupation_model.joblib` et expose :

- `GET /health` : état de l'API et du modèle ;
- `POST /predict` : prédiction d'une famille professionnelle ;
- `GET /docs` : documentation Swagger interactive.

Pour démarrer directement l'API pendant le développement :

```powershell
python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Exemple de requête :

```powershell
$body = @{
  age = 39; workclass = "State-gov"; fnlwgt = 77516; education = "Bachelors"
  "education-num" = 13; "marital-status" = "Never-married"
  relationship = "Not-in-family"; race = "White"; sex = "Male"
  "capital-gain" = 2174; "capital-loss" = 0; "hours-per-week" = 40
  "native-country" = "United-States"; income = "<=50K"
} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

## Atelier 6 — Conteneurisation Docker

L'image contient l'API FastAPI et l'artefact du modèle
`artifacts/occupation_model.joblib`. Seules les dépendances nécessaires à
l'inférence sont installées depuis `requirements-docker.txt`.

Construire puis démarrer l'image localement :

```powershell
docker build -t occupation-api:latest .
docker run --rm -p 8000:8000 occupation-api:latest
```

Ouvrir <http://localhost:8000/docs> pour tester `POST /predict` et
<http://localhost:8000/health> pour vérifier le chargement du modèle.

Pour publier sur Docker Hub, remplacer `votre_utilisateur` et `votre_classe`
par les valeurs du compte et de la classe, puis se connecter et taguer l'image :

```powershell
docker login
docker tag occupation-api:latest votre_utilisateur/bechir_votre_classe_mlops:latest
docker push votre_utilisateur/bechir_votre_classe_mlops:latest
```

Prefect fournit également les flows `docker-build`, `docker-run` et
`docker-push`. Pour les utiliser, configurer d'abord le nom Docker Hub :

```powershell
$env:DOCKER_IMAGE = "votre_utilisateur/bechir_votre_classe_mlops:latest"
python pipeline_prefect.py --flow docker-build
python pipeline_prefect.py --flow docker-push
python pipeline_prefect.py --flow docker-run
```

Le flow `docker-cd` exécute ces trois étapes à la suite. Il nécessite une
session Docker Hub ouverte avec `docker login`.

## Excellence — interface web et MLflow en conteneurs

L'interface Streamlit appelle l'image FastAPI déjà construite. Le conteneur
trainer enregistre les métriques et les modèles dans MLflow, dont la base et
les artefacts sont conservés dans des volumes Docker.

Depuis la racine du projet, démarrer d'abord MLflow, puis entraîner et
enregistrer les deux modèles dans le serveur conteneurisé :

```powershell
docker compose up -d mlflow
docker compose --profile training build trainer
docker compose --profile training run --no-deps --rm trainer
```

Démarrer ensuite l'API et son interface web :

```powershell
docker compose up -d api ui
```

Ouvrir les interfaces :

- <http://127.0.0.1:8501> : formulaire ergonomique de prédiction ;
- <http://127.0.0.1:8000/docs> : documentation et test FastAPI ;
- <http://127.0.0.1:8000/health> : vérification du modèle chargé depuis MLflow ;
- <http://127.0.0.1:5001> : interface du serveur MLflow conteneurisé.

Dans MLflow, sélectionner **Model training**, l'expérience
`Adult_Census_Classification`, puis **Runs** pour voir les métriques et
artefacts XGBoost et Random Forest. Les volumes `mlflow-database` et
`mlflow-artifacts` conservent les résultats après l'arrêt des conteneurs.

Arrêter les services sans supprimer les données MLflow :

```powershell
docker compose down
```

## Interface Prefect

Dans un premier terminal :

```powershell
$env:PREFECT_HOME="$PWD\prefect_home"
prefect server start
```

L'interface est alors disponible sur <http://127.0.0.1:4200>.

Dans un deuxième terminal :

```powershell
$env:PREFECT_HOME="$PWD\prefect_home"
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python pipeline_prefect.py --flow all
```

## Qualité

- Pytest : 4 tests unitaires
- Pylint : 10/10
- Bandit : aucun problème détecté
- Black : code formaté

Le modèle XGBoost reprend le regroupement en trois familles professionnelles
et les hyperparamètres validés dans le notebook d'origine.
