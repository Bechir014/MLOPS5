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
