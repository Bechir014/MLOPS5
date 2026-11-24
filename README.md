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
