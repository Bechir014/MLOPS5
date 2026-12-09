
"""Fonctions du pipeline de classification des profils professionnels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "adult.data"
DEFAULT_ARTIFACT_DIR = PROJECT_DIR / "artifacts"
DEFAULT_PREPARED_PATH = DEFAULT_ARTIFACT_DIR / "prepared_data.joblib"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACT_DIR / "occupation_model.joblib"
RANDOM_FOREST_MODEL_PATH = (
    DEFAULT_ARTIFACT_DIR / "occupation_model_random_forest.joblib"
)

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

OCCUPATION_GROUPS = {
    "Prof-specialty": "Cadres, commerce et spécialistes",
    "Exec-managerial": "Cadres, commerce et spécialistes",
    "Tech-support": "Cadres, commerce et spécialistes",
    "Sales": "Cadres, commerce et spécialistes",
    "Adm-clerical": "Administration et services",
    "Other-service": "Administration et services",
    "Protective-serv": "Administration et services",
    "Priv-house-serv": "Administration et services",
    "Armed-Forces": "Administration et services",
    "Craft-repair": "Métiers manuels et techniques",
    "Machine-op-inspct": "Métiers manuels et techniques",
    "Transport-moving": "Métiers manuels et techniques",
    "Handlers-cleaners": "Métiers manuels et techniques",
    "Farming-fishing": "Métiers manuels et techniques",
}

MODEL_PARAMETERS = {
    "subsample": 0.85,
    "reg_lambda": 1,
    "n_estimators": 200,
    "min_child_weight": 5,
    "max_depth": 5,
    "learning_rate": 0.03,
    "colsample_bytree": 1.0,
}

RANDOM_FOREST_PARAMETERS = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 5,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced",
}


@dataclass
class PreparedData:
    """Jeux d'entraînement et de test avec l'encodeur de la cible."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder


@dataclass
class ModelArtifact:
    """Modèle entraîné et métadonnées nécessaires aux prédictions."""

    pipeline: Pipeline
    label_encoder: LabelEncoder
    feature_names: list[str]


def load_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Charger et nettoyer le dataset Adult Census."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}. Placez adult.data dans le dossier data."
        )

    dataframe = pd.read_csv(path, names=COLUMNS, sep=",", skipinitialspace=True)
    dataframe.replace("?", np.nan, inplace=True)
    dataframe.dropna(inplace=True)
    dataframe.drop_duplicates(inplace=True)
    return dataframe


def build_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Construire les variables utilisées par le modèle."""
    features = dataframe.drop(
        columns=["occupation", "fnlwgt", "education"], errors="ignore"
    ).copy()

    required = {
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "age",
        "education-num",
    }
    missing = sorted(required.difference(features.columns))
    if missing:
        raise ValueError(f"Colonnes requises manquantes : {', '.join(missing)}")

    features["gain_net"] = features["capital-gain"] - features["capital-loss"]
    features["a_investi"] = (features["gain_net"] != 0).astype(int)
    features["temps_plein"] = (features["hours-per-week"] >= 35).astype(int)
    features["surcharge"] = (features["hours-per-week"] > 45).astype(int)
    features["age_x_edu"] = features["age"] * features["education-num"]
    return features


def prepare_data(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Nettoyer les données, construire les variables et créer le split."""
    dataframe = load_data(data_path)
    target = dataframe["occupation"].map(OCCUPATION_GROUPS)

    if target.isna().any():
        unknown = sorted(dataframe.loc[target.isna(), "occupation"].unique())
        raise ValueError(f"Professions sans regroupement : {unknown}")

    features = build_features(dataframe)
    label_encoder = LabelEncoder()
    encoded_target = label_encoder.fit_transform(target)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_target,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_target,
    )

    return PreparedData(x_train, x_test, y_train, y_test, label_encoder)


def save_prepared_data(
    prepared_data: PreparedData,
    output_path: Path | str = DEFAULT_PREPARED_PATH,
) -> Path:
    """Sauvegarder les données préparées pour les flows ultérieurs."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(prepared_data, path)
    return path


def load_prepared_data(
    input_path: Path | str = DEFAULT_PREPARED_PATH,
) -> PreparedData:
    """Charger les données préparées depuis un artefact local."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Données préparées introuvables : {path}. Lancez d'abord le flow train."
        )
    return joblib.load(path)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Créer l'encodage des variables numériques et catégorielles."""
    categorical = features.select_dtypes(include="object").columns.tolist()
    numerical = features.select_dtypes(include="number").columns.tolist()

    return ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numerical", "passthrough", numerical),
        ]
    )


def train_model(prepared_data: PreparedData) -> ModelArtifact:
    """Entraîner le modèle XGBoost équilibré."""
    classifier = XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        **MODEL_PARAMETERS,
    )

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(prepared_data.x_train)),
            ("classifier", classifier),
        ]
    )

    sample_weights = compute_sample_weight("balanced", prepared_data.y_train)

    pipeline.fit(
        prepared_data.x_train,
        prepared_data.y_train,
        classifier__sample_weight=sample_weights,
    )

    return ModelArtifact(
        pipeline=pipeline,
        label_encoder=prepared_data.label_encoder,
        feature_names=prepared_data.x_train.columns.tolist(),
    )


def train_random_forest(prepared_data: PreparedData) -> ModelArtifact:
    """Entraîner le modèle Random Forest équilibré."""
    classifier = RandomForestClassifier(**RANDOM_FOREST_PARAMETERS)

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(prepared_data.x_train)),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(prepared_data.x_train, prepared_data.y_train)

    return ModelArtifact(
        pipeline=pipeline,
        label_encoder=prepared_data.label_encoder,
        feature_names=prepared_data.x_train.columns.tolist(),
    )


def save_model(
    model: ModelArtifact,
    output_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Sauvegarder le modèle entraîné."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(input_path: Path | str = DEFAULT_MODEL_PATH) -> ModelArtifact:
    """Charger un modèle entraîné."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord le flow train."
        )
    return joblib.load(path)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculer les métriques multiclasse."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def evaluate_model(
    model: ModelArtifact,
    prepared_data: PreparedData,
) -> dict[str, float]:
    """Évaluer le modèle sur le jeu de test."""
    predictions = model.pipeline.predict(prepared_data.x_test)
    return calculate_metrics(prepared_data.y_test, predictions)


def predict(model: ModelArtifact, records: pd.DataFrame) -> list[str]:
    """Prédire les familles professionnelles de nouveaux profils."""
    features = build_features(pd.DataFrame(records))
    features = features.reindex(columns=model.feature_names)
    encoded = model.pipeline.predict(features)
    return model.label_encoder.inverse_transform(encoded).tolist()


def metrics_as_percentages(metrics: dict[str, float]) -> dict[str, str]:
    """Formater les métriques pour l'affichage en ligne de commande."""
    return {name: f"{value:.2%}" for name, value in metrics.items()}


def model_summary(model: ModelArtifact) -> dict[str, Any]:
    """Retourner un résumé sérialisable du modèle."""
    return {
        "classes": model.label_encoder.classes_.tolist(),
        "features": model.feature_names,
    }
