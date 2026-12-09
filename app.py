"""API REST FastAPI exposant la prédiction du modèle professionnel."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.pyfunc import PyFuncModel
from mlflow.tracking import MlflowClient
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import ModelArtifact, build_features, load_model, predict

MLFLOW_EXPERIMENT = os.environ.get(
    "MLFLOW_EXPERIMENT",
    "Adult_Census_Classification",
)


class MlflowPredictionModel:
    """Modèle pyfunc chargé depuis une exécution MLflow terminée."""

    def __init__(
        self,
        model: PyFuncModel,
        classes: list[str],
        feature_names: list[str],
    ) -> None:
        self.model = model
        self.classes = classes
        self.feature_names = feature_names


LoadedModel = ModelArtifact | MlflowPredictionModel


class ProfileInput(BaseModel):
    """Caractéristiques brutes d'un profil Adult Census."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=16, le=100, examples=[39])
    workclass: str = Field(examples=["State-gov"])
    fnlwgt: int = Field(gt=0, examples=[77516])
    education: str = Field(examples=["Bachelors"])
    education_num: int = Field(alias="education-num", ge=1, le=16, examples=[13])
    marital_status: str = Field(alias="marital-status", examples=["Never-married"])
    relationship: str = Field(examples=["Not-in-family"])
    race: str = Field(examples=["White"])
    sex: str = Field(examples=["Male"])
    capital_gain: int = Field(alias="capital-gain", ge=0, examples=[2174])
    capital_loss: int = Field(alias="capital-loss", ge=0, examples=[0])
    hours_per_week: int = Field(alias="hours-per-week", ge=1, le=100, examples=[40])
    native_country: str = Field(alias="native-country", examples=["United-States"])
    income: str = Field(examples=["<=50K"])


class PredictionResponse(BaseModel):
    """Réponse standard de l'endpoint de prédiction."""

    prediction: str


app = FastAPI(
    title="Occupation Prediction API",
    description="Service REST de prédiction des familles professionnelles.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_model() -> LoadedModel:
    """Charger une fois le modèle local ou le dernier modèle MLflow réussi."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return load_model()

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise FileNotFoundError(
            f"Expérience MLflow introuvable : {MLFLOW_EXPERIMENT}"
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise FileNotFoundError(
            f"Aucun modèle terminé dans l'expérience {MLFLOW_EXPERIMENT}."
        )

    run_id = runs[0].info.run_id
    metadata_file = Path(client.download_artifacts(run_id, "model_metadata.json"))
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    classes = metadata.get("classes")
    feature_names = metadata.get("features")
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(name, str) for name in classes)
        or not isinstance(feature_names, list)
        or not feature_names
        or not all(isinstance(name, str) for name in feature_names)
    ):
        raise ValueError(f"Métadonnées de modèle MLflow invalides pour le run {run_id}.")

    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/occupation_model")
    return MlflowPredictionModel(model, classes, feature_names)


def predict_with_model(model: LoadedModel, record: dict[str, object]) -> str:
    """Prédire une famille professionnelle avec le modèle chargé."""
    if isinstance(model, MlflowPredictionModel):
        features = build_features(pd.DataFrame([record]))
        features = features.reindex(columns=model.feature_names)
        predictions = list(model.model.predict(features))
        if not predictions:
            raise ValueError("Le modèle MLflow n'a retourné aucune prédiction.")
        class_index = int(predictions[0])
        if not 0 <= class_index < len(model.classes):
            raise ValueError(f"Classe MLflow invalide : {class_index}.")
        return model.classes[class_index]

    return predict(model, pd.DataFrame([record]))[0]


@app.get("/health", tags=["diagnostic"])
def health() -> dict[str, str]:
    """Vérifier que l'API répond et que le modèle est disponible."""
    try:
        get_model()
    except (FileNotFoundError, MlflowException, OSError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Modèle indisponible : {error}",
        ) from error
    return {"status": "ok", "model": "loaded"}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict_occupation(profile: ProfileInput) -> PredictionResponse:
    """Prédire la famille professionnelle d'un profil."""
    record = profile.model_dump(by_alias=True)
    try:
        prediction = predict_with_model(get_model(), record)
    except (
        FileNotFoundError,
        KeyError,
        MlflowException,
        OSError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Prédiction indisponible : {error}",
        ) from error
    return PredictionResponse(prediction=prediction)
