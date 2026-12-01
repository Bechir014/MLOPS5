"""API REST FastAPI exposant la prédiction du modèle professionnel."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import ModelArtifact, load_model, predict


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
def get_model() -> ModelArtifact:
    """Charger une seule fois le modèle sauvegardé."""
    return load_model()


@app.get("/health", tags=["diagnostic"])
def health() -> dict[str, str]:
    """Vérifier que l'API répond et que le modèle est disponible."""
    try:
        get_model()
    except (FileNotFoundError, OSError, ValueError) as error:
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
        prediction = predict(get_model(), [record])[0]
    except (FileNotFoundError, OSError, ValueError, KeyError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Prédiction indisponible : {error}",
        ) from error
    return PredictionResponse(prediction=prediction)
