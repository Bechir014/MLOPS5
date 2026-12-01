"""Tests de l'API FastAPI de prédiction."""

from fastapi.testclient import TestClient

from app import app

PROFILE = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
    "income": "<=50K",
}


def test_openapi_documents_predict_route() -> None:
    """La documentation automatique doit exposer POST /predict."""
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]


def test_predict_returns_professional_family() -> None:
    """Une requête valide doit renvoyer une famille connue."""
    client = TestClient(app)
    response = client.post("/predict", json=PROFILE)
    assert response.status_code == 200
    assert response.json()["prediction"] in {
        "Administration et services",
        "Cadres, commerce et spécialistes",
        "Métiers manuels et techniques",
    }


def test_predict_rejects_invalid_age() -> None:
    """Pydantic doit refuser un âge hors des limites métier."""
    client = TestClient(app)
    response = client.post("/predict", json={**PROFILE, "age": 5})
    assert response.status_code == 422
