"""Tests unitaires des transformations et métriques du pipeline ML."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    OCCUPATION_GROUPS,
    build_features,
    calculate_metrics,
)


def test_all_adult_occupations_have_a_group() -> None:
    """Les quatorze professions du dataset doivent être regroupées."""
    assert len(OCCUPATION_GROUPS) == 14
    assert len(set(OCCUPATION_GROUPS.values())) == 3


def test_build_features_matches_notebook_transformations() -> None:
    """Les variables dérivées doivent reproduire celles du notebook."""
    dataframe = pd.DataFrame(
        {
            "age": [40],
            "education-num": [12],
            "capital-gain": [1000],
            "capital-loss": [250],
            "hours-per-week": [50],
            "fnlwgt": [123456],
            "education": ["Bachelors"],
            "occupation": ["Prof-specialty"],
        }
    )

    features = build_features(dataframe)

    assert "fnlwgt" not in features
    assert "education" not in features
    assert "occupation" not in features
    assert features.loc[0, "gain_net"] == 750
    assert features.loc[0, "a_investi"] == 1
    assert features.loc[0, "temps_plein"] == 1
    assert features.loc[0, "surcharge"] == 1
    assert features.loc[0, "age_x_edu"] == 480


def test_build_features_rejects_missing_required_columns() -> None:
    """Une entrée incomplète doit produire un message explicite."""
    with pytest.raises(ValueError, match="Colonnes requises manquantes"):
        build_features(pd.DataFrame({"age": [40]}))


def test_calculate_metrics_for_perfect_predictions() -> None:
    """Toutes les métriques doivent valoir un pour une prédiction parfaite."""
    target = np.array([0, 1, 2, 1])
    metrics = calculate_metrics(target, target)
    assert metrics == {
        "accuracy": 1.0,
        "precision_macro": 1.0,
        "recall_macro": 1.0,
        "f1_macro": 1.0,
    }
