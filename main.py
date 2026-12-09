
"""Interface applicative et comparaison des modèles avec MLflow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd

from model_pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREPARED_PATH,
    RANDOM_FOREST_MODEL_PATH,
    MODEL_PARAMETERS,
    RANDOM_FOREST_PARAMETERS,
    ModelArtifact,
    PreparedData,
    evaluate_model,
    load_model,
    load_prepared_data,
    metrics_as_percentages,
    model_summary,
    predict,
    prepare_data,
    save_model,
    save_prepared_data,
    train_model,
    train_random_forest,
)

PROJECT_DIR = Path(__file__).resolve().parent
MLFLOW_DATABASE = PROJECT_DIR / "mlflow.db"
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{MLFLOW_DATABASE.as_posix()}",
)
MLFLOW_EXPERIMENT = os.environ.get(
    "MLFLOW_EXPERIMENT",
    "Adult_Census_Classification",
)


def configure_mlflow() -> None:
    """Configurer le suivi des expériences MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def prepare(
    data_path: Path | str = DEFAULT_DATA_PATH,
    prepared_path: Path | str = DEFAULT_PREPARED_PATH,
) -> PreparedData:
    """Préparer et sauvegarder les données."""
    prepared = prepare_data(data_path)
    path = save_prepared_data(prepared, prepared_path)
    print(f"Données préparées : {path}")
    print(f"Train : {prepared.x_train.shape} | Test : {prepared.x_test.shape}")
    return prepared


def train(prepared: PreparedData | None = None) -> ModelArtifact:
    """Entraîner le modèle XGBoost."""
    dataset = prepared if prepared is not None else load_prepared_data()
    model = train_model(dataset)
    print("Entraînement XGBoost terminé.")
    return model


def save(
    model: ModelArtifact,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Sauvegarder un modèle et afficher son emplacement."""
    path = save_model(model, model_path)
    print(f"Modèle sauvegardé : {path}")
    return path


def load(model_path: Path | str = DEFAULT_MODEL_PATH) -> ModelArtifact:
    """Charger un modèle et afficher ses métadonnées."""
    model = load_model(model_path)
    print(json.dumps(model_summary(model), ensure_ascii=False, indent=2))
    return model


def evaluate(
    model: ModelArtifact | None = None,
    prepared: PreparedData | None = None,
) -> dict[str, float]:
    """Évaluer un modèle sur les données de test."""
    current_model = model if model is not None else load_model()
    dataset = prepared if prepared is not None else load_prepared_data()
    metrics = evaluate_model(current_model, dataset)
    print(json.dumps(metrics_as_percentages(metrics), ensure_ascii=False, indent=2))
    return metrics


def predict_records(
    records: list[dict[str, Any]],
    model: ModelArtifact | None = None,
) -> list[str]:
    """Prédire une famille professionnelle depuis des profils JSON."""
    current_model = model if model is not None else load_model()
    predictions = predict(current_model, pd.DataFrame(records))
    print(json.dumps(predictions, ensure_ascii=False, indent=2))
    return predictions


def log_mlflow_results(
    model: ModelArtifact,
    prepared: PreparedData,
    metrics: dict[str, float],
    model_name: str,
    parameters: dict[str, Any],
) -> None:
    """Enregistrer les paramètres, métriques et modèle dans MLflow."""

    mlflow.log_param("model_type", model_name)
    mlflow.log_param("train_size", len(prepared.y_train))
    mlflow.log_param("test_size", len(prepared.y_test))
    mlflow.log_param(
        "number_of_classes",
        len(model.label_encoder.classes_),
    )

    mlflow.log_params(parameters)
    mlflow.log_metrics(metrics)

    mlflow.log_dict(
        model_summary(model),
        "model_metadata.json",
    )

    if model_name == "XGBoost":
        mlflow.sklearn.log_model(
            sk_model=model.pipeline,
            name="occupation_model",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
    else:
        mlflow.sklearn.log_model(
            sk_model=model.pipeline,
            name="occupation_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )


def run_model_experiment(
    model_name: str,
    trainer: Any,
    parameters: dict[str, Any],
    prepared: PreparedData,
    model_path: Path,
) -> dict[str, float]:
    """Entraîner, évaluer et enregistrer un modèle dans MLflow."""

    print(f"\n{'=' * 55}")
    print(f"ENTRAÎNEMENT : {model_name}")
    print(f"{'=' * 55}")

    with mlflow.start_run(run_name=f"{model_name}_Training"):

        model = trainer(prepared)

        save_model(model, model_path)
        print(f"Modèle sauvegardé : {model_path}")

        metrics = evaluate_model(model, prepared)

        log_mlflow_results(
            model=model,
            prepared=prepared,
            metrics=metrics,
            model_name=model_name,
            parameters=parameters,
        )

        print(f"\nRésultats {model_name} :")
        print(
            json.dumps(
                metrics_as_percentages(metrics),
                ensure_ascii=False,
                indent=2,
            )
        )

        print(f"Run ID : {mlflow.active_run().info.run_id}")

        return metrics


def run_training(
    data_path: Path | str = DEFAULT_DATA_PATH,
) -> dict[str, dict[str, float]]:
    """Comparer XGBoost et Random Forest dans la même expérience."""

    configure_mlflow()

    prepared = prepare(data_path)

    results = {}

    results["XGBoost"] = run_model_experiment(
        model_name="XGBoost",
        trainer=train_model,
        parameters=MODEL_PARAMETERS,
        prepared=prepared,
        model_path=DEFAULT_MODEL_PATH,
    )

    results["RandomForest"] = run_model_experiment(
        model_name="RandomForest",
        trainer=train_random_forest,
        parameters=RANDOM_FOREST_PARAMETERS,
        prepared=prepared,
        model_path=RANDOM_FOREST_MODEL_PATH,
    )

    print("\n" + "=" * 55)
    print("COMPARAISON FINALE DES MODÈLES")
    print("=" * 55)

    for model_name, metrics in results.items():
        print(f"\n{model_name}")
        print(json.dumps(metrics_as_percentages(metrics), indent=2))

    best_model = max(
        results,
        key=lambda name: results[name]["f1_macro"],
    )

    print(f"\nMeilleur modèle selon le F1-score macro : {best_model}")

    return results


def build_parser() -> argparse.ArgumentParser:
    """Construire l'interface de ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)

    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--train", action="store_true")
    actions.add_argument("--load", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--all", action="store_true")

    actions.add_argument(
        "--predict",
        metavar="JSON",
        help="Liste JSON contenant un ou plusieurs profils.",
    )

    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    return parser


def main() -> None:
    """Exécuter l'action demandée en ligne de commande."""
    arguments = build_parser().parse_args()

    if arguments.prepare:
        prepare(arguments.data)

    elif arguments.train:
        model = train()
        save(model)

    elif arguments.load:
        load()

    elif arguments.evaluate:
        evaluate()

    elif arguments.all:
        run_training(arguments.data)

    elif arguments.predict:
        records = json.loads(arguments.predict)

        if not isinstance(records, list):
            raise ValueError("--predict attend une liste JSON de profils.")

        predict_records(records)


if __name__ == "__main__":
    main()
