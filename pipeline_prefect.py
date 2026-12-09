"""Orchestration Prefect du pipeline Machine Learning et des contrôles de code."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Requis pour lancer les outils locaux avec des arguments constants et contrôlés.
import subprocess  # nosec B404
import sys

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("PREFECT_HOME", str(PROJECT_DIR / "prefect_home"))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

# Les variables Prefect doivent être définies avant l'import de la bibliothèque.
# pylint: disable=wrong-import-position
from prefect import flow, get_run_logger, task

from main import (
    evaluate,
    load,
    prepare,
    save,
    train,
)
from model_pipeline import (
    ModelArtifact,
    PreparedData,
)

# pylint: enable=wrong-import-position

PYTHON_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "occupation-api:latest")


def run_command(command: list[str]) -> None:
    """Exécuter une commande dans le projet et échouer si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_DIR, check=True)  # nosec B603


@task(name="install-dependencies")
def install_dependencies() -> None:
    """Installer les dépendances avec le Python actif."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format-code")
def format_code() -> None:
    """Formater uniquement les trois fichiers Python de l'atelier."""
    run_command([sys.executable, "-m", "black", *PYTHON_FILES])


@task(name="check-code-quality")
def check_code_quality() -> None:
    """Analyser uniquement les trois fichiers Python de l'atelier."""
    run_command([sys.executable, "-m", "pylint", *PYTHON_FILES])


@task(name="check-code-security")
def check_code_security() -> None:
    """Analyser la sécurité des trois fichiers Python de l'atelier."""
    run_command([sys.executable, "-m", "bandit", *PYTHON_FILES])


@task(name="run-unit-tests")
def run_unit_tests() -> None:
    """Exécuter les tests unitaires du projet."""
    run_command([sys.executable, "-m", "pytest", "tests", "-v"])


@task(name="prepare-data")
def prepare_data_task() -> PreparedData:
    """Préparer les données en appelant le module applicatif."""
    return prepare()


@task(name="train-model")
def train_model_task(prepared_data: PreparedData) -> ModelArtifact:
    """Entraîner le modèle en appelant le module applicatif."""
    return train(prepared_data)


@task(name="save-model")
def save_model_task(model: ModelArtifact) -> str:
    """Sauvegarder le modèle entraîné."""
    return str(save(model))


@task(name="load-model")
def load_model_task() -> ModelArtifact:
    """Charger le modèle sauvegardé."""
    return load()


@task(name="evaluate-model")
def evaluate_model_task(
    model: ModelArtifact,
    prepared_data: PreparedData | None = None,
) -> dict[str, float]:
    """Évaluer le modèle sur le jeu de test."""
    return evaluate(model, prepared_data)


@task(name="start-api")
def start_api_task(host: str = "0.0.0.0", port: int = 8000) -> None:  # nosec B104
    """Démarrer le serveur FastAPI avec Uvicorn."""
    run_command(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            host,
            "--port",
            str(port),
        ]
    )


@task(name="build-docker-image")
def build_docker_image() -> None:
    """Construire l'image Docker de l'API FastAPI."""
    run_command(["docker", "build", "--tag", DOCKER_IMAGE, "."])


@task(name="run-docker-container")
def run_docker_container() -> None:
    """Démarrer l'API conteneurisée sur le port 8000."""
    run_command(
        [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--publish",
            "8000:8000",
            DOCKER_IMAGE,
        ]
    )


@task(name="push-docker-image")
def push_docker_image() -> None:
    """Publier l'image sur Docker Hub après authentification."""
    if "/" not in DOCKER_IMAGE.split(":", maxsplit=1)[0]:
        raise ValueError(
            "DOCKER_IMAGE doit inclure votre namespace Docker Hub, "
            "par exemple utilisateur/image:latest."
        )
    run_command(["docker", "push", DOCKER_IMAGE])


@flow(name="code", log_prints=True)
def flow_code() -> None:
    """Installer les dépendances et contrôler la qualité du code."""
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def flow_train() -> None:
    """Préparer les données, entraîner et sauvegarder le modèle."""
    prepared_data = prepare_data_task()
    model = train_model_task(prepared_data)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate() -> None:
    """Charger puis évaluer le modèle sauvegardé."""
    model = load_model_task()
    evaluate_model_task(model)


@flow(name="api", log_prints=True)
def flow_api() -> None:
    """Lancer l'API FastAPI sur le port 8000."""
    start_api_task()


@flow(name="all", log_prints=True)
def flow_all() -> None:
    """Exécuter les contrôles de code puis le pipeline ML complet."""
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()
    prepared_data = prepare_data_task()
    model = train_model_task(prepared_data)
    save_model_task(model)
    evaluate_model_task(model, prepared_data)


@flow(name="docker-build", log_prints=True)
def flow_docker_build() -> None:
    """Construire l'image Docker de l'API."""
    build_docker_image()


@flow(name="docker-run", log_prints=True)
def flow_docker_run() -> None:
    """Démarrer l'API depuis l'image Docker locale."""
    run_docker_container()


@flow(name="docker-push", log_prints=True)
def flow_docker_push() -> None:
    """Publier l'image construite sur Docker Hub."""
    push_docker_image()


@flow(name="docker-cd", log_prints=True)
def flow_docker_cd() -> None:
    """Construire, publier et démarrer l'image de l'API."""
    build_docker_image()
    push_docker_image()
    run_docker_container()


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "code": flow_code,
    "api": flow_api,
    "docker-build": flow_docker_build,
    "docker-run": flow_docker_run,
    "docker-push": flow_docker_push,
    "docker-cd": flow_docker_cd,
}


def main() -> None:
    """Choisir et lancer un flow Prefect depuis le terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", choices=FLOWS, required=True)
    arguments = parser.parse_args()
    FLOWS[arguments.flow]()


if __name__ == "__main__":
    main()
