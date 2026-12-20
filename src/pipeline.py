import json
import sys
import mlflow

from src.config import (
    EVAL_PATH,
    UMAP_PATH,
    HDBSCAN_PATH,
    CLUSTER_NAMES_PATH,
    EMBEDDING_MODEL_PATH
)

from src.evaluate import evaluate_model, quality_gate
from src.tracking import setup_mlflow, log_parameters, log_artifacts
from src.registry import register_model, promote_model


def prepare():
    paths = [
        EVAL_PATH,
        UMAP_PATH,
        HDBSCAN_PATH,
        CLUSTER_NAMES_PATH,
        EMBEDDING_MODEL_PATH
    ]

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Файл или папка не найдены: {path}")

        print(f"Проверено: {path}")

    with open(EVAL_PATH, encoding="utf-8") as file:
        emails = json.load(file)

    if not emails:
        raise ValueError("Датасет пуст")

    for email in emails:
        if "subject" not in email or "body" not in email:
            raise ValueError("Некорректная структура письма")

    print(f"Количество писем: {len(emails)}")
    print("Подготовка завершена")


def evaluate():
    setup_mlflow()

    with mlflow.start_run(run_name="Airflow_Semantic") as run:

        run_id = run.info.run_id

        mlflow.set_tag("source", "airflow")

        log_parameters()

        metrics = evaluate_model()

        mlflow.log_metrics(metrics)

        log_artifacts()

        for key, value in metrics.items():
            print(f"{key}: {value}")

    return run_id


def validate(run_id):
    setup_mlflow()

    with mlflow.start_run(run_id=run_id):

        run = mlflow.get_run(run_id)

        metrics = run.data.metrics

        passed = quality_gate(metrics)

        if not passed:
            mlflow.set_tag("quality_gate", "FAILED")
            raise ValueError("Quality Gate не пройден")

        mlflow.set_tag("quality_gate", "PASSED")

        print(f"Pass rate: {metrics['eval_pass_rate']:.2%}")
        print("Quality Gate успешно пройден")


def publish(run_id):
    setup_mlflow()

    with mlflow.start_run(run_id=run_id):

        run = mlflow.get_run(run_id)

        if run.data.tags.get("quality_gate") != "PASSED":
            raise ValueError("Публикация модели запрещена")

        if "registered_version" in run.data.tags:
            print("Модель уже зарегистрирована для этого запуска")
            return

        version = register_model()

        mlflow.set_tag("registered_version", str(version))

        promote_model(version)

        print(f"Опубликована версия модели: {version}")


if __name__ == "__main__":

    command = sys.argv[1]

    if command == "prepare":
        prepare()

    elif command == "evaluate":
        run_id = evaluate()
        print(run_id)

    elif command == "validate":
        validate(sys.argv[2])

    elif command == "publish":
        publish(sys.argv[2])

    else:
        raise ValueError("Неизвестная команда")