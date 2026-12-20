import mlflow
import pandas as pd

from mlflow import MlflowClient

from src.config import (
    BASE_DIR,
    MODELS_DIR,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    CHAMPION_ALIAS,
    CANDIDATE_ALIAS,
    PREVIOUS_ALIAS
)


def get_client():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

    return MlflowClient()


def register_model():
    client = get_client()

    input_example = pd.DataFrame([
        {
            'subject': 'Flight Booking Confirmation',
            'body': 'Your flight to London has been confirmed.'
        }
    ])

    model_info = mlflow.pyfunc.log_model(
        name='smartmail_model',
        loader_module='src.model_loader',
        data_path=str(MODELS_DIR),
        code_paths=[str(BASE_DIR / 'src')],
        pip_requirements=str(BASE_DIR / 'requirements.txt'),
        input_example=input_example
    )

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=REGISTERED_MODEL_NAME
    )

    version = registered_model.version

    # Назначение статуса кандидата
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        CANDIDATE_ALIAS,
        version
    )

    print(f'Зарегистрирована модель: {REGISTERED_MODEL_NAME}')
    print(f'Версия: {version}')
    print(f'Alias: {CANDIDATE_ALIAS}')

    return version


def promote_model(version):
    client = get_client()

    version = str(version)

    candidate = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        CANDIDATE_ALIAS
    )

    candidate_version = str(candidate.version)

    print(f"Версия кандидата: {candidate_version}")
    print(f"Версия для публикации: {version}")

    if candidate_version != version:
        raise ValueError(
            "Указанная версия не является кандидатом"
        )

    model = mlflow.pyfunc.load_model(
        f"models:/{REGISTERED_MODEL_NAME}/{version}"
    )

    test_data = pd.DataFrame([
        {
            "subject": "Flight Booking Confirmation",
            "body": "Your flight to London has been confirmed."
        }
    ])

    prediction = model.predict(test_data)

    if len(prediction) != 1 or "cluster" not in prediction:
        raise ValueError(
            "Модель не прошла проверку предсказания"
        )

    registered_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    old_version = registered_model.aliases.get(CHAMPION_ALIAS)

    if old_version is not None and str(old_version) != version:
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            PREVIOUS_ALIAS,
            str(old_version)
        )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS,
        version
    )

    client.delete_registered_model_alias(
        REGISTERED_MODEL_NAME,
        CANDIDATE_ALIAS
    )

    print(f"Рабочая версия модели: {version}")


def load_registered_model(alias=CHAMPION_ALIAS):
    get_client()

    model_uri = f'models:/{REGISTERED_MODEL_NAME}@{alias}'

    model = mlflow.pyfunc.load_model(model_uri)

    return model


def rollback_model():
    client = get_client()

    registered_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    aliases = registered_model.aliases

    if PREVIOUS_ALIAS not in aliases:
        print('Предыдущая версия для отката отсутствует')
        return

    current_version = aliases[CHAMPION_ALIAS]
    previous_version = aliases[PREVIOUS_ALIAS]

    load_registered_model(PREVIOUS_ALIAS)

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS,
        previous_version
    )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        PREVIOUS_ALIAS,
        current_version
    )

    print(f'Выполнен откат: {current_version} → {previous_version}')