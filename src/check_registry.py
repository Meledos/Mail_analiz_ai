import pandas as pd

from src.registry import load_registered_model, get_client
from src.config import REGISTERED_MODEL_NAME, CHAMPION_ALIAS


def check_registry():
    client = get_client()

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS
    )

    print(f"Название модели: {version.name}")
    print(f"Версия модели: {version.version}")
    print(f"Статус модели: {version.status}")
    print(f"Alias: {CHAMPION_ALIAS}")

    model = load_registered_model()

    print("Модель успешно загружена из MLflow Registry")

    emails = pd.DataFrame([
        {
            "subject": "Flight Booking Confirmation",
            "body": "Your flight from New York to London has been confirmed."
        },
        {
            "subject": "Job Application",
            "body": "We would like to invite you to a job interview."
        }
    ])

    prediction = model.predict(emails)

    print("\nРезультаты предсказания")
    print(prediction.to_string(index=False))


if __name__ == "__main__":
    check_registry()