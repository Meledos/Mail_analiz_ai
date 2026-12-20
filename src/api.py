import mlflow
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI, Body, HTTPException

from src.registry import get_client
from src.config import REGISTERED_MODEL_NAME, CHAMPION_ALIAS


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = get_client()

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS
    )

    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{version.version}"

    app.state.model = mlflow.pyfunc.load_model(model_uri)
    app.state.version = version.version

    print(f"Модель версии {version.version} успешно загружена")

    yield

    app.state.model = None


app = FastAPI(
    title="SmartMail API",
    description="Сервис автоматической группировки электронных писем",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": app.state.model is not None
    }


@app.get("/model_info")
def model_info():
    return {
        "model_name": REGISTERED_MODEL_NAME,
        "version": app.state.version,
        "alias_at_startup": CHAMPION_ALIAS
    }


@app.post("/predict")
def predict(
    subject: str = Body(...),
    body: str = Body(...)
):
    if not subject.strip() and not body.strip():
        raise HTTPException(
            status_code=422,
            detail="Тема и текст письма не могут быть одновременно пустыми"
        )

    data = pd.DataFrame([
        {
            "subject": subject,
            "body": body
        }
    ])

    prediction = app.state.model.predict(data)
    result = prediction.iloc[0]

    return {
        "cluster": int(result["cluster"]),
        "folder_name": str(result["folder_name"]),
        "strength": float(result["strength"]),
        "model_version": app.state.version
    }