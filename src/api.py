import logging
import mlflow
import pandas as pd

from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Body, HTTPException, Request
from fastapi.responses import JSONResponse

from src.registry import get_client
from src.config import REGISTERED_MODEL_NAME, CHAMPION_ALIAS
from src.logger import log_request


prediction_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = get_client()

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS
    )

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version.version}"
    )

    app.state.model = mlflow.pyfunc.load_model(model_uri)
    app.state.version = version.version
    app.state.first_prediction = True

    print(f"Модель версии {version.version} успешно загружена")

    try:
        yield

    finally:
        app.state.model = None


app = FastAPI(
    title="SmartMail API",
    description="Сервис автоматической группировки электронных писем",
    version="1.2.0",
    lifespan=lifespan
)


# Логирование запросов
@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    request_id = str(uuid4())

    request.state.request_id = request_id

    start = perf_counter()

    try:
        response = await call_next(request)

    except Exception as error:
        logging.error(
            "Ошибка обработки запроса %s: %s",
            request_id,
            type(error).__name__
        )

        response = JSONResponse(
            status_code=500,
            content={
                "detail": "Внутренняя ошибка сервиса",
                "request_id": request_id
            }
        )

    latency_ms = (perf_counter() - start) * 1000

    response.headers["X-Request-ID"] = request_id

    route = request.scope.get("route")

    endpoint = getattr(
        route,
        "path",
        request.url.path
        if request.url.path in ("/docs", "/openapi.json", "/redoc")
        else "unknown"
    )

    log_request(
        request_id=request_id,
        endpoint=endpoint,
        method=request.method,
        status_code=response.status_code,
        latency_ms=latency_ms,
        model_version=getattr(app.state, "version", None),
        cluster=getattr(request.state, "cluster", None),
        strength=getattr(request.state, "strength", None),
        cold_start=getattr(request.state, "cold_start", False)
    )

    return response


# Проверка состояния сервиса
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": app.state.model is not None
    }


# Информация о версии модели
@app.get("/version")
@app.get("/model_info")
def model_info():
    return {
        "model_name": REGISTERED_MODEL_NAME,
        "version": app.state.version,
        "alias_at_startup": CHAMPION_ALIAS
    }


# Предсказание категории письма
@app.post("/predict")
def predict(
    request: Request,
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

    # Определение первого предсказания после запуска
    with prediction_lock:
        request.state.cold_start = app.state.first_prediction
        app.state.first_prediction = False

    prediction = app.state.model.predict(data)

    result = prediction.iloc[0]

    cluster = int(result["cluster"])
    strength = float(result["strength"])

    request.state.cluster = cluster
    request.state.strength = strength

    return {
        "request_id": request.state.request_id,
        "cluster": cluster,
        "folder_name": str(result["folder_name"]),
        "strength": strength,
        "model_version": app.state.version
    }