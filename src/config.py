import os

from pathlib import Path


# Основные директории
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))
LOG_PATH = LOG_DIR / "requests.jsonl"


# Пути к моделям
EMBEDDING_MODEL_PATH = MODELS_DIR / "sentence_transformer"
UMAP_PATH = MODELS_DIR / "umap_reducer.joblib"
HDBSCAN_PATH = MODELS_DIR / "hdbscan_model.joblib"
CLUSTER_NAMES_PATH = MODELS_DIR / "cluster_names.json"


# Данные для оценки
EVAL_PATH = DATA_DIR / "eval.json"


# Параметры модели
RANDOM_STATE = 67


# Quality Gate
MIN_PASS_RATE = 0.8


# MLflow
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_EXPERIMENT_NAME = "SmartMail"

REGISTERED_MODEL_NAME = "SmartMail-Semantic"

CHAMPION_ALIAS = "champion"
CANDIDATE_ALIAS = "candidate"
PREVIOUS_ALIAS = "previous"


# Параметры мониторинга
MAX_AVG_LATENCY_MS = 500
MAX_P95_LATENCY_MS = 1000
MAX_SERVER_ERROR_RATE = 5
MAX_NOISE_RATIO = 20
MIN_AVG_STRENGTH = 0.5

MIN_MONITORING_REQUESTS = 20
MONITORING_WINDOW = 100