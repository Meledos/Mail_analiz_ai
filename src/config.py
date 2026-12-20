from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'
EMBEDDING_MODEL_PATH = MODELS_DIR / 'sentence_transformer'
UMAP_PATH = MODELS_DIR / 'umap_reducer.joblib'
HDBSCAN_PATH = MODELS_DIR / 'hdbscan_model.joblib'
CLUSTER_NAMES_PATH = MODELS_DIR / 'cluster_names.json'
DATA_DIR = BASE_DIR / 'data'
EVAL_PATH = DATA_DIR / 'eval.json'
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = 'SmartMail'
REGISTERED_MODEL_NAME = 'SmartMail-Semantic'
CHAMPION_ALIAS = 'champion'
CANDIDATE_ALIAS = 'candidate'
PREVIOUS_ALIAS = 'previous'


MIN_PASS_RATE = 0.8
RANDOM_STATE = 67