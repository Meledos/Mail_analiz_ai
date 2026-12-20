import json
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from hdbscan import HDBSCAN
from umap import UMAP

from src.config import (
    BASE_DIR,
    DATA_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    EMBEDDING_MODEL_PATH,
    UMAP_PATH,
    HDBSCAN_PATH,
    CLUSTER_NAMES_PATH
)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


# Загрузка обучающей выборки
def load_train_data():
    path = DATA_DIR / "semantic_train.json"

    if not path.exists():
        path = BASE_DIR / "semantic_train.json"

    df = pd.read_json(path)

    if df.empty:
        raise ValueError("Обучающая выборка пустая")

    if "text" not in df.columns:
        raise ValueError("Отсутствует столбец text")

    if df["text"].isna().any():
        raise ValueError("Обнаружены пропущенные тексты")

    print(f"Количество писем: {len(df)}")

    return df


# Создание эмбеддингов
def create_embeddings(df):
    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu"
    )

    sentences = df["text"].tolist()

    embeddings = model.encode(
        sentences,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print(f"Размерность эмбеддингов: {embeddings.shape}")

    return model, embeddings


# Снижение размерности
def train_umap(embeddings):
    reducer = UMAP(
        n_neighbors=15,
        n_components=10,
        min_dist=0.0,
        metric="cosine",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    reduced = reducer.fit_transform(embeddings)

    print(f"Размерность после UMAP: {reduced.shape}")

    return reducer, reduced


# Кластеризация
def train_hdbscan(reduced):
    cluster = HDBSCAN(
        min_cluster_size=20,
        min_samples=15,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True
    )

    labels = cluster.fit_predict(reduced)

    n_clusters = len(set(labels) - {-1})
    noise_ratio = (labels == -1).mean() * 100

    print(f"Количество кластеров: {n_clusters}")
    print(f"Доля шума: {noise_ratio:.2f}%")

    if n_clusters < 2:
        raise ValueError("Недостаточное количество кластеров")

    return cluster, labels


# Формирование названий папок
def create_cluster_names(df, labels):
    df = df.copy()

    df["cluster"] = labels

    df_clear = df[df["cluster"] != -1]

    df_group = (
        df_clear.groupby("cluster")["text"]
        .apply(" ".join)
        .reset_index()
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.8,
        min_df=1
    )

    X = vectorizer.fit_transform(
        df_group["text"]
    ).toarray()

    words = vectorizer.get_feature_names_out()

    cluster_names = []
    used_names = set()

    for i, row in enumerate(X):
        indices = row.argsort()[::-1][:10]

        keywords = words[indices].tolist()

        cluster_id = int(df_group.iloc[i]["cluster"])

        folder_name = ", ".join(keywords[:5])

        # Обработка дубликатов
        if folder_name in used_names:
            folder_name = f"{folder_name} ({cluster_id})"

        used_names.add(folder_name)

        cluster_names.append({
            "cluster": cluster_id,
            "folder_name": folder_name,
            "keywords": ", ".join(keywords)
        })

    cluster_names.append({
        "cluster": -1,
        "folder_name": "Uncategorized",
        "keywords": ""
    })

    print(f"Количество папок: {len(cluster_names)}")

    return cluster_names


# Сохранение моделей
def save_models(model, reducer, cluster, cluster_names):
    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_pretrained(str(EMBEDDING_MODEL_PATH))

    joblib.dump(reducer, UMAP_PATH)

    joblib.dump(cluster, HDBSCAN_PATH)

    with open(
        CLUSTER_NAMES_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            cluster_names,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Все модели успешно сохранены")


# Основной процесс обучения
def train_model():
    np.random.seed(RANDOM_STATE)

    print("\nЗагрузка данных")
    df = load_train_data()

    print("\nСоздание эмбеддингов")
    model, embeddings = create_embeddings(df)

    print("\nОбучение UMAP")
    reducer, reduced = train_umap(embeddings)

    print("\nОбучение HDBSCAN")
    cluster, labels = train_hdbscan(reduced)

    print("\nФормирование названий папок")
    cluster_names = create_cluster_names(df, labels)

    print("\nСохранение моделей")
    save_models(
        model,
        reducer,
        cluster,
        cluster_names
    )

    print("\nОбучение завершено")


if __name__ == "__main__":
    train_model()