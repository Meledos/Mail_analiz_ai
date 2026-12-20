import json
import joblib
import re
from hdbscan import approximate_predict

from sentence_transformers import SentenceTransformer
from src.config import (
    EMBEDDING_MODEL_PATH,
    UMAP_PATH,
    HDBSCAN_PATH,
    CLUSTER_NAMES_PATH
)


def load_models():
    model = SentenceTransformer(str(EMBEDDING_MODEL_PATH))
    reducer = joblib.load(UMAP_PATH)
    cluster = joblib.load(HDBSCAN_PATH)

    return model, reducer, cluster


def load_cluster_names():
    with open(CLUSTER_NAMES_PATH, 'r', encoding='utf-8') as file:
        data = json.load(file)

    cluster_names = {
        item['cluster']: item['folder_name']
        for item in data
    }

    return cluster_names

def preprocess_text(subject, body):
    text = subject + '. ' + body
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def predict_email(subject, body, model, reducer, cluster, cluster_names):
    text = preprocess_text(subject, body)
    embedding = model.encode([text], normalize_embeddings=True)
    reduced = reducer.transform(embedding)
    labels, strengths = approximate_predict(cluster, reduced)
    cluster_id = int(labels[0])
    strength = float(strengths[0])
    folder_name = cluster_names.get(cluster_id, 'Uncategorized')

    return {
        'cluster': cluster_id,
        'folder_name': folder_name,
        'strength': strength
    }


if __name__ == '__main__':
    model, reducer, cluster = load_models()
    cluster_names = load_cluster_names()

    subject = 'Flight Booking Confirmation'
    body = 'Your flight from New York to London has been confirmed.'

    result = predict_email(
        subject,
        body,
        model,
        reducer,
        cluster,
        cluster_names
    )

    print(result)