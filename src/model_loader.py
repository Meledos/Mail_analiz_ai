import json
import joblib
import pandas as pd

from pathlib import Path
from types import SimpleNamespace
from sentence_transformers import SentenceTransformer

from src.predict import predict_email


def _load_pyfunc(data_path):
    data_path = Path(data_path)

    model = SentenceTransformer(
        str(data_path / 'sentence_transformer'),
        local_files_only=True
    )

    reducer = joblib.load(data_path / 'umap_reducer.joblib')
    cluster = joblib.load(data_path / 'hdbscan_model.joblib')

    # Загрузка названий папок
    with open(data_path / 'cluster_names.json', 'r',
              encoding='utf-8') as file:
        data = json.load(file)

    cluster_names = {
        item['cluster']: item['folder_name']
        for item in data
    }

    def predict(model_input):

        results = []

        for _, row in model_input.iterrows():
            result = predict_email(
                row['subject'],
                row['body'],
                model,
                reducer,
                cluster,
                cluster_names
            )

            results.append(result)

        return pd.DataFrame(results)

    return SimpleNamespace(predict=predict)


if __name__ == '__main__':
    from src.config import MODELS_DIR

    loaded_model = _load_pyfunc(MODELS_DIR)

    test_data = pd.DataFrame([
        {
            'subject': 'Flight Booking Confirmation',
            'body': 'Your flight from New York to London has been confirmed.'
        },
        {
            'subject': 'Job Application',
            'body': 'We would like to invite you to a job interview.'
        }
    ])

    prediction = loaded_model.predict(test_data)

    print(prediction.to_string(index=False))