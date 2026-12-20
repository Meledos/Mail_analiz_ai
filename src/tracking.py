import joblib
import mlflow

from src.registry import register_model, promote_model
from src.config import (
    BASE_DIR,
    CLUSTER_NAMES_PATH,
    EVAL_PATH,
    HDBSCAN_PATH,
    MIN_PASS_RATE,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    UMAP_PATH
)

from src.evaluate import evaluate_model, quality_gate


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def log_parameters():
    reducer = joblib.load(UMAP_PATH)
    cluster = joblib.load(HDBSCAN_PATH)

    mlflow.log_params({
        'umap_n_neighbors': reducer.n_neighbors,
        'umap_n_components': reducer.n_components,
        'umap_min_dist': reducer.min_dist,
        'umap_metric': reducer.metric,
        'umap_random_state': reducer.random_state,
        'min_cluster_size': cluster.min_cluster_size,
        'min_samples': cluster.min_samples,
        'hdbscan_metric': cluster.metric,
        'cluster_selection_method': cluster.cluster_selection_method,
        'min_pass_rate': MIN_PASS_RATE
    })

    mlflow.log_metric(
        'train_clusters',
        len(set(cluster.labels_) - {-1})
    )


def log_artifacts():
    for path in (UMAP_PATH, HDBSCAN_PATH, CLUSTER_NAMES_PATH):
        mlflow.log_artifact(str(path), artifact_path='models')

    mlflow.log_artifact(str(EVAL_PATH), artifact_path='data')

    requirements = BASE_DIR / 'requirements.txt'

    if requirements.is_file():
        mlflow.log_artifact(
            str(requirements),
            artifact_path='environment'
        )


def run_experiment():
    setup_mlflow()

    with mlflow.start_run(run_name='Semantic_Clustering') as run:

        print(f'MLflow Run ID: {run.info.run_id}')

        mlflow.set_tags({
            'model_type': 'Semantic',
            'dataset': 'synthetic_emails',
            'embedding_model': 'all-MiniLM-L6-v2',
            'clustering_algorithm': 'HDBSCAN'
        })

        log_parameters()

        metrics = evaluate_model()

        mlflow.log_metrics(metrics)

        passed = quality_gate(metrics)

        status = 'PASSED' if passed else 'FAILED'

        mlflow.set_tag('quality_gate', status)

        log_artifacts()

        if passed:
            version = register_model()

            mlflow.set_tag('registered_version', str(version))

            promote_model(version)

            print('Модель успешно опубликована')
        else:
            print('Регистрация отменена: Quality Gate не пройден')

        print('\nИтоговые метрики модели')
        print('-' * 40)

        for key, value in metrics.items():
            print(f'{key}: {round(value, 4)}')

        print(f'\nQuality Gate: {status}')

    return passed


if __name__ == '__main__':
    passed = run_experiment()

    if not passed:
        raise SystemExit(1)