import json
import time

from src.config import EVAL_PATH, MIN_PASS_RATE
from src.predict import load_models, load_cluster_names, predict_email


def load_eval_data():
    with open(EVAL_PATH, 'r', encoding='utf-8') as file:
        data = json.load(file)

    return data


def check_prediction(email, prediction):
    if email['expected_noise']:
        return prediction['cluster'] == -1

    if prediction['cluster'] == -1:
        return False

    folder_keywords = prediction['folder_name'].lower().split(', ')

    return any(
        keyword.lower() in folder_keywords
        for keyword in email['expected_keywords']
    )


def evaluate_model():
    data = load_eval_data()
    model, reducer, cluster = load_models()
    cluster_names = load_cluster_names()

    passed = 0
    noise_count = 0
    strengths = []
    latencies = []

    for email in data:
        start_time = time.perf_counter()

        prediction = predict_email(
            email['subject'],
            email['body'],
            model,
            reducer,
            cluster,
            cluster_names
        )

        latency = (time.perf_counter() - start_time) * 1000

        is_correct = check_prediction(email, prediction)

        if is_correct:
            passed += 1

        if prediction['cluster'] == -1:
            noise_count += 1

        strengths.append(prediction['strength'])
        latencies.append(latency)

        print(f"ID: {email['id']}")
        print(f"Тема: {email['subject']}")
        print(f"Папка: {prediction['folder_name']}")
        print(f"Результат: {'PASSED' if is_correct else 'FAILED'}")
        print('-' * 60)

    total = len(data)

    metrics = {
        'total': total,
        'passed': passed,
        'failed': total - passed,
        'eval_pass_rate': passed / total,
        'coverage': (total - noise_count) / total,
        'noise_ratio': noise_count / total,
        'avg_strength': sum(strengths) / total,
        'avg_latency_ms': sum(latencies) / total
    }

    return metrics


def quality_gate(metrics):
    return metrics['eval_pass_rate'] >= MIN_PASS_RATE


if __name__ == '__main__':
    metrics = evaluate_model()

    print('\nИтоговые метрики модели')
    print('-' * 40)

    for key, value in metrics.items():
        print(f'{key}: {round(value, 4)}')

    if quality_gate(metrics):
        print('\nQuality Gate: PASSED')
    else:
        print('\nQuality Gate: FAILED')
        raise SystemExit(1)