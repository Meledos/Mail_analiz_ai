import hashlib
import json
import time

from src.config import EVAL_PATH, MIN_PASS_RATE, BASE_DIR


PREDICTIONS_PATH = BASE_DIR / "artifacts" / "eval_predictions.json"


def load_eval_data():
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_eval_hash():
    data = load_eval_data()

    content = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def check_prediction(email, prediction):
    if email["expected_noise"]:
        return prediction["cluster"] == -1

    if prediction["cluster"] == -1:
        return False

    folder_keywords = prediction["folder_name"].lower().split(", ")

    return any(
        keyword.lower() in folder_keywords
        for keyword in email["expected_keywords"]
    )


def save_predictions(predictions):
    PREDICTIONS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "eval_hash": get_eval_hash(),
        "predictions": predictions
    }

    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Предсказания сохранены: {PREDICTIONS_PATH}")


def evaluate_model(save_results=False):
    from src.predict import (
        load_models,
        load_cluster_names,
        predict_email
    )

    data = load_eval_data()

    if not data:
        raise ValueError("Тестовый набор пуст")

    model, reducer, cluster = load_models()
    cluster_names = load_cluster_names()

    passed = 0
    noise_count = 0
    strengths = []
    latencies = []
    predictions = []

    for email in data:
        start_time = time.perf_counter()

        prediction = predict_email(
            email["subject"],
            email["body"],
            model,
            reducer,
            cluster,
            cluster_names
        )

        latency = (time.perf_counter() - start_time) * 1000

        is_correct = check_prediction(email, prediction)

        if is_correct:
            passed += 1

        if prediction["cluster"] == -1:
            noise_count += 1

        strengths.append(prediction["strength"])
        latencies.append(latency)

        predictions.append({
            "id": email["id"],
            "cluster": int(prediction["cluster"]),
            "folder_name": prediction["folder_name"],
            "strength": float(prediction["strength"])
        })

        print(f"ID: {email['id']}")
        print(f"Тема: {email['subject']}")
        print(f"Папка: {prediction['folder_name']}")
        print(
            f"Результат: {'PASSED' if is_correct else 'FAILED'}"
        )
        print("-" * 60)

    total = len(data)

    metrics = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "eval_pass_rate": passed / total,
        "coverage": (total - noise_count) / total,
        "noise_ratio": noise_count / total,
        "avg_strength": sum(strengths) / total,
        "avg_latency_ms": sum(latencies) / total
    }

    if save_results:
        save_predictions(predictions)

    return metrics


def quality_gate(metrics):
    return metrics["eval_pass_rate"] >= MIN_PASS_RATE


if __name__ == "__main__":
    metrics = evaluate_model(save_results=True)

    print("\nИтоговые метрики модели")
    print("-" * 40)

    for key, value in metrics.items():
        print(f"{key}: {round(value, 4)}")

    if quality_gate(metrics):
        print("\nQuality Gate: PASSED")
    else:
        print("\nQuality Gate: FAILED")
        raise SystemExit(1)