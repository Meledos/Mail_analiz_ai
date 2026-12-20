import json

from src.config import MIN_PASS_RATE

from src.evaluate import (
    PREDICTIONS_PATH,
    load_eval_data,
    get_eval_hash,
    check_prediction,
    quality_gate
)


def load_predictions():
    with open(PREDICTIONS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def run_quality_gate():
    data = load_eval_data()
    results = load_predictions()

    if not data:
        raise ValueError("Тестовый набор пуст")

    if results["eval_hash"] != get_eval_hash():
        raise ValueError(
            "Тестовый набор изменился. Обновите предсказания."
        )

    predictions = {
        item["id"]: item
        for item in results["predictions"]
    }

    expected_ids = {email["id"] for email in data}

    if len(expected_ids) != len(data):
        raise ValueError("Повторяющиеся ID в eval.json")

    if len(predictions) != len(results["predictions"]):
        raise ValueError("Повторяющиеся ID предсказаний")

    if set(predictions) != expected_ids:
        raise ValueError("ID предсказаний не совпадают с eval.json")

    passed = 0

    for email in data:
        prediction = predictions[email["id"]]

        is_correct = check_prediction(email, prediction)

        if is_correct:
            passed += 1

        status = "PASSED" if is_correct else "FAILED"

        print(f"ID {email['id']}: {status}")

    total = len(data)

    metrics = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "eval_pass_rate": passed / total
    }

    print("\nQuality Gate")
    print("-" * 40)

    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Pass rate: {metrics['eval_pass_rate']:.4f}")
    print(f"Minimum pass rate: {MIN_PASS_RATE}")

    if quality_gate(metrics):
        print("Quality Gate: PASSED")
    else:
        print("Quality Gate: FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    run_quality_gate()