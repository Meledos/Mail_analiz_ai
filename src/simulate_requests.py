import json

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from src.config import EVAL_PATH


API_URL = "http://127.0.0.1:8000/predict"


def load_emails():
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def send_request(subject, body):
    data = {
        "subject": subject,
        "body": body
    }

    request = Request(
        API_URL,
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)

            print(
                f"Status: {response.status} | "
                f"Cluster: {result['cluster']} | "
                f"Strength: {result['strength']:.4f}"
            )

    except HTTPError as error:
        print(f"HTTP error: {error.code}")

    except URLError as error:
        print(f"Ошибка подключения: {error.reason}")


def simulate_requests():
    emails = load_emails()

    print("Запуск имитации запросов")
    print("-" * 50)

    for i in range(3):
        print(f"\nИтерация {i + 1}")

        for email in emails:
            send_request(
                email["subject"],
                email["body"]
            )

    print("\nПроверка некорректных запросов")

    for i in range(3):
        send_request("", "")

    print("\nИмитация завершена")


if __name__ == "__main__":
    simulate_requests()