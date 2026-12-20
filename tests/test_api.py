from unittest.mock import Mock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app


@pytest.fixture
def client():
    model = Mock()

    model.predict.return_value = pd.DataFrame([
        {
            "cluster": 23,
            "folder_name": "flight, booking",
            "strength": 0.85
        }
    ])

    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "4"

    with patch("src.api.get_client", return_value=registry), \
         patch("src.api.mlflow") as mock_mlflow:

        mock_mlflow.pyfunc.load_model.return_value = model

        with TestClient(app) as test_client:
            yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model_info")

    assert response.status_code == 200
    assert response.json()["model_name"] == "SmartMail-Semantic"


def test_predict(client):
    response = client.post(
        "/predict",
        json={
            "subject": "Flight Booking",
            "body": "Your flight is confirmed."
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["cluster"] == 23
    assert result["folder_name"] == "flight, booking"
    assert result["strength"] == 0.85
    assert result["model_version"] == "4"


def test_empty_email(client):
    response = client.post(
        "/predict",
        json={
            "subject": "",
            "body": ""
        }
    )

    assert response.status_code == 422


def test_missing_body(client):
    response = client.post(
        "/predict",
        json={"subject": "Flight Booking"}
    )

    assert response.status_code == 422


def test_invalid_request(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_version(client):
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["version"] == "4"


def test_request_id(client):
    response = client.post(
        "/predict",
        json={
            "subject": "Flight Booking",
            "body": "Your flight is confirmed."
        }
    )

    assert response.status_code == 200
    assert "request_id" in response.json()
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_error_request_id(client):
    response = client.post(
        "/predict",
        json={
            "subject": "",
            "body": ""
        }
    )

    assert response.status_code == 422
    assert "X-Request-ID" in response.headers


@pytest.fixture(autouse=True)
def temporary_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.logger.LOG_PATH",
        tmp_path / "requests.jsonl"
    )