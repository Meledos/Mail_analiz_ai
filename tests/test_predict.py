from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.predict import preprocess_text, predict_email


def test_preprocess_text():
    subject = "Flight Booking"
    body = "Your flight is confirmed."

    result = preprocess_text(subject, body)

    assert "Flight Booking" in result
    assert "Your flight is confirmed." in result


def test_extra_spaces():
    result = preprocess_text(
        "Flight   Booking",
        "Your   flight\nis confirmed."
    )

    assert "  " not in result
    assert "\n" not in result


@patch("src.predict.approximate_predict")
def test_predict_email(mock_predict):
    model = Mock()
    reducer = Mock()
    cluster = Mock()

    model.encode.return_value = np.zeros((1, 384))
    reducer.transform.return_value = np.zeros((1, 10))

    mock_predict.return_value = (
        np.array([23]),
        np.array([0.85])
    )

    cluster_names = {
        23: "flight, booking",
        -1: "Uncategorized"
    }

    result = predict_email(
        "Flight Booking",
        "Your flight is confirmed.",
        model,
        reducer,
        cluster,
        cluster_names
    )

    assert result["cluster"] == 23
    assert result["folder_name"] == "flight, booking"
    assert result["strength"] == pytest.approx(0.85)


@patch("src.predict.approximate_predict")
def test_uncategorized_email(mock_predict):
    model = Mock()
    reducer = Mock()
    cluster = Mock()

    mock_predict.return_value = (
        np.array([-1]),
        np.array([0.0])
    )

    result = predict_email(
        "Unknown topic",
        "Something unusual.",
        model,
        reducer,
        cluster,
        {-1: "Uncategorized"}
    )

    assert result["cluster"] == -1
    assert result["folder_name"] == "Uncategorized"