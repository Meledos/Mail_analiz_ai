from src.evaluate import quality_gate, check_prediction
from src.config import MIN_PASS_RATE


def test_quality_gate_passed():
    metrics = {"eval_pass_rate": 1.0}

    assert quality_gate(metrics)


def test_quality_gate_failed():
    metrics = {"eval_pass_rate": 0.0}

    assert not quality_gate(metrics)


def test_quality_gate_boundary():
    metrics = {"eval_pass_rate": MIN_PASS_RATE}

    assert quality_gate(metrics)


def test_correct_prediction():
    email = {
        "expected_keywords": ["flight", "booking"],
        "expected_noise": False
    }

    prediction = {
        "cluster": 23,
        "folder_name": "flight, booking, departure"
    }

    assert check_prediction(email, prediction)


def test_incorrect_prediction():
    email = {
        "expected_keywords": ["payment", "invoice"],
        "expected_noise": False
    }

    prediction = {
        "cluster": 23,
        "folder_name": "flight, booking, departure"
    }

    assert not check_prediction(email, prediction)


def test_noise_prediction():
    email = {
        "expected_keywords": [],
        "expected_noise": True
    }

    prediction = {
        "cluster": -1,
        "folder_name": "Uncategorized"
    }

    assert check_prediction(email, prediction)