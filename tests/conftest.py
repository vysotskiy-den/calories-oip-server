from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "calories" / "1" / "model.onnx"

# Model card example (male, 28 y, 175 cm, 72 kg, 30 min, 145 bpm, 40.5 C) and a second row.
ROW_A = [1, 28, 175, 72, 30, 145, 40.5]
ROW_B = [0, 45, 160, 60, 10, 90, 39.5]
EXPECTED_A = 323.80
EXPECTED_B = 46.52


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(model_path=MODEL_PATH)


@pytest.fixture(scope="session")
def app(settings):
    return create_app(settings)


@pytest.fixture(scope="session")
def client(app):
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def make_request(data, shape=None, **overrides):
    tensor = {
        "name": "features",
        "shape": shape if shape is not None else [len(data) // 7 if data else 0, 7],
        "datatype": "FP32",
        "data": data,
    }
    tensor.update(overrides)
    return {"inputs": [tensor]}
