"""The NumPy executor must reproduce the ONNX model exactly enough."""

import numpy as np
import onnxruntime as ort
import pytest
from onnx.reference import ReferenceEvaluator

from app.runtime import FP32_MAX, OnnxModel

from .conftest import EXPECTED_A, EXPECTED_B, MODEL_PATH, ROW_A, ROW_B


@pytest.fixture(scope="module")
def model() -> OnnxModel:
    return OnnxModel(MODEL_PATH)


def realistic_batch(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.integers(0, 2, n),
            rng.uniform(20, 79, n),
            rng.uniform(123, 222, n),
            rng.uniform(36, 132, n),
            rng.uniform(1, 30, n),
            rng.uniform(67, 128, n),
            rng.uniform(37.1, 41.5, n),
        ]
    ).astype(np.float32)


def test_signature(model):
    assert [(s.name, s.datatype, s.shape) for s in model.inputs] == [("features", "FP32", (-1, 7))]
    assert [(s.name, s.datatype, s.shape) for s in model.outputs] == [("calories", "FP32", (-1, 1))]
    assert model.metadata["source"].endswith("panchsan123/calories-burned-predictor")


def test_known_values(model):
    out = model.predict({"features": np.array([ROW_A, ROW_B], dtype=np.float32)})["calories"]
    assert out.dtype == np.float32 and out.shape == (2, 1)
    np.testing.assert_allclose(out[:, 0], [EXPECTED_A, EXPECTED_B], atol=0.01)


@pytest.mark.parametrize("batch", [1, 7, 1024])
def test_matches_onnxruntime(model, batch):
    x = realistic_batch(batch)
    (expected,) = ort.InferenceSession(str(MODEL_PATH)).run(None, {"features": x})
    got = model.predict({"features": x})["calories"]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-3)


def test_matches_onnx_reference(model):
    x = realistic_batch(64, seed=1)
    (expected,) = ReferenceEvaluator(str(MODEL_PATH)).run(None, {"features": x})
    np.testing.assert_allclose(model.predict({"features": x})["calories"], expected, atol=1e-3)


def test_extreme_inputs_stay_finite(model):
    x = np.array([[FP32_MAX] * 7, [-FP32_MAX] * 7, [0.0] * 7, [1e-45] * 7], dtype=np.float32)
    out = model.predict({"features": x})["calories"]
    assert np.isfinite(out).all()
    assert out.dtype == np.float32
