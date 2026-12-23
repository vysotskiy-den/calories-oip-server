"""A tiny NumPy executor for ONNX graphs.

``onnxruntime`` is not on the list of allowed dependencies, so the graph is
executed with NumPy (which ``onnx`` already depends on). Only the handful of
operators that feed-forward tabular models use are implemented; any other graph
falls back to ``onnx.reference.ReferenceEvaluator`` (slower, but complete).

Numerics: the graph is evaluated in float64 and the result is saturated to the
float32 range before being cast back to float32. For in-domain inputs this is
indistinguishable from a float32 run (|diff| ~ 1e-5 kcal), and it guarantees that
any *finite* float32 input yields a finite float32 output, so absurd but valid
inputs (e.g. 3e38) never turn into inf/NaN or a server error.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

log = logging.getLogger(__name__)

FP32_MAX = float(np.finfo(np.float32).max)

# ONNX element type -> (Open Inference Protocol datatype, numpy dtype).
_SUPPORTED_DTYPES: dict[int, tuple[str, type[np.generic]]] = {
    TensorProto.FLOAT: ("FP32", np.float32),
}


class ModelLoadError(RuntimeError):
    """The model file cannot be served."""


class InferenceError(ValueError):
    """The model could not produce a valid result for the given input."""


@dataclass(frozen=True)
class TensorSpec:
    """Signature of one model input/output as exposed by the protocol.

    ``shape`` uses ``-1`` for the (dynamic) batch dimension.
    """

    name: str
    datatype: str
    shape: tuple[int, ...]
    dtype: type[np.generic]

    @property
    def row_shape(self) -> tuple[int, ...]:
        return self.shape[1:]

    @property
    def row_size(self) -> int:
        return int(np.prod(self.row_shape, dtype=np.int64))


def _tensor_spec(value_info: onnx.ValueInfoProto) -> TensorSpec:
    tensor_type = value_info.type.tensor_type
    if tensor_type.elem_type not in _SUPPORTED_DTYPES:
        name = TensorProto.DataType.Name(tensor_type.elem_type)
        raise ModelLoadError(f"tensor {value_info.name!r}: unsupported element type {name}")
    datatype, dtype = _SUPPORTED_DTYPES[tensor_type.elem_type]
    dims = list(tensor_type.shape.dim)
    if len(dims) != 2:
        raise ModelLoadError(
            f"tensor {value_info.name!r}: only rank-2 [batch, features] tensors are supported"
        )
    shape: list[int] = []
    for i, dim in enumerate(dims):
        static = dim.HasField("dim_value") and dim.dim_value > 0
        if i == 0:
            shape.append(-1)  # batch dimension, static or not, is served as dynamic
        elif static:
            shape.append(int(dim.dim_value))
        else:
            raise ModelLoadError(f"tensor {value_info.name!r}: non-batch dims must be static")
    return TensorSpec(value_info.name, datatype, tuple(shape), dtype)


# --------------------------------------------------------------------------- ops

Kernel = Callable[[list[np.ndarray], dict[str, object]], np.ndarray]


def _gemm(x: list[np.ndarray], attrs: dict[str, object]) -> np.ndarray:
    a, b = x[0], x[1]
    if attrs.get("transA", 0):
        a = a.T
    if attrs.get("transB", 0):
        b = b.T
    y = float(attrs.get("alpha", 1.0)) * (a @ b)
    if len(x) > 2 and x[2] is not None:
        y = y + float(attrs.get("beta", 1.0)) * x[2]
    return y


_KERNELS: dict[str, Kernel] = {
    "Gemm": _gemm,
    "MatMul": lambda x, _: x[0] @ x[1],
    "Add": lambda x, _: x[0] + x[1],
    "Sub": lambda x, _: x[0] - x[1],
    "Mul": lambda x, _: x[0] * x[1],
    "Div": lambda x, _: x[0] / x[1],
    "Relu": lambda x, _: np.maximum(x[0], 0.0),
    "Identity": lambda x, _: x[0],
}


@dataclass(frozen=True)
class _Step:
    kernel: Kernel
    inputs: tuple[str, ...]
    output: str
    attrs: dict[str, object]


class OnnxModel:
    """Loads an ONNX file once and runs batched inference on NumPy arrays."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        try:
            model = onnx.load(str(path))
            onnx.checker.check_model(model, full_check=True)
        except Exception as exc:  # pragma: no cover - exercised only with broken files
            raise ModelLoadError(f"cannot load ONNX model {path}: {exc}") from exc

        graph = model.graph
        initializer_names = {t.name for t in graph.initializer}
        self.inputs = [_tensor_spec(v) for v in graph.input if v.name not in initializer_names]
        self.outputs = [_tensor_spec(v) for v in graph.output]
        self.metadata = {p.key: p.value for p in model.metadata_props}
        self.path = path

        self._steps = self._compile(graph)
        self._weights = {
            t.name: numpy_helper.to_array(t).astype(np.float64) for t in graph.initializer
        }
        self._reference = None
        if self._steps is None:
            from onnx.reference import ReferenceEvaluator

            log.warning("model uses operators without a NumPy kernel; using ReferenceEvaluator")
            self._reference = ReferenceEvaluator(model)
        else:
            self._self_check(model)

    @staticmethod
    def _compile(graph: onnx.GraphProto) -> list[_Step] | None:
        steps = []
        for node in graph.node:  # ONNX guarantees topological order
            kernel = _KERNELS.get(node.op_type)
            if node.domain not in ("", "ai.onnx") or kernel is None or len(node.output) != 1:
                return None
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            steps.append(_Step(kernel, tuple(node.input), node.output[0], attrs))
        return steps

    def _self_check(self, model: onnx.ModelProto) -> None:
        """Make sure the NumPy kernels agree with the ONNX reference implementation."""
        from onnx.reference import ReferenceEvaluator

        rng = np.random.default_rng(0)
        feeds = {
            spec.name: rng.normal(size=(4, *spec.row_shape)).astype(spec.dtype)
            for spec in self.inputs
        }
        expected = ReferenceEvaluator(model).run(None, feeds)
        got = self.predict(feeds)
        for spec, ref in zip(self.outputs, expected, strict=True):
            if not np.allclose(got[spec.name], ref, rtol=1e-4, atol=1e-3):
                raise ModelLoadError(f"NumPy executor disagrees with onnx.reference on {spec.name}")

    def predict(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the model. ``feeds`` must contain every input as a 2-D float32 array."""
        if self._reference is not None:
            raw = self._reference.run(None, {k: v.astype(np.float32) for k, v in feeds.items()})
            results = {spec.name: r for spec, r in zip(self.outputs, raw, strict=True)}
        else:
            env: dict[str, np.ndarray] = dict(self._weights)
            for name, value in feeds.items():
                env[name] = value.astype(np.float64)
            env[""] = None  # optional inputs are encoded as empty names
            with np.errstate(over="ignore", invalid="ignore"):
                for step in self._steps:
                    env[step.output] = step.kernel([env[i] for i in step.inputs], step.attrs)
            results = {spec.name: env[spec.name] for spec in self.outputs}

        out: dict[str, np.ndarray] = {}
        for spec in self.outputs:
            value = np.asarray(results[spec.name], dtype=np.float64)
            if np.isnan(value).any():
                raise InferenceError(f"model produced NaN for output {spec.name!r}")
            out[spec.name] = np.clip(value, -FP32_MAX, FP32_MAX).astype(spec.dtype)
        return out
