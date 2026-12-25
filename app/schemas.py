"""Pydantic models for the Open Inference Protocol (v2) REST API.

The request models are generated from the loaded model's signature, so the
OpenAPI document (``/openapi.json``) describes the *exact* tensors the model
accepts: input name, datatype, shape ``[batch, features]`` and bounds on values.
Everything the JSON schema can express is enforced by Pydantic in strict mode;
the only cross-field rule it cannot express (``data`` length must match
``shape``) is checked by a model validator and also reported as HTTP 400.

Note: this module intentionally does not use ``from __future__ import
annotations`` because the request models are defined inside a factory function.
"""

import json
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    Tag,
    model_validator,
)

from .runtime import FP32_MAX, OnnxModel, TensorSpec

# A JSON number that fits into float32: no NaN/Infinity, no booleans or strings.
FP32Value = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-FP32_MAX, le=FP32_MAX)]
FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
ParameterValue = Union[StrictStr, StrictBool, StrictInt, FiniteFloat]  # noqa: UP007
Parameters = dict[StrictStr, ParameterValue]


# --------------------------------------------------------------------- responses


class ErrorResponse(BaseModel):
    error: str = Field(description="Human-readable description of what went wrong.")


class ServerLiveResponse(BaseModel):
    live: bool


class ServerReadyResponse(BaseModel):
    ready: bool


class ModelReadyResponse(BaseModel):
    name: str
    ready: bool


class ServerMetadataResponse(BaseModel):
    name: str
    version: str
    extensions: list[str]


class MetadataTensor(BaseModel):
    name: str
    datatype: str
    shape: list[int] = Field(description="-1 marks a variable-size (batch) dimension.")


class ModelMetadataResponse(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[MetadataTensor]
    outputs: list[MetadataTensor]
    parameters: dict[str, str] | None = None


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    parameters: Parameters | None = None
    data: list[float] = Field(description="Tensor contents, flattened in row-major order.")


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str | None = None
    id: str | None = None
    parameters: Parameters | None = None
    outputs: list[ResponseOutput]


# ---------------------------------------------------------------------- requests


def _data_layout(value: Any) -> str:
    """Pick the union branch for ``data`` so errors come from one branch only."""
    if isinstance(value, list) and value and isinstance(value[0], list):
        return "nested"
    return "flat"


@dataclass(frozen=True)
class RequestSchemas:
    """Request models built for one concrete model signature."""

    inference_request: type[BaseModel]
    input_models: dict[str, type[BaseModel]]
    feature_names: list[str]


def _input_model(
    spec: TensorSpec, max_batch_size: int, feature_names: list[str]
) -> type[BaseModel]:
    width = spec.row_size
    feature_doc = ""
    if len(feature_names) == width:
        feature_doc = " Columns: " + ", ".join(feature_names) + "."

    Row = Annotated[list[FP32Value], Field(min_length=width, max_length=width)]
    FlatData = Annotated[
        list[FP32Value],
        Field(
            min_length=width,
            max_length=width * max_batch_size,
            title="Flat data",
            description=f"Row-major flattened tensor: shape[0] * {width} numbers.",
        ),
    ]
    NestedData = Annotated[
        list[Row],
        Field(
            min_length=1,
            max_length=max_batch_size,
            title="Nested data",
            description=f"One list of {width} numbers per row: shape[0] rows.",
        ),
    ]
    BatchDim = Annotated[int, Field(strict=True, ge=1, le=max_batch_size)]
    Shape = tuple[BatchDim, Literal[width]]

    class InferenceRequestInput(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "description": (
                    f"Input tensor '{spec.name}': {spec.datatype}, shape "
                    f"[batch, {width}] with 1 <= batch <= {max_batch_size}.{feature_doc}"
                )
            },
        )

        name: Literal[spec.name]  # type: ignore[valid-type]
        shape: Shape = Field(description=f"[batch, {width}]")  # type: ignore[valid-type]
        datatype: Literal[spec.datatype]  # type: ignore[valid-type]
        parameters: Parameters | None = None
        data: Annotated[
            Union[  # noqa: UP007
                Annotated[FlatData, Tag("flat")],  # type: ignore[valid-type]
                Annotated[NestedData, Tag("nested")],  # type: ignore[valid-type]
            ],
            Discriminator(_data_layout),
        ]

        @model_validator(mode="after")
        def _data_matches_shape(self) -> "InferenceRequestInput":
            batch = self.shape[0]
            nested = bool(self.data) and isinstance(self.data[0], list)
            if nested and len(self.data) != batch:
                raise ValueError(
                    f"shape {list(self.shape)} expects {batch} rows of {width} values, "
                    f"got {len(self.data)} rows"
                )
            if not nested and len(self.data) != batch * width:
                raise ValueError(
                    f"shape {list(self.shape)} expects {batch * width} values, got {len(self.data)}"
                )
            return self

        def to_numpy(self) -> np.ndarray:
            return np.asarray(self.data, dtype=spec.dtype).reshape(self.shape)

    return InferenceRequestInput


def build_request_schemas(model: OnnxModel, max_batch_size: int) -> RequestSchemas:
    try:
        feature_names = list(json.loads(model.metadata.get("features", "[]")))
    except ValueError:
        feature_names = []
    input_models = {
        spec.name: _input_model(spec, max_batch_size, feature_names) for spec in model.inputs
    }
    n_inputs = len(input_models)
    if n_inputs == 1:
        (InputItem,) = input_models.values()
    else:
        InputItem = Annotated[  # type: ignore[misc]
            Union[tuple(input_models.values())],  # noqa: UP007
            Field(discriminator="name"),
        ]
    output_names = tuple(spec.name for spec in model.outputs)

    class InferenceRequestOutput(BaseModel):
        name: Literal[output_names]  # type: ignore[valid-type]
        parameters: Parameters | None = None

    class InferenceRequest(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "examples": [_example_request(model)],
            },
        )

        id: StrictStr | None = Field(
            default=None, description="Optional request id, echoed in the response."
        )
        parameters: Parameters | None = None
        inputs: Annotated[
            list[InputItem],  # type: ignore[valid-type]
            Field(min_length=n_inputs, max_length=n_inputs),
        ]
        outputs: (
            Annotated[
                list[InferenceRequestOutput],
                Field(max_length=16, description="Outputs to return; all of them if omitted."),
            ]
            | None
        ) = None

        @model_validator(mode="after")
        def _inputs_complete(self) -> "InferenceRequest":
            names = [t.name for t in self.inputs]
            if len(set(names)) != len(names):
                raise ValueError("each input must be given exactly once")
            batches = {t.shape[0] for t in self.inputs}
            if len(batches) > 1:
                raise ValueError("all inputs must have the same batch size")
            return self

    return RequestSchemas(InferenceRequest, input_models, feature_names)


def _example_request(model: OnnxModel) -> dict[str, Any]:
    if [s.name for s in model.inputs] == ["features"] and model.inputs[0].row_size == 7:
        data = [1, 28, 175, 72, 30, 145, 40.5, 0, 45, 160, 60, 10, 90, 39.5]
    else:
        data = [0.0] * (2 * model.inputs[0].row_size)
    return {
        "id": "example-1",
        "inputs": [
            {
                "name": spec.name,
                "shape": [2, spec.row_size],
                "datatype": spec.datatype,
                "data": data if len(data) == 2 * spec.row_size else [0.0] * 2 * spec.row_size,
            }
            for spec in model.inputs
        ],
    }
