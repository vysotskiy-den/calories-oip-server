"""FastAPI application implementing the Open Inference Protocol v2 (REST).

Spec: https://github.com/kserve/open-inference-protocol (rest_predict_v2.yaml).

Every error is returned as ``{"error": "<message>"}``:
400 invalid request, 404 unknown model/version/route, 405 wrong method,
413 body too large. A request that asks for stored features gets 503 when the
feature store is unavailable. A 500 would be a bug.
"""

import logging
import re
from typing import Annotated, Any

import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from . import __version__
from .config import Settings
from .features import FeatureStore, FeatureStoreError
from .middleware import BodySizeLimitMiddleware
from .runtime import InferenceError, OnnxModel
from .schemas import (
    ErrorResponse,
    InferenceResponse,
    MetadataTensor,
    ModelMetadataResponse,
    ModelReadyResponse,
    ServerLiveResponse,
    ServerMetadataResponse,
    ServerReadyResponse,
    build_request_schemas,
)

log = logging.getLogger("app")

SERVER_NAME = "calories-oip-server"
PLATFORM = "onnx"
USER_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")

_ERR = {"model": ErrorResponse}
NOT_FOUND = {404: {**_ERR, "description": "Unknown model or model version"}}
INFER_ERRORS = {
    400: {**_ERR, "description": "Malformed request or tensor that does not match the model"},
    **NOT_FOUND,
    413: {**_ERR, "description": "Request body is too large"},
    503: {**_ERR, "description": "The feature store is unavailable (`parameters.user_id` only)"},
}


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers=headers)


def _format_validation_errors(errors: list[dict[str, Any]]) -> str:
    parts = []
    for err in errors[:5]:
        if err.get("type") == "json_invalid":
            reason = (err.get("ctx") or {}).get("error", "invalid JSON")
            position = err.get("loc", ("body", "?"))[-1]
            parts.append(f"invalid JSON at position {position}: {reason}")
            continue
        loc = [str(p) for p in err.get("loc", ()) if p != "body"]
        # Drop pydantic's union-branch labels such as "list[...]" / "function-after[...]".
        loc = [p for p in loc if "[" not in p]
        where = ".".join(loc) or "body"
        parts.append(f"{where}: {err.get('msg', 'invalid value')}")
    if len(errors) > 5:
        parts.append(f"... and {len(errors) - 5} more error(s)")
    return "; ".join(parts)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    model = OnnxModel(settings.model_path)
    schemas = build_request_schemas(model, settings.max_batch_size)
    InferenceRequest = schemas.inference_request
    log.info(
        "loaded model %r version %s from %s: inputs=%s outputs=%s",
        settings.model_name,
        settings.model_version,
        settings.model_path,
        [(s.name, s.datatype, list(s.shape)) for s in model.inputs],
        [(s.name, s.datatype, list(s.shape)) for s in model.outputs],
    )

    app = FastAPI(
        title="Calories burned predictor — Open Inference Protocol v2",
        version=__version__,
        description=(
            "KServe Open Inference Protocol (v2) REST server for the "
            "[calories-burned-predictor]"
            "(https://huggingface.co/panchsan123/calories-burned-predictor) "
            f"ONNX model, served as `{settings.model_name}`."
        ),
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness"},
            {"name": "metadata", "description": "Server and model metadata"},
            {"name": "inference", "description": "Inference"},
        ],
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.state.model = model
    app.state.settings = settings

    model_metadata = ModelMetadataResponse(
        name=settings.model_name,
        versions=[settings.model_version],
        platform=PLATFORM,
        inputs=[
            MetadataTensor(name=s.name, datatype=s.datatype, shape=list(s.shape))
            for s in model.inputs
        ],
        outputs=[
            MetadataTensor(name=s.name, datatype=s.datatype, shape=list(s.shape))
            for s in model.outputs
        ],
        parameters={
            # Tells image versions apart: the model itself is the same file in all of them.
            "server_version": __version__,
            **{k: model.metadata[k] for k in ("source", "features") if k in model.metadata},
        },
    ).model_dump(exclude_none=True)
    outputs_by_name = {s.name: s for s in model.outputs}

    feature_store = None
    if settings.feature_db_host:
        feature_store = FeatureStore(
            settings.feature_db_host,
            settings.feature_db_port,
            settings.feature_db_password,
            schemas.feature_names,
        )

    def check_model(model_name: str, model_version: str | None = None) -> None:
        if model_name != settings.model_name:
            raise HTTPException(404, f"model '{model_name}' not found")
        if model_version is not None and model_version != settings.model_version:
            raise HTTPException(404, f"version '{model_version}' of model '{model_name}' not found")

    # ------------------------------------------------------------ error handlers

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(400, _format_validation_errors(list(exc.errors())))

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return _error(exc.status_code, detail, getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unexpected_error(_: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        log.exception("unhandled error", exc_info=exc)
        return _error(500, "internal server error")

    # ------------------------------------------------------------ health

    @app.get("/v2/health/live", tags=["health"], response_model=ServerLiveResponse)
    async def server_live() -> dict[str, bool]:
        """Server liveness: the process is up and serving HTTP."""
        return {"live": True}

    @app.get("/v2/health/ready", tags=["health"], response_model=ServerReadyResponse)
    async def server_ready() -> dict[str, bool]:
        """Server readiness: the model is loaded (it is loaded before the server starts)."""
        return {"ready": True}

    @app.get(
        "/v2/models/{model_name}/ready",
        tags=["health"],
        response_model=ModelReadyResponse,
        responses=NOT_FOUND,
    )
    async def model_ready(model_name: str) -> dict[str, Any]:
        """Model readiness."""
        check_model(model_name)
        return {"name": model_name, "ready": True}

    @app.get(
        "/v2/models/{model_name}/versions/{model_version}/ready",
        tags=["health"],
        response_model=ModelReadyResponse,
        responses=NOT_FOUND,
    )
    async def model_version_ready(model_name: str, model_version: str) -> dict[str, Any]:
        """Readiness of a specific model version."""
        check_model(model_name, model_version)
        return {"name": model_name, "ready": True}

    # ------------------------------------------------------------ metadata

    @app.get("/v2", tags=["metadata"], response_model=ServerMetadataResponse)
    async def server_metadata() -> dict[str, Any]:
        """Server metadata."""
        return {"name": SERVER_NAME, "version": __version__, "extensions": []}

    @app.get(
        "/v2/models/{model_name}",
        tags=["metadata"],
        response_model=ModelMetadataResponse,
        response_model_exclude_none=True,
        responses=NOT_FOUND,
    )
    async def model_metadata_endpoint(model_name: str) -> JSONResponse:
        """Model metadata: the exact input/output tensor signature."""
        check_model(model_name)
        return JSONResponse(model_metadata)

    @app.get(
        "/v2/models/{model_name}/versions/{model_version}",
        tags=["metadata"],
        response_model=ModelMetadataResponse,
        response_model_exclude_none=True,
        responses=NOT_FOUND,
    )
    async def model_version_metadata(model_name: str, model_version: str) -> JSONResponse:
        """Metadata of a specific model version."""
        check_model(model_name, model_version)
        return JSONResponse(model_metadata)

    # ------------------------------------------------------------ inference

    async def apply_stored_features(user_id: Any, feeds: dict[str, np.ndarray]) -> None:
        """Overwrite the columns of the input tensor that the store has values for."""
        if not isinstance(user_id, str) or not USER_ID.fullmatch(user_id):
            raise HTTPException(400, f"parameters.user_id must match {USER_ID.pattern}")
        if feature_store is None:
            raise HTTPException(400, "parameters.user_id: the feature store is not configured")
        try:
            stored = await feature_store.get(user_id)
        except FeatureStoreError as exc:
            log.warning("feature lookup failed: %s", exc)
            raise HTTPException(503, str(exc)) from exc
        if stored is None:
            raise HTTPException(404, f"no stored features for user '{user_id}'")
        (tensor,) = feeds.values()
        for name, value in stored.items():
            tensor[:, schemas.feature_names.index(name)] = value

    async def run_inference(request: Any) -> JSONResponse:
        feeds = {tensor.name: tensor.to_numpy() for tensor in request.inputs}
        if request.parameters and "user_id" in request.parameters:
            await apply_stored_features(request.parameters["user_id"], feeds)
        try:
            results = model.predict(feeds)
        except InferenceError as exc:
            raise HTTPException(400, str(exc)) from exc

        if request.outputs:
            wanted = list(dict.fromkeys(o.name for o in request.outputs))
        else:
            wanted = list(outputs_by_name)
        response: dict[str, Any] = {
            "model_name": settings.model_name,
            "model_version": settings.model_version,
        }
        if request.id is not None:
            response["id"] = request.id
        response["outputs"] = [
            {
                "name": name,
                "datatype": outputs_by_name[name].datatype,
                "shape": list(results[name].shape),
                "data": results[name].ravel().tolist(),
            }
            for name in wanted
        ]
        return JSONResponse(response)

    @app.post(
        "/v2/models/{model_name}/infer",
        tags=["inference"],
        response_model=InferenceResponse,
        response_model_exclude_none=True,
        responses=INFER_ERRORS,
    )
    async def infer(
        model_name: str,
        request: Annotated[InferenceRequest, Body()],  # type: ignore[valid-type]
    ) -> JSONResponse:
        """Run inference. Input `data` may be flat (row-major) or nested (one list per row).

        `parameters.user_id` takes the features stored for that user from the feature store.
        """
        check_model(model_name)
        return await run_inference(request)

    @app.post(
        "/v2/models/{model_name}/versions/{model_version}/infer",
        tags=["inference"],
        response_model=InferenceResponse,
        response_model_exclude_none=True,
        responses=INFER_ERRORS,
    )
    async def infer_version(
        model_name: str,
        model_version: str,
        request: Annotated[InferenceRequest, Body()],  # type: ignore[valid-type]
    ) -> JSONResponse:
        """Run inference on a specific model version."""
        check_model(model_name, model_version)
        return await run_inference(request)

    app.openapi = lambda: _openapi(app, settings)  # type: ignore[method-assign]
    return app


def _openapi(app: FastAPI, settings: Settings) -> dict[str, Any]:
    """OpenAPI document tuned to what the server really does.

    * validation errors are 400 ``ErrorResponse`` (OIP), not FastAPI's 422;
    * path parameters list the only model name / version that exist.
    """
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
        tags=app.openapi_tags,
    )
    components = schema.get("components", {}).get("schemas", {})
    components.pop("HTTPValidationError", None)
    components.pop("ValidationError", None)
    error_ref = {"$ref": "#/components/schemas/ErrorResponse"}
    components.setdefault("ErrorResponse", jsonable_encoder(ErrorResponse.model_json_schema()))
    enums = {"model_name": [settings.model_name], "model_version": [settings.model_version]}

    for path_item in schema.get("paths", {}).values():
        for operation in path_item.values():
            responses = operation.get("responses", {})
            if "422" in responses:
                del responses["422"]
                responses.setdefault(
                    "400",
                    {
                        "description": "Malformed request",
                        "content": {"application/json": {"schema": error_ref}},
                    },
                )
            for param in operation.get("parameters", []):
                if param.get("in") == "path" and param["name"] in enums:
                    param["schema"]["enum"] = enums[param["name"]]
    app.openapi_schema = schema
    return schema
