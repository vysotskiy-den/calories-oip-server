"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "calories" / "1" / "model.onnx"
)


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model_name: str = "calories"
    model_version: str = "1"
    model_path: Path = _DEFAULT_MODEL_PATH
    max_batch_size: int = 1024
    max_body_bytes: int = 1024 * 1024
    # Online feature store (Redis); lookups are disabled while the host is not set.
    feature_db_host: str | None = None
    feature_db_port: int = 6379
    feature_db_password: str | None = field(default=None, repr=False)
    # Server process settings (used by ``python -m app``).
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    log_level: str = "info"
    access_log: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_name=os.environ.get("MODEL_NAME", cls.model_name),
            model_version=os.environ.get("MODEL_VERSION", cls.model_version),
            model_path=Path(os.environ.get("MODEL_PATH", str(cls.model_path))),
            max_batch_size=_int_env("MAX_BATCH_SIZE", cls.max_batch_size),
            max_body_bytes=_int_env("MAX_BODY_BYTES", cls.max_body_bytes),
            feature_db_host=os.environ.get("FEATURE_DB_HOST") or None,
            feature_db_port=_int_env("FEATURE_DB_PORT", cls.feature_db_port),
            feature_db_password=os.environ.get("FEATURE_DB_PASSWORD") or None,
            host=os.environ.get("HOST", cls.host),
            port=_int_env("PORT", cls.port),
            workers=_int_env("WORKERS", cls.workers),
            log_level=os.environ.get("LOG_LEVEL", cls.log_level).lower(),
            access_log=_bool_env("ACCESS_LOG", cls.access_log),
        )
