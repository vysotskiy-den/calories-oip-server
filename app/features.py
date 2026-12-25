"""Online feature store: per-user features kept in Redis.

A request that carries ``parameters.user_id`` gets the matching columns of its
input tensor replaced with the values stored under ``features:<user_id>`` as a
JSON object, e.g. ``{"Gender": 1, "Age": 28, "Height": 175, "Weight": 72}``.

The image is limited to the course dependency allowlist, which has no Redis
client, so the two commands needed (AUTH and GET) are spoken over RESP directly:
https://redis.io/docs/latest/develop/reference/protocol-spec/
"""

from __future__ import annotations

import asyncio
import json

from .runtime import FP32_MAX

KEY_PREFIX = "features:"
MAX_VALUE_BYTES = 64 * 1024


class FeatureStoreError(RuntimeError):
    """The feature store is unreachable or returned something unusable."""


def _encode(*args: str) -> bytes:
    parts = [b"*%d\r\n" % len(args)]
    for arg in args:
        raw = arg.encode()
        parts.append(b"$%d\r\n%s\r\n" % (len(raw), raw))
    return b"".join(parts)


async def _read_reply(reader: asyncio.StreamReader) -> bytes | None:
    """Read a simple-string, error or bulk-string reply (all that AUTH/GET return)."""
    line = await reader.readline()
    if not line.endswith(b"\r\n"):
        raise FeatureStoreError("connection closed by the feature store")
    kind, rest = line[:1], line[1:-2]
    if kind == b"+":
        return rest
    if kind == b"-":
        # Only the error code (WRONGPASS, NOAUTH, ...): enough to diagnose, nothing to leak.
        code = rest.split(b" ", 1)[0].decode("ascii", "replace")
        raise FeatureStoreError(f"feature store replied with {code}")
    if kind == b"$":
        length = int(rest)
        if length == -1:
            return None
        if not 0 <= length <= MAX_VALUE_BYTES:
            raise FeatureStoreError("feature value is too large")
        return (await reader.readexactly(length + 2))[:-2]
    raise FeatureStoreError("unexpected reply from the feature store")


class FeatureStore:
    """Reads features from Redis, one short-lived connection per lookup."""

    def __init__(
        self,
        host: str,
        port: int,
        password: str | None,
        feature_names: list[str],
        timeout: float = 1.0,
    ) -> None:
        self._host = host
        self._port = port
        self._password = password
        self._feature_names = frozenset(feature_names)
        self._timeout = timeout

    async def get(self, user_id: str) -> dict[str, float] | None:
        """Features of ``user_id``, or ``None`` if the store does not know the user."""
        try:
            async with asyncio.timeout(self._timeout):
                raw = await self._fetch(KEY_PREFIX + user_id)
        except TimeoutError as exc:
            raise FeatureStoreError("feature store timed out") from exc
        except (OSError, EOFError, ValueError) as exc:
            raise FeatureStoreError(f"feature store is unavailable: {type(exc).__name__}") from exc
        return None if raw is None else self._parse(raw)

    async def _fetch(self, key: str) -> bytes | None:
        reader, writer = await asyncio.open_connection(self._host, self._port)
        try:
            if self._password:
                writer.write(_encode("AUTH", self._password))
                await writer.drain()
                await _read_reply(reader)
            writer.write(_encode("GET", key))
            await writer.drain()
            return await _read_reply(reader)
        finally:
            writer.close()

    def _parse(self, raw: bytes) -> dict[str, float]:
        try:
            values = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise FeatureStoreError("stored features are not valid JSON") from exc
        if not isinstance(values, dict) or not values:
            raise FeatureStoreError("stored features are not a non-empty JSON object")
        features: dict[str, float] = {}
        for name, value in values.items():
            if name not in self._feature_names:
                raise FeatureStoreError(f"stored feature {name!r} is not a model feature")
            is_number = isinstance(value, int | float) and not isinstance(value, bool)
            if not is_number or not abs(value) <= FP32_MAX:
                raise FeatureStoreError(f"stored feature {name!r} is not a finite FP32 number")
            features[name] = float(value)
        return features
