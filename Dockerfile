# syntax=docker/dockerfile:1.7
#
# Open Inference Protocol v2 (REST) server for the "calories" ONNX model.
#
# Runtime Python packages are limited to the course allowlist (fastapi, uvicorn,
# onnx) and their transitive dependencies, installed from a hash-locked
# requirements.txt (exported from uv.lock). pip itself is removed from the final
# image so the SBOM lists nothing else.

ARG PYTHON_VERSION=3.13
ARG UV_VERSION=0.9.8

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------- build stage
FROM python:${PYTHON_VERSION}-slim-trixie AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
 && uv pip install --python /opt/venv/bin/python --require-hashes --no-deps \
        -r /tmp/requirements.txt \
 # test suites and type stubs shipped inside wheels are dead weight at runtime
 && rm -rf /opt/venv/lib/python*/site-packages/numpy/_core/tests \
           /opt/venv/lib/python*/site-packages/numpy/*/tests \
           /opt/venv/lib/python*/site-packages/onnx/backend/test

# -------------------------------------------------------------- runtime stage
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime

LABEL org.opencontainers.image.title="calories-oip-server" \
      org.opencontainers.image.description="Open Inference Protocol v2 REST server for the calories-burned-predictor ONNX model" \
      org.opencontainers.image.licenses="MIT"

# Drop pip (and its bundled wheels) from the base image and add an unprivileged user.
RUN python -m pip uninstall --yes --quiet pip \
 && rm -rf /usr/local/lib/python*/ensurepip /root/.cache \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY --chown=root:root app ./app
COPY --chown=root:root models ./models

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # one BLAS thread per worker: parallelism comes from uvicorn worker processes
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MODEL_NAME=calories \
    MODEL_VERSION=1 \
    MODEL_PATH=/srv/models/calories/1/model.onnx \
    HOST=0.0.0.0 \
    PORT=8080 \
    WORKERS=4

USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/v2/health/ready' % os.environ.get('PORT', '8080'), timeout=2)"]

CMD ["python", "-m", "app"]
