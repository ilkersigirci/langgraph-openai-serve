# syntax=docker/dockerfile:1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e

ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9

ARG PUID=1000
ARG PGID=1000

# The development Compose model overrides this fallback with the repository
# checkout as the "lgos" named build context.
FROM scratch AS lgos

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS python

ARG PUID
ARG PGID

# `lgos worker` serves Hatchet's /health on port 8001; `lgos serve` ignores it.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UVICORN_HOST=0.0.0.0 \
    HATCHET_CLIENT_WORKER_HEALTHCHECK_ENABLED=true \
    LGOS_REGISTRY=lgos_demo_api.registry:open_registry

WORKDIR /app

RUN groupadd --gid "$PGID" app \
    && useradd --uid "$PUID" --gid "$PGID" --create-home \
        --shell /usr/sbin/nologin app

CMD ["lgos", "serve"]

FROM python AS dependencies

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project \
        --no-install-package langgraph-openai-serve \
        --no-default-groups

FROM dependencies AS development

COPY . /app

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups \
        --no-install-package langgraph-openai-serve

COPY --from=lgos pyproject.toml README.md LICENSE /workspace/langgraph-openai-serve/
COPY --from=lgos src /workspace/langgraph-openai-serve/src

# The checkout intentionally keeps its local-only 0.0.1 version. CI verifies
# the editable source path instead of comparing it with the published range.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
        --python /app/.venv/bin/python \
        --editable "/workspace/langgraph-openai-serve[server]"

USER app

FROM dependencies AS production-build

ARG LGOS_WHEEL

COPY . /app

# Release builds inject the wheel made from the tagged LGOS checkout. Ordinary
# standalone builds keep using the registry package recorded in uv.lock.
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$LGOS_WHEEL" ]; then \
        uv sync --locked --no-default-groups --no-editable \
            --no-install-package langgraph-openai-serve \
        && uv pip install --python /app/.venv/bin/python --no-deps \
            "/app/dist/$LGOS_WHEEL"; \
    else \
        uv sync --locked --no-default-groups --no-editable; \
    fi \
    && uv pip check --python /app/.venv/bin/python

FROM python AS production

COPY --from=production-build /app/.venv /app/.venv

USER app
