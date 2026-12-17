# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9
FROM scratch AS lgos
FROM ${UV_IMAGE} AS uv
FROM ${PYTHON_IMAGE} AS base
ARG PUID=1000
ARG PGID=1000
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UVICORN_HOST=0.0.0.0 LGOS_REGISTRY=lgos_api_coding_agent.registry:create_registry \
    LGOS_APP_PACKAGE=lgos-api-coding-agent
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates curl git ripgrep \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid "$PGID" app \
    && useradd --uid "$PUID" --gid "$PGID" --create-home --shell /bin/bash app \
    && mkdir /workspace \
    && chown app:app /workspace
COPY --from=uv /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-default-groups
COPY src /app/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups
CMD ["lgos", "serve"]

FROM base AS development
COPY --from=lgos pyproject.toml README.md LICENSE /opt/langgraph-openai-serve/
COPY --from=lgos src /opt/langgraph-openai-serve/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --editable "/opt/langgraph-openai-serve[server]"
USER app

FROM base AS production
USER app
