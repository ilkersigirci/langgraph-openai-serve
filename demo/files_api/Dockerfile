# syntax=docker/dockerfile:1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e

ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9

ARG PUID=1000
ARG PGID=1000

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS python

ARG PUID
ARG PGID

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# media-types adds /etc/mime.types, which Python's mimetypes reads to label
# unlabelled uploads; its built-in table lacks Office and OpenDocument types.
RUN apt-get update \
    && apt-get install -y --no-install-recommends media-types \
    && rm -rf /var/lib/apt/lists/*

# ADD would create the tessdata directory with its file's mode.
RUN groupadd --gid "$PGID" app \
    && useradd --uid "$PUID" --gid "$PGID" --create-home \
        --shell /usr/sbin/nologin app \
    && mkdir -p /usr/local/share/tessdata

# xberg's bundled Tesseract OCRs pages without a text layer. Without this
# language data it would download it, and PaddleOCR models, on first use.
ADD --chmod=644 \
    --checksum=sha256:7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2 \
    https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/eng.traineddata \
    /usr/local/share/tessdata/eng.traineddata

ENV TESSDATA_PREFIX=/usr/local/share/tessdata

CMD ["lgos-files-api"]

FROM python AS dependencies

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-default-groups

FROM dependencies AS development

COPY . /app

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups

USER app

FROM dependencies AS production-build

COPY . /app

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable \
    && uv pip check --python /app/.venv/bin/python

FROM python AS production

COPY --from=production-build /app/.venv /app/.venv

USER app
