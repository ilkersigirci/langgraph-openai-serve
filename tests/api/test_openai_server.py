import re
from urllib.parse import urljoin

import pytest
from fastapi import FastAPI
from httpx2 import ASGITransport, AsyncClient, Response
from pydantic import ValidationError
from starlette import status

from langgraph_openai_serve import (
    GraphRegistry,
    LanggraphOpenaiServe,
    openai_server,
)
from langgraph_openai_serve.core.settings import Settings
from tests.graph.support.telemetry import Telemetry


def _bind_test_app(
    graph_registry: GraphRegistry,
    *,
    prefix: str | None = None,
) -> FastAPI:
    return (
        LanggraphOpenaiServe(
            registry=graph_registry,
        )
        .bind_openai_api(prefix=prefix)
        .app
    )


async def _get(app: FastAPI, path: str) -> Response:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path)


async def test_mounted_api_reports_its_host_release(
    graph_registry: GraphRegistry,
) -> None:
    app = FastAPI(version="2.7.1")
    LanggraphOpenaiServe(registry=graph_registry, app=app).bind_openai_api()

    assert (await _get(app, "/v1/version")).json() == {"version": "2.7.1"}


async def test_bind_openai_api_uses_settings_prefix_by_default(
    graph_registry: GraphRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        openai_server, "settings", Settings(OPENAI_API_PREFIX="/openai/v1")
    )

    app = _bind_test_app(graph_registry)

    response = await _get(app, "/openai/v1/models")

    assert response.status_code == status.HTTP_200_OK


async def test_bind_openai_api_explicit_prefix_overrides_settings(
    graph_registry: GraphRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        openai_server, "settings", Settings(OPENAI_API_PREFIX="/openai/v1")
    )

    app = _bind_test_app(graph_registry, prefix="/v1")

    configured_response = await _get(app, "/v1/models")
    settings_response = await _get(app, "/openai/v1/models")

    assert configured_response.status_code == status.HTTP_200_OK
    assert settings_response.status_code == status.HTTP_404_NOT_FOUND


async def test_bind_openai_api_normalizes_explicit_prefix(
    graph_registry: GraphRegistry,
) -> None:
    app = _bind_test_app(graph_registry, prefix="/openai/v1/")

    response = await _get(app, "/openai/v1/models")

    assert response.status_code == status.HTTP_200_OK


def test_bind_openai_api_rejects_invalid_explicit_prefix(
    graph_registry: GraphRegistry,
) -> None:
    server = LanggraphOpenaiServe(registry=graph_registry)

    with pytest.raises(ValueError, match="OPENAI_API_PREFIX must start with '/'"):
        server.bind_openai_api(prefix="openai/v1")


def test_openai_app_is_available_after_binding(
    graph_registry: GraphRegistry,
) -> None:
    server = LanggraphOpenaiServe(registry=graph_registry)

    with pytest.raises(RuntimeError, match="OpenAI API is not bound"):
        _ = server.openai_app

    server.bind_openai_api()

    assert isinstance(server.openai_app, FastAPI)
    assert server.openai_app is not server.app


@pytest.mark.parametrize(
    ("enabled", "expected_status"),
    [
        pytest.param(False, status.HTTP_404_NOT_FOUND, id="disabled"),
        pytest.param(True, status.HTTP_200_OK, id="enabled"),
    ],
)
async def test_openai_api_docs_visibility_follows_settings(
    graph_registry: GraphRegistry,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    expected_status: int,
) -> None:
    monkeypatch.setattr(
        openai_server, "settings", Settings(OPENAI_API_DOCS_ENABLED=enabled)
    )
    app = _bind_test_app(graph_registry, prefix="/v1")

    responses = [
        await _get(app, "/v1/docs"),
        await _get(app, "/v1/docs/swagger"),
        await _get(app, "/v1/redoc"),
        await _get(app, "/v1/openapi.json"),
    ]

    assert [response.status_code for response in responses] == [expected_status] * 4


async def test_docs_page_finds_the_schema_under_the_mount_prefix(
    graph_registry: GraphRegistry,
) -> None:
    app = _bind_test_app(graph_registry, prefix="/openai/v1")

    page = await _get(app, "/openai/v1/docs")
    schema_url = re.search(r'"url": "([^"]+)"', page.text)

    assert schema_url is not None
    schema = await _get(app, urljoin("/openai/v1/docs", schema_url[1]))
    assert schema.json()["servers"] == [{"url": "/openai/v1"}]


@pytest.mark.parametrize("path", ["/responses", "/chat/completions"])
async def test_documented_example_requests_work_unchanged(
    graph_registry: GraphRegistry,
    path: str,
) -> None:
    app = _bind_test_app(graph_registry, prefix="/v1")
    schema = (await _get(app, "/v1/openapi.json")).json()
    body = schema["paths"][path]["post"]["requestBody"]["content"]["application/json"]

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        responses = [
            await client.post(f"/v1{path}", json=example["value"])
            for example in body["examples"].values()
        ]

    text, streaming = responses
    assert text.status_code == streaming.status_code == status.HTTP_200_OK
    assert text.headers["content-type"] == "application/json"
    assert streaming.headers["content-type"].startswith("text/event-stream")


async def test_schema_documents_the_openai_error_envelope(
    graph_registry: GraphRegistry,
) -> None:
    app = _bind_test_app(graph_registry, prefix="/v1")
    schema = (await _get(app, "/v1/openapi.json")).json()

    documented = schema["paths"]["/responses"]["post"]["responses"]
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        rejected = await client.post("/v1/responses", json={})

    assert documented.keys() == {"200", "4XX"}
    name = documented["4XX"]["content"]["application/json"]["schema"]["$ref"]
    envelope = schema["components"]["schemas"][name.rsplit("/", 1)[1]]
    assert rejected.status_code == status.HTTP_400_BAD_REQUEST
    assert rejected.json().keys() == envelope["properties"].keys()


async def test_openai_api_schema_describes_mounted_api(
    graph_registry: GraphRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        openai_server, "settings", Settings(OPENAI_API_DOCS_ENABLED=True)
    )
    app = _bind_test_app(graph_registry, prefix="/v1")

    openapi_response = await _get(app, "/v1/openapi.json")

    assert openapi_response.status_code == status.HTTP_200_OK
    schema = openapi_response.json()
    assert "/models" in schema["paths"]
    assert "/models/{model}" in schema["paths"]
    assert schema["servers"] == [{"url": "/v1"}]


async def test_openai_api_schema_documents_the_bearer_key_without_requiring_it(
    graph_registry: GraphRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        openai_server, "settings", Settings(OPENAI_API_DOCS_ENABLED=True)
    )
    app = _bind_test_app(graph_registry, prefix="/v1")

    schema = (await _get(app, "/v1/openapi.json")).json()
    (scheme,) = schema["components"]["securitySchemes"].values()

    assert (scheme["type"], scheme["scheme"]) == ("http", "bearer")
    assert schema["paths"]["/responses"]["post"]["security"]
    assert (await _get(app, "/v1/models")).status_code == status.HTTP_200_OK


async def test_mounted_api_leaves_http_telemetry_to_the_host(
    graph_registry: GraphRegistry,
    telemetry: Telemetry,
) -> None:
    host = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    LanggraphOpenaiServe(registry=graph_registry, app=host).bind_openai_api()

    async with AsyncClient(
        transport=ASGITransport(app=host), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == status.HTTP_200_OK
    spans = telemetry.span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["invoke_workflow test"]


def test_openai_api_prefix_settings_normalizes_trailing_slash() -> None:
    settings = Settings(OPENAI_API_PREFIX="/openai/v1/")

    assert settings.OPENAI_API_PREFIX == "/openai/v1"


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("openai/v1", id="missing-leading-slash"),
        pytest.param("///", id="empty-after-normalization"),
    ],
)
def test_openai_api_prefix_settings_rejects_invalid_value(prefix: str) -> None:
    with pytest.raises(ValidationError):
        Settings(OPENAI_API_PREFIX=prefix)
