"""Open WebUI model entries and model info for gateway graphs."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from openai.types import Model
from pydantic import JsonValue

from lgos_openwebui.functions.generic import pipe as generic_pipe
from lgos_openwebui.functions.generic.catalog import (
    LIMITED_FUNCTIONALITY_DESCRIPTION,
    openwebui_models,
)
from tests.support import configured_pipe

pytestmark = pytest.mark.usefixtures("openwebui_connection")

SETTINGS_FEATURES = ["background", "file_inputs", "mcp_tools"]


def graph(model_id: str, **extension: Any) -> Model:
    return Model.model_validate(
        {
            "id": model_id,
            "object": "model",
            "created": 1,
            "owned_by": "langgraph-openai-serve",
            "lgos": {
                "description": "Test graph",
                "features": [],
                "server_tools": [],
                "client_tools": [],
                **extension,
            },
        }
    )


def settings(
    properties: dict[str, JsonValue], defaults: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    return {"json_schema": {"properties": properties}, "defaults": defaults}


def serve_catalog(
    monkeypatch: pytest.MonkeyPatch, handle: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Answer the Pipe's catalog reads with ``handle``."""

    @asynccontextmanager
    async def catalog_client(**kwargs: Any) -> AsyncGenerator[AsyncOpenAI, None]:
        async with AsyncOpenAI(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        ) as client:
            yield client

    monkeypatch.setattr(generic_pipe, "_client", catalog_client)


def meta(model: Model) -> dict[str, Any]:
    (listed,) = openwebui_models(
        [model],
        mcp_gateway_connection_id="lgos-gateway",
        uservalves_graph_model_id=None,
    )
    return listed["info"]["meta"]


@pytest.mark.parametrize(
    ("auth_type", "credential"),
    [("bearer", "test-api-key"), ("system_oauth", "user-access-token")],
)
@pytest.mark.parametrize("gateway_type", ["bifrost", "litellm"])
@pytest.mark.parametrize("model_prefix", ["lgos", "acme"])
async def test_pipe_lists_gateway_graphs_with_their_openwebui_model_info(
    monkeypatch: pytest.MonkeyPatch,
    openwebui_connection: Callable[..., None],
    gateway_type: str,
    model_prefix: str,
    auth_type: str,
    credential: str,
) -> None:
    model_id = f"{model_prefix}/simple-graph"
    extension = {
        "description": "  Simple graph  ",
        "features": SETTINGS_FEATURES,
        "server_tools": [],
        "client_tools": [],
        "client_settings": settings(
            {"enabled": {"type": "boolean", "title": "Enabled"}}, {"enabled": False}
        ),
    }
    graph_model = {
        "object": "model",
        "created": 1,
        "owned_by": "langgraph-openai-serve",
    }
    listed = {**graph_model, "id": model_id, "lgos": extension}
    replies: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    if gateway_type == "bifrost":
        # Bifrost lists the model without its metadata; the API's own list has it.
        api_list = ("/openai_passthrough/v1/models", model_prefix)
        replies[api_list] = [{**listed, "id": "simple-graph"}]
        del listed["lgos"]
    replies["/v1/models", None] = [
        listed,
        {"id": "openai/gpt-5", "object": "model", "owned_by": "openai"},
        {**graph_model, "id": f"{model_prefix}-other/graph"},
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {credential}"
        route = (request.url.path, request.headers.get("x-model-provider"))
        # Each list is read once, however many models it has.
        return httpx.Response(200, json={"object": "list", "data": replies.pop(route)})

    serve_catalog(monkeypatch, handle)
    openwebui_connection(auth_type)
    shared_meta = {
        # File context stays off: graphs read attachments by their file IDs.
        "capabilities": {"file_upload": True, "file_context": False, "vision": True},
        "builtinTools": {"files": False},
        "toolIds": ["server:mcp:acme-tools"],
        "lgos": {"server_tools": [], "client_tools": []},
    }

    pipe = configured_pipe(
        OPENAI_GATEWAY_TYPE=gateway_type,
        MODEL_PREFIX=model_prefix,
        MCP_GATEWAY_CONNECTION_ID="acme-tools",
        USERVALVES_GRAPH_MODEL_ID=model_id,
    )
    assert await pipe.pipes(__oauth_token__={"access_token": "user-access-token"}) == [
        {
            "id": model_id,
            "name": model_id,
            "info": {
                "meta": {
                    **shared_meta,
                    "description": "Simple graph",
                    "chat_variables_schema": {
                        "fields": [
                            {
                                "key": "enabled",
                                "type": "checkbox",
                                "label": "Enabled",
                                "default": False,
                            },
                            {
                                "key": "lgos_background",
                                "type": "checkbox",
                                "label": "Run in background",
                                "default": False,
                            },
                        ]
                    },
                }
            },
        },
        # The UserValves example takes its settings from its Filter.
        {
            "id": "uservalves_simple",
            "name": "UserValves Simple / simple-graph",
            "info": {
                "meta": {
                    **shared_meta,
                    "description": "Static per-user history and audience settings.",
                    "filterIds": ["uservalves_simple"],
                }
            },
        },
    ]


@pytest.mark.parametrize("oauth_token", [None, {}, {"access_token": ""}])
async def test_sso_catalog_reads_without_an_access_token_never_use_the_shared_key(
    monkeypatch: pytest.MonkeyPatch,
    openwebui_connection: Callable[..., None],
    oauth_token: dict[str, str] | None,
) -> None:
    def client(**_: object) -> None:
        pytest.fail("The Pipe contacted the gateway without the user's token.")

    monkeypatch.setattr(generic_pipe, "_client", client)
    openwebui_connection("system_oauth")

    with pytest.raises(RuntimeError, match="Sign in again with SSO"):
        await configured_pipe().pipes(__oauth_token__=oauth_token)


def test_settings_become_typed_chat_variables() -> None:
    model = graph(
        "lgos/settings-graph",
        client_settings=settings(
            {
                "use_history": {"type": "boolean", "title": "Use conversation history"},
                "mode": {"type": "string", "title": "Mode", "enum": ["brief", "deep"]},
                "assistant_name": {"type": "string", "title": "Assistant name"},
                "retries": {"type": "integer"},
                "delay": {"type": "integer", "minimum": 0, "maximum": 300},
            },
            {
                "use_history": False,
                "mode": "brief",
                "assistant_name": "Helper",
                "retries": 3,
                "delay": 5,
            },
        ),
    )

    assert meta(model)["chat_variables_schema"] == {
        "fields": [
            {
                "key": "use_history",
                "type": "checkbox",
                "label": "Use conversation history",
                "default": False,
            },
            {
                "key": "mode",
                "type": "select",
                "label": "Mode",
                "options": ["brief", "deep"],
                "default": "brief",
            },
            {
                "key": "assistant_name",
                "type": "text",
                "label": "Assistant name",
                "default": "Helper",
            },
            {
                "key": "retries",
                "type": "number",
                "label": "Retries",
                "default": 3,
                "step": 1,
            },
            {
                "key": "delay",
                "type": "number",
                "label": "Delay",
                "default": 5,
                "step": 1,
                "min": 0,
                "max": 300,
            },
        ]
    }


@pytest.mark.parametrize(
    ("name", "schema", "default"),
    [
        ("bad-key", {"type": "string"}, "value"),
        ("invalid", {"type": "boolean"}, "false"),
        ("invalid", {"type": "boolean"}, 0),
        ("invalid", {"type": "string"}, False),
        ("invalid", {"type": "string", "enum": []}, "value"),
        ("invalid", {"type": "string", "enum": ["a", "a"]}, "a"),
        ("invalid", {"type": "string", "enum": ["a", {}]}, "a"),
        ("invalid", {"type": "string", "enum": ["a"]}, "b"),
        ("invalid", {"type": "object"}, {}),
        ("invalid", {"type": "integer"}, "3"),
        ("invalid", {"type": "integer"}, True),
        ("invalid", None, "value"),
    ],
)
def test_unsupported_settings_are_omitted_without_losing_valid_ones(
    name: str, schema: JsonValue, default: JsonValue
) -> None:
    model = graph(
        "lgos/settings-graph",
        client_settings=settings(
            {"enabled": {"type": "boolean"}, name: schema},
            {"enabled": False, name: default},
        ),
    )

    assert meta(model)["chat_variables_schema"]["fields"] == [
        {"key": "enabled", "label": "Enabled", "default": False, "type": "checkbox"},
    ]


@pytest.mark.parametrize(
    ("extension", "controls"),
    [
        (
            {"server_tools": ["package_version", "web_search"]},
            [
                ("package_version", "Package version"),
                ("web_search", "Web search"),
            ],
        ),
        ({"features": ["background"]}, [("lgos_background", "Run in background")]),
        # A name Open WebUI cannot use as a Chat Variable key gets no control.
        ({"server_tools": ["web-search"], "client_tools": ["display_file"]}, []),
    ],
    ids=["server-tools", "background", "no-control"],
)
def test_controls_follow_the_advertised_tools_and_features(
    extension: dict[str, Any], controls: list[tuple[str, str]]
) -> None:
    model = graph("lgos/any-graph", **extension)
    model_meta = meta(model)

    fields = model_meta.get("chat_variables_schema", {"fields": []})["fields"]
    assert [(field["key"], field["label"], field["default"]) for field in fields] == [
        (key, label, False) for key, label in controls
    ]
    assert model_meta["lgos"] == {
        "server_tools": extension.get("server_tools", []),
        "client_tools": extension.get("client_tools", []),
    }


def test_models_without_lgos_metadata_stay_visible_with_limited_functionality() -> None:
    model = Model.model_validate(
        {
            "id": "lgos/simple-graph",
            "object": "model",
            "created": 1,
            "owned_by": "langgraph-openai-serve",
            "lgos": {"features": ["file_inputs"]},
        }
    )

    assert openwebui_models(
        [model],
        mcp_gateway_connection_id="lgos-gateway",
        uservalves_graph_model_id=None,
    ) == [
        {
            "id": "lgos/simple-graph",
            "name": "lgos/simple-graph (Limited functionality)",
            "info": {
                "meta": {
                    "description": LIMITED_FUNCTIONALITY_DESCRIPTION,
                    "capabilities": {
                        "file_upload": False,
                        "file_context": False,
                        "vision": False,
                    },
                    "builtinTools": {"files": False},
                }
            },
        }
    ]


async def test_a_litellm_model_without_metadata_stays_listed(monkeypatch) -> None:
    extension = {
        "description": "Simple graph",
        "features": [],
        "server_tools": [],
        "client_tools": [],
    }
    catalog = [{"id": "acme/simple-graph", "lgos": extension}, {"id": "acme/plain"}]
    serve_catalog(
        monkeypatch, lambda _request: httpx.Response(200, json={"data": catalog})
    )

    # Without its valve, the reusable Pipe leaves out the UserValves example.
    models = await configured_pipe(MODEL_PREFIX="acme").pipes()

    assert [(model["id"], model["name"]) for model in models] == [
        ("acme/plain", "acme/plain (Limited functionality)"),
        ("acme/simple-graph", "acme/simple-graph"),
    ]


async def test_bifrost_aliases_are_read_from_the_provider_they_stand_for(
    monkeypatch,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            aliases = {"research": "research-api/agent", "offline": "offline-api/agent"}
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": f"acme/{name}", "alias": target}
                        for name, target in aliases.items()
                    ],
                },
            )
        assert request.url.path == "/openai_passthrough/v1/models"
        if request.headers["x-model-provider"] == "offline-api":
            return httpx.Response(502, json={"error": {"message": "unreachable"}})
        assert request.headers["x-model-provider"] == "research-api"
        extension = {
            "description": "Research agent",
            "features": [],
            "server_tools": [],
            "client_tools": [],
        }
        return httpx.Response(200, json={"data": [{"id": "agent", "lgos": extension}]})

    serve_catalog(monkeypatch, handle)

    models = await configured_pipe(
        OPENAI_GATEWAY_TYPE="bifrost", MODEL_PREFIX="acme"
    ).pipes()

    assert [(model["id"], model["name"]) for model in models] == [
        ("acme/offline", "acme/offline (Limited functionality)"),
        ("acme/research", "acme/research"),
    ]
