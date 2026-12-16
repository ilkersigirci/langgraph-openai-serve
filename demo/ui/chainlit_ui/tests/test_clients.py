"""Gateway routing and model catalog coverage."""

import httpx2
import pytest
from openai import OpenAIError

from lgos_chainlit import clients
from lgos_chainlit.gateway import gateway_config


@pytest.mark.parametrize(
    ("gateway_type", "responses_base_url", "files_provider"),
    [
        ("litellm", "https://gateway.example/v1", "litellm_proxy"),
        ("bifrost", "https://gateway.example/openai/v1", "lgos-files"),
    ],
)
def test_each_gateway_uses_its_native_responses_and_files_routing(
    gateway_type: str,
    responses_base_url: str,
    files_provider: str,
) -> None:
    gateway = gateway_config(gateway_type, "https://gateway.example/")

    assert (gateway.responses_base_url, gateway.files_provider) == (
        responses_base_url,
        files_provider,
    )


async def test_bifrost_models_carry_the_metadata_of_the_api_behind_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        clients, "gateway", gateway_config("bifrost", "https://gateway.example")
    )
    metadata = {"description": "Graph", "features": []}
    apis = {"lgos": ["graph", "other"], "coding-agent": ["agent"]}

    def gateway(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/models":
            catalog = [
                {"id": "lgos/graph", "owned_by": "langgraph-openai-serve"},
                {"id": "lgos/other", "owned_by": "langgraph-openai-serve"},
                # An alias names the provider and graph it stands for.
                {"id": "lgos/coding-agent", "alias": "coding-agent/agent"},
                {"id": "lgos/offline", "alias": "offline/graph"},
                {"id": "openai/gpt-5", "owned_by": "openai"},
            ]
            return httpx2.Response(200, json={"object": "list", "data": catalog})
        assert request.url.path == "/openai_passthrough/v1/models"
        provider = request.headers["x-model-provider"]
        if provider == "offline":
            return httpx2.Response(502, json={"error": {"message": "unreachable"}})
        # Each API is read once, however many models it has.
        own = [{"id": graph, "lgos": metadata} for graph in apis.pop(provider)]
        return httpx2.Response(200, json={"object": "list", "data": own})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway)) as http:
        monkeypatch.setattr(
            clients, "v1_client", clients.v1_client.with_options(http_client=http)
        )
        models = await clients.list_models()

    assert {model.id: (model.model_extra or {}).get("lgos") for model in models} == {
        "lgos/graph": metadata,
        "lgos/other": metadata,
        "lgos/coding-agent": metadata,
        "lgos/offline": None,
    }


async def test_model_retrieval_rejects_a_model_missing_from_the_native_catalog(
    monkeypatch: pytest.MonkeyPatch,
    fake_gateway,
) -> None:
    monkeypatch.setattr(
        clients, "gateway", gateway_config("bifrost", "https://gateway.example")
    )
    fake_gateway.replies.append(
        httpx2.Response(200, json={"object": "list", "data": []})
    )

    with pytest.raises(OpenAIError, match="not available"):
        await clients.retrieve_model("lgos/simple-graph")


async def test_litellm_lists_the_models_with_their_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = {"description": "Graph", "features": []}

    def gateway(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["Authorization"] == "Bearer test-api-key"
        assert request.url.path == "/v1/models"
        catalog = [
            {"id": "lgos/graph", "lgos": metadata},
            {"id": "lgos/alice/graph", "lgos": metadata},
            {"id": "lgos/offline"},
            {"id": "gpt-5"},
        ]
        return httpx2.Response(200, json={"object": "list", "data": catalog})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway)) as http:
        monkeypatch.setattr(
            clients, "v1_client", clients.v1_client.with_options(http_client=http)
        )
        models = await clients.list_models()
        retrieved = await clients.retrieve_model("lgos/alice/graph")
        with pytest.raises(OpenAIError, match="not available"):
            await clients.retrieve_model("lgos/removed")

    assert {model.id: (model.model_extra or {}).get("lgos") for model in models} == {
        "lgos/graph": metadata,
        "lgos/alice/graph": metadata,
        "lgos/offline": None,
    }
    assert retrieved.id == "lgos/alice/graph"
    assert (retrieved.model_extra or {})["lgos"] == metadata


async def test_a_failed_model_list_is_an_error(fake_gateway) -> None:
    fake_gateway.replies.append(httpx2.Response(403, json={"error": "unavailable"}))

    with pytest.raises(OpenAIError):
        await clients.list_models()
