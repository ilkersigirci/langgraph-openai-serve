import json
import os

import pytest
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
)
from openai.types.responses import ResponseFunctionToolCall
from tests.integration.files_gateway import assert_document_extraction_contract
from tests.integration.mcp_gateway import assert_postgres_mcp_contract

BIFROST_BASE_URL = os.getenv("DEMO_TEST_BIFROST_BASE_URL")
BIFROST_CATALOG_BASE_URL = os.getenv("DEMO_TEST_BIFROST_CATALOG_BASE_URL")
BIFROST_API_KEY = os.getenv("OPENAI_GATEWAY_API_KEY", "sk-bf-lgos-demo-only-key")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        BIFROST_BASE_URL is None or BIFROST_CATALOG_BASE_URL is None,
        reason="set the native Bifrost and catalog test URLs",
    ),
]


async def test_bifrost_native_mcp_is_authenticated_and_exposes_fixed_reports() -> None:
    assert BIFROST_CATALOG_BASE_URL is not None

    await assert_postgres_mcp_contract(
        BIFROST_CATALOG_BASE_URL.removesuffix("/v1"),
        BIFROST_API_KEY,
        endpoint="/mcp",
    )


async def test_bifrost_passthrough_relays_only_the_apis_model_lists() -> None:
    assert BIFROST_CATALOG_BASE_URL is not None
    passthrough = (
        f"{BIFROST_CATALOG_BASE_URL.removesuffix('/v1')}/openai_passthrough/v1"
    )

    async with AsyncOpenAI(
        base_url=BIFROST_CATALOG_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as catalog:
        listed = {
            model.id: (model.model_extra or {}).get("alias", model.id)
            for model in (await catalog.models.list()).data
            if model.id.startswith("lgos/")
        }
        assert listed["lgos/simple-graph"] == "lgos/simple-graph"
        # An alias names the provider and graph it stands for.
        assert listed["lgos/coding-agent"] == "coding-agent/coding-agent"
        relayed = catalog.with_options(base_url=passthrough)
        extensions = {
            f"{provider}/{model.id}": (model.model_extra or {})["lgos"]
            for provider in ("lgos", "coding-agent")
            for model in (
                await relayed.models.list(extra_headers={"x-model-provider": provider})
            ).data
        }
        assert set(listed.values()) <= extensions.keys()
        assert all(extension["description"] for extension in extensions.values())
        assert set(extensions["lgos/simple-graph"]["client_settings"]) == {
            "defaults",
            "json_schema",
        }

        direct = relayed.with_options(default_headers={"x-model-provider": "lgos"})
        with pytest.raises(PermissionDeniedError):
            await direct.responses.create(model="simple-graph", input="Hi")
        with pytest.raises(AuthenticationError):
            await direct.with_options(api_key="sk-bf-unknown").models.list()


async def test_bifrost_files_preserve_content() -> None:
    assert BIFROST_CATALOG_BASE_URL is not None

    async with AsyncOpenAI(
        base_url=BIFROST_CATALOG_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as catalog:
        files_query = {"provider": "lgos-files"}
        uploaded = await catalog.files.create(
            file=("attachment.bin", b"demo attachment"),
            purpose="user_data",
            extra_query=files_query,
        )
        try:
            content = await catalog.files.content(
                uploaded.id,
                extra_query=files_query,
            )
            assert await content.aread() == b"demo attachment"
        finally:
            deleted = await catalog.files.delete(
                uploaded.id,
                extra_query=files_query,
            )
            assert deleted.deleted is True


async def test_bifrost_files_report_extracted_document_content() -> None:
    assert BIFROST_CATALOG_BASE_URL is not None

    await assert_document_extraction_contract(
        BIFROST_CATALOG_BASE_URL, BIFROST_API_KEY, "lgos-files"
    )


async def test_bifrost_native_responses_preserve_file_input() -> None:
    assert BIFROST_BASE_URL is not None
    assert BIFROST_CATALOG_BASE_URL is not None

    async with (
        AsyncOpenAI(
            base_url=BIFROST_CATALOG_BASE_URL,
            api_key=BIFROST_API_KEY,
            max_retries=0,
            timeout=10.0,
        ) as catalog,
        AsyncOpenAI(
            base_url=BIFROST_BASE_URL,
            api_key=BIFROST_API_KEY,
            max_retries=0,
            timeout=10.0,
        ) as api_client,
    ):
        files_query = {"provider": "lgos-files"}
        uploaded = await catalog.files.create(
            file=("attachment.bin", b"demo attachment"),
            purpose="user_data",
            extra_query=files_query,
        )
        try:
            response = await api_client.responses.create(
                model="lgos/custom-input-output-context",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Use this file."},
                            {"type": "input_file", "file_id": uploaded.id},
                        ],
                    }
                ],
                store=False,
                safety_identifier="gateway-user",
            )
            assert response.output_text.startswith("gateway-user asked:")
            assert uploaded.id in response.output_text
        finally:
            deleted = await catalog.files.delete(
                uploaded.id,
                extra_query=files_query,
            )
            assert deleted.deleted is True


async def test_bifrost_native_responses_preserve_standard_fields() -> None:
    assert BIFROST_BASE_URL is not None

    async with AsyncOpenAI(
        base_url=BIFROST_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as client:
        response = await client.responses.create(
            model="lgos/custom-input-output-context",
            input="Where is the routing boundary?",
            store=False,
            safety_identifier="gateway-user",
        )

    assert response.output_text == (
        "gateway-user asked: Where is the routing boundary?"
    )
    assert response.output[0].phase == "final_answer"
    assert (response.model_extra or {})["store"] is False


async def test_bifrost_native_stream_preserves_commentary() -> None:
    assert BIFROST_BASE_URL is not None

    async with AsyncOpenAI(
        base_url=BIFROST_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as client:
        stream = await client.responses.create(
            model="lgos/status-events",
            input="Build the report.",
            store=False,
            stream=True,
        )
        events = [event async for event in stream]

    added_items = [
        event.item for event in events if event.type == "response.output_item.added"
    ]
    assert [(item.phase, item.type) for item in added_items] == [
        ("commentary", "message"),
        ("commentary", "message"),
        ("commentary", "message"),
        ("final_answer", "message"),
    ]
    response_events = [
        event
        for event in events
        if event.type
        in {"response.created", "response.in_progress", "response.completed"}
    ]
    assert [event.type for event in response_events] == [
        "response.created",
        "response.in_progress",
        "response.completed",
    ]
    assert all(
        (event.response.model_extra or {})["store"] is False
        for event in response_events
    )


async def test_bifrost_native_function_output_continuation() -> None:
    assert BIFROST_BASE_URL is not None
    model = "lgos/interruptible-approval"
    public_request = "Refund order ORDER-123"

    async with AsyncOpenAI(
        base_url=BIFROST_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as client:
        paused = await client.responses.create(
            model=model,
            input=public_request,
            store=False,
        )
        assert len(paused.output) == 1
        call = paused.output[0]
        assert isinstance(call, ResponseFunctionToolCall)
        arguments = json.loads(call.arguments)
        assert arguments["action"] == "refund"

        completed = await client.responses.create(
            model=model,
            previous_response_id=paused.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": "approve",
                },
            ],
            store=False,
        )

    assert completed.output_text == (
        f"Review workflow for: {public_request}\n"
        "- Refund: approve\n"
        "- Customer notification: sent\n"
        "- Executed actions: Refund, Customer notification"
    )


@pytest.mark.parametrize("graph", ["simple-graph", "server-tool"])
async def test_bifrost_preserves_openai_errors(graph: str) -> None:
    assert BIFROST_BASE_URL is not None

    async with AsyncOpenAI(
        base_url=BIFROST_BASE_URL,
        api_key=BIFROST_API_KEY,
        max_retries=0,
        timeout=10.0,
    ) as client:
        with pytest.raises(BadRequestError) as exc_info:
            # Governance rejects unknown provider-qualified models itself, so
            # request an LGOS validation error from a registered graph. This
            # also verifies that custom tools reach LGOS as custom tools.
            await client.responses.create(
                model=f"lgos/{graph}",
                input="Hi",
                tools=[{"type": "custom", "name": "unknown_server_tool"}],
            )

    assert exc_info.value.response.status_code == 400
    error = exc_info.value.response.json()["error"]
    assert (error.get("type"), error.get("param"), error.get("code")) == (
        "invalid_request_error",
        "tools.0.name",
        None,
    )
