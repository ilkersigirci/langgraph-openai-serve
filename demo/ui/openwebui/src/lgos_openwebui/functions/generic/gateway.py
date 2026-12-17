"""Gateway settings, routes, and model catalog for the Generic Pipe."""

import asyncio
from dataclasses import dataclass
from importlib import import_module
from typing import Annotated, Any, Literal

from openai import APIError, AsyncOpenAI
from openai.types import Model
from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    PlainValidator,
    TypeAdapter,
    ValidationError,
)

GatewayType = Literal["litellm", "bifrost"]
AnyHttpUrlAdapter = TypeAdapter(AnyHttpUrl)
GatewayRoot = Annotated[
    str,
    PlainValidator(AnyHttpUrlAdapter.validate_strings, json_schema_input_type=str),
    AfterValidator(lambda value: str(value).rstrip("/")),
]
GatewayRootAdapter = TypeAdapter(GatewayRoot)


@dataclass(frozen=True)
class GatewayConfig:
    """Resolved URLs and routing behavior for one supported gateway."""

    root_url: str
    responses_base_url: str
    provider_routing: bool
    files_base_url: str
    files_provider: str


def gateway_config(
    gateway_type: GatewayType,
    gateway_base_url: str,
) -> GatewayConfig:
    """Resolve gateway paths from an explicitly configured root."""
    root = gateway_base_url.rstrip("/")
    if gateway_type == "litellm":
        managed_base_url = f"{root}/v1"
        return GatewayConfig(
            root_url=root,
            responses_base_url=managed_base_url,
            provider_routing=False,
            files_base_url=managed_base_url,
            files_provider="litellm_proxy",
        )

    return GatewayConfig(
        root_url=root,
        responses_base_url=f"{root}/openai/v1",
        provider_routing=True,
        files_base_url=f"{root}/v1",
        files_provider="lgos-files",
    )


def _normalized_url(url: str) -> str | None:
    # The valves store their URL normalized, so connections compare the same way.
    try:
        return GatewayRootAdapter.validate_python(url)
    except ValidationError:
        return None


async def gateway_connection(root_url: str) -> tuple[str, str]:
    """Return the auth type and key of Open WebUI's OpenAI connection to the gateway."""
    # Open WebUI is installed only in its image, not in this project.
    openai_router: Any = import_module("open_webui.routers.openai")
    _, base_urls, keys, configs = await openai_router.get_openai_runtime_config()
    for index, url in enumerate(base_urls):
        if _normalized_url(url) == f"{root_url}/v1":
            # Open WebUI looks a connection's settings up by index, then by URL,
            # and sends the key when the connection sets no auth type.
            auth_type = configs.get(str(index), configs.get(url, {})).get("auth_type")
            return "bearer" if auth_type is None else auth_type, keys[index]
    msg = (
        f"Add an OpenAI connection to {root_url}/v1 in Open WebUI; "
        "the Generic Pipe authenticates like it."
    )
    raise RuntimeError(msg)


async def gateway_models(
    client: AsyncOpenAI, gateway: GatewayConfig, model_prefix: str
) -> list[Model]:
    """Read every model of one gateway namespace with its LGOS metadata."""
    catalog = await client.models.list()
    models = [
        model for model in catalog.data if model.id.startswith(f"{model_prefix}/")
    ]
    if not gateway.provider_routing:
        return models
    # Bifrost drops the metadata, so read it from each API's own list. An alias
    # names the provider and graph it stands for.
    targets = {
        model.id: (model.model_extra or {}).get("alias", model.id) for model in models
    }
    providers = {target.partition("/")[0] for target in targets.values()}
    details: dict[str, Model] = {}
    for api_models in await asyncio.gather(
        *(_api_models(client, gateway, provider) for provider in providers)
    ):
        details |= api_models
    return [
        details[targets[model.id]].model_copy(update={"id": model.id})
        if targets[model.id] in details
        else model
        for model in models
    ]


async def _api_models(
    client: AsyncOpenAI, gateway: GatewayConfig, provider: str
) -> dict[str, Model]:
    """Read one API's own model list, relayed by Bifrost's passthrough."""
    passthrough = client.with_options(
        base_url=f"{gateway.root_url}/openai_passthrough/v1"
    )
    try:
        listed = await passthrough.models.list(
            extra_headers={"x-model-provider": provider}
        )
    except APIError:
        # Without metadata the models stay listed, with limited functionality.
        return {}
    return {f"{provider}/{model.id}": model for model in listed.data}


def _client(
    *,
    base_url: str,
    api_key: str,
    timeout: float,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_retries=0,
        default_headers={"User-Agent": "lgos-openwebui"},
    )
