"""OpenAI clients for the configured gateway."""

import asyncio

from openai import APIError, AsyncOpenAI, DefaultAsyncHttpx2Client, OpenAIError
from openai.types import Model

from lgos_chainlit.auth import gateway_credential
from lgos_chainlit.gateway import gateway_config
from lgos_chainlit.settings import settings

gateway = gateway_config(
    settings.OPENAI_GATEWAY_TYPE,
    settings.OPENAI_GATEWAY_BASE_URL,
)
gateway_http_client = DefaultAsyncHttpx2Client()

# Both gateways serve Files, speech, and their OpenAI model catalog under the
# root's /v1 path, the same route Open WebUI's native audio settings use. Only
# the Responses route differs.
v1_client = AsyncOpenAI(
    base_url=f"{gateway.root_url}/v1",
    api_key=gateway_credential,
    http_client=gateway_http_client,
    max_retries=0,
    default_headers={"User-Agent": "lgos-chainlit"},
)
responses_client = v1_client.with_options(base_url=gateway.responses_base_url)


async def retrieve_model(model_id: str) -> Model:
    """Read one of the gateway's LGOS models with its metadata."""
    for model in await list_models():
        if model.id == model_id:
            return model
    msg = f"Model {model_id!r} is not available in the gateway catalog."
    raise OpenAIError(msg)


async def list_models() -> list[Model]:
    """Read every LGOS model of the gateway with its metadata."""
    catalog = await v1_client.models.list()
    models = [model for model in catalog.data if model.id.startswith("lgos/")]
    return models if gateway.type == "litellm" else await _with_metadata(models)


async def _with_metadata(models: list[Model]) -> list[Model]:
    """Add the LGOS metadata, which Bifrost drops, from each API's own list."""
    # An alias names the provider and graph it stands for.
    targets = {
        model.id: (model.model_extra or {}).get("alias", model.id) for model in models
    }
    providers = {target.partition("/")[0] for target in targets.values()}
    details: dict[str, Model] = {}
    for api_models in await asyncio.gather(*map(_api_models, providers)):
        details |= api_models
    return [
        details[targets[model.id]].model_copy(update={"id": model.id})
        if targets[model.id] in details
        else model
        for model in models
    ]


async def _api_models(provider: str) -> dict[str, Model]:
    """Read one API's own model list, relayed by Bifrost's passthrough."""
    passthrough = v1_client.with_options(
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
