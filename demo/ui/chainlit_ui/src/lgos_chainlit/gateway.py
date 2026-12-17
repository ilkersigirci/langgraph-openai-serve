"""Gateway-specific OpenAI endpoint selection for the Chainlit demo."""

from dataclasses import dataclass
from typing import Literal

GatewayType = Literal["litellm", "bifrost"]


@dataclass(frozen=True)
class GatewayConfig:
    """Resolved routes of one supported gateway."""

    type: GatewayType
    root_url: str
    responses_base_url: str
    files_provider: str


def gateway_config(
    gateway_type: GatewayType,
    gateway_base_url: str,
) -> GatewayConfig:
    """Resolve gateway paths from an explicitly configured root."""
    root = gateway_base_url.rstrip("/")
    if gateway_type == "litellm":
        return GatewayConfig(
            type=gateway_type,
            root_url=root,
            responses_base_url=f"{root}/v1",
            files_provider="litellm_proxy",
        )

    return GatewayConfig(
        type=gateway_type,
        root_url=root,
        responses_base_url=f"{root}/openai/v1",
        files_provider="lgos-files",
    )
