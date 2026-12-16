"""Settings for ``lgos serve`` and ``lgos worker``."""

from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    """Server settings read from explicit values and the process environment."""

    model_config = SettingsConfigDict(
        env_prefix="LGOS_",
        # `.env` files often leave unused values empty; treat them as unset.
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    # Installed distribution whose version /v1/version reports.
    APP_PACKAGE: str = "langgraph-openai-serve"
    CORS_ORIGINS: list[str] = []
    # IDs of the registry's graphs to serve; unset serves every graph.
    ENABLED_GRAPHS: list[str] | None = None
    # Without a database, checkpoints and run leases live in this process only.
    POSTGRES_URI: SecretStr | None = None
    # One connection serves checkpoints; each running interrupt holds another.
    POSTGRES_POOL_SIZE: Annotated[int, Field(ge=2)] = 5
    INTERRUPT_TTL_MINUTES: PositiveInt = 43200
    # 0 disables the sweep, for example when one scheduled job runs it instead.
    INTERRUPT_SWEEP_INTERVAL_MINUTES: NonNegativeInt = 5
    BACKGROUND: Literal["none", "memory", "hatchet"] = "none"
    HATCHET_WORKER_SLOTS: PositiveInt = 4
