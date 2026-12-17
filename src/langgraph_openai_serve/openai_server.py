"""Mount a graph registry's OpenAI-compatible API on a FastAPI application."""

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Security
from fastapi.security import HTTPBearer
from scalar_fastapi import AgentScalarConfig, add_scalar_reference
from starlette.middleware import Middleware
from starlette.routing import Mount

from langgraph_openai_serve.api.chat import views as chat_views
from langgraph_openai_serve.api.health import views as health_views
from langgraph_openai_serve.api.middleware import RequestContextMiddleware
from langgraph_openai_serve.api.models import views as models_views
from langgraph_openai_serve.api.responses import views as responses_views
from langgraph_openai_serve.background import BackgroundBackend
from langgraph_openai_serve.core.errors import configure_openai_error_handlers
from langgraph_openai_serve.core.logging import get_logger
from langgraph_openai_serve.core.settings import normalize_openai_api_prefix, settings
from langgraph_openai_serve.core.version import VERSION
from langgraph_openai_serve.graph.graph_registry import GraphRegistry

logger = get_logger(__name__)


class LanggraphOpenaiServe:
    """Mount a graph registry's OpenAI-compatible API on a FastAPI host app."""

    def __init__(
        self,
        registry: GraphRegistry,
        app: FastAPI | None = None,
        checkpoint_scope: Callable[[Request], str | Awaitable[str]] | None = None,
        background: BackgroundBackend | None = None,
    ) -> None:
        """
        Initialize the server with a FastAPI app and a populated graph registry.

        Args:
            registry: The graphs to serve and their interrupt run coordinator.
            app: The host FastAPI application, whose version ``/v1/version``
                reports. The default app uses the installed LGOS version.
            checkpoint_scope: Optional server-trusted resolver used to isolate
                interrupt checkpoints by deployment or authenticated principal.
            background: Optional background backend.

        """
        if app is None:
            app = FastAPI(
                title="LangGraph OpenAI Compatible API",
                description="An OpenAI-compatible API for LangGraph",
                version=VERSION,
            )
        self.app: FastAPI = app
        self._openai_app: FastAPI | None = None
        self.checkpoint_scope = checkpoint_scope or (lambda _request: "default")
        self.background = background
        self.graph_registry = registry

        # Host integrations can inspect registered graphs without traversing the
        # mounted OpenAI sub-application.
        self.app.state.graph_registry = registry

        logger.info("server.initialized", extra={"graph_count": len(registry.graphs)})

    @property
    def openai_app(self) -> FastAPI:
        """The mounted OpenAI-compatible FastAPI application."""
        if self._openai_app is None:
            msg = "OpenAI API is not bound. Call bind_openai_api() first."
            raise RuntimeError(msg)
        return self._openai_app

    def bind_openai_api(self, prefix: str | None = None) -> "LanggraphOpenaiServe":
        """
        Mount OpenAI-compatible endpoints on the host FastAPI app.

        Args:
            prefix: URL prefix for the OpenAI routes; defaults to the
                ``LGOS_OPENAI_API_PREFIX`` setting.

        """
        prefix = (
            normalize_openai_api_prefix(prefix)
            if prefix is not None
            else settings.OPENAI_API_PREFIX
        )

        openai_app = FastAPI(
            title="LangGraph OpenAI Compatible API",
            description="An OpenAI-compatible API for LangGraph",
            version=self.app.version,
            # FastAPI's native telemetry belongs to the host app, so the host's
            # settings, including turning it off, also cover the mounted routes.
            telemetry={"tracing": False, "metrics": False, "logs": False},
            # Without an OpenAPI URL, FastAPI serves no Swagger or ReDoc either.
            openapi_url="/openapi.json" if settings.OPENAI_API_DOCS_ENABLED else None,
            # /docs is Scalar's.
            docs_url="/docs/swagger",
            # Documents the key OpenAI clients send, so the docs pages ask for it.
            # Checking it belongs to the host.
            dependencies=[Security(HTTPBearer(auto_error=False))],
        )
        # Dependencies in mounted routes resolve against the mounted app.
        openai_app.state.graph_registry = self.graph_registry
        openai_app.state.checkpoint_scope = self.checkpoint_scope
        openai_app.state.background_backend = self.background
        configure_openai_error_handlers(openai_app)
        openai_app.include_router(chat_views.router)
        openai_app.include_router(health_views.router)
        openai_app.include_router(models_views.router)
        openai_app.include_router(responses_views.router)
        if settings.OPENAI_API_DOCS_ENABLED:
            add_scalar_reference(
                openai_app,
                route="/docs",
                # Relative, because the host mounts this app under a prefix.
                openapi_url="openapi.json",
                scalar_js_url="https://cdn.jsdelivr.net/npm/@scalar/api-reference@1",
                authentication={"preferredSecurityScheme": "HTTPBearer"},
                # The rest would contact scalar.com.
                with_default_fonts=False,
                telemetry=False,
                hide_client_button=True,
                show_developer_tools="never",
                agent=AgentScalarConfig(disabled=True),
                overrides={"mcp": {"disabled": True}},
            )

        self.app.router.routes.append(
            Mount(
                prefix,
                app=openai_app,
                name="openai",
                middleware=[Middleware(RequestContextMiddleware)],
            )
        )
        self._openai_app = openai_app

        logger.info("server.api_bound", extra={"prefix": prefix})

        return self
