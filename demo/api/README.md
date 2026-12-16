# LGOS demo API

Example LangGraph graphs served by `lgos serve` from `langgraph-openai-serve`.
`src/lgos_demo_api/registry.py` opens the catalog that the API and the Hatchet
worker both run.

```bash
cp .env.example .env
uv run --locked --env-file .env lgos serve
```

The server writes JSON logs to stdout. LGOS log records include correlation fields
such as `request_id`, `model`, `stream`, and `operation_id` when available. The
optional `demo/docker/compose/otel.yml` deployment overlay also exports the same
standard-library records as native OpenTelemetry logs over OTLP.

Graph configuration uses the `DEMO_API_` prefix. The server reads the `LGOS_*`
settings; for example, `LGOS_POSTGRES_URI` selects the shared database for the
LangGraph checkpointer, Store, and interrupt coordination.
Set the package-owned `LGOS_ENABLE_LANGFUSE=True` and provide the `LANGFUSE_*`
credentials to enable LGOS's lazy tracing integration for every demo graph.

LLM-backed graphs use `OPENAI_GATEWAY_BASE_URL` and `OPENAI_GATEWAY_API_KEY`,
which Compose and the local recipes set to `DEMO_GRAPH_GATEWAY_API_KEY`. Each
model call made during a graph run names that run's end user, which LGOS
records as the run's `lgos.user` metadata, in LiteLLM's `x-litellm-end-user-id`
header.
Start either bundled gateway from `demo/`; the standalone example connects to
its host port. Model calls use `/v1`.

The graph API does not expose Files routes or receive S3 credentials. Its
`file-input` graph reads the independent [`files_api`](../files_api/) service
through `DEMO_API_FILES_BASE_URL`, then sends inline file data to the configured
OpenAI Responses API.

The `lgos-rag` graph downloads the Markdown docs of the installed LGOS release
from its GitHub source archive on its first question, so installs and images
need no documentation checkout. An unreleased LGOS checkout, as in the `--dev`
Compose stack, reports version `0.0.1`, so `lgos-rag` uses the latest published
release's docs instead.

`just demo/marimo --editable` opens the notebook workspace. For its AI assistant,
copy `.marimo.toml.example` to `.marimo.toml`; the `gateway/` model prefix selects
the bundled gateway and preserves its `openai/...` model ID.
`custom_api.py` demonstrates synchronous, streaming, and asynchronous Responses
calls; `graph_runner.py` compares the Responses endpoint with direct graph
execution.

The API and background worker apply pending LangGraph checkpoint and Store
migrations when they start.

## Gateways

The demo's LiteLLM and Bifrost configurations already route to this API. To add
it to another gateway, see the
[proxy guide](https://github.com/ilkersigirci/langgraph-openai-serve/blob/main/docs/how-to-guides/openai-proxies.md).
