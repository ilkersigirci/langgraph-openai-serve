# Bifrost Gateway

Compose runs the official `maximhq/bifrost` image pinned in
`demo/docker/apps/bifrost.yml`. The demo API and coding-agent API deploy
independently and share the public `lgos/` model namespace. The demo owns
the gateway configuration in `demo/docker/configs/bifrost/config.json`.

!!! info "Native Responses preserves phase"

    With `responses` and `responses_stream` enabled for the graph providers,
    the bundled Bifrost gateway's normalized
    `/openai/v1` route preserves the tested `safety_identifier`, `input_file`,
    function-continuation, final-answer `phase`, and multiple commentary
    `phase` and `store: false` contracts, plus the upstream error `type` and
    `param`. Governance rejects an unknown provider-qualified model with its own
    `model_blocked` error before LGOS sees the request.

## Run The Gateway

```bash
cp demo/.env.example demo/.env
# Configure the required credentials and storage in demo/.env.
just demo/compose --dev
```

The development command builds this checkout; `just demo/compose` uses the
published demo images. No dashboard edits are required. Bifrost loads its
public price list at startup, so its first start needs internet access.

Bifrost exposes the graph and Files services as custom providers and uses its
built-in `openai` provider for upstream model requests:

| Provider | Upstream | Example UI model ID |
| --- | --- | --- |
| `lgos` | `lgos-demo-api:8000` | `lgos/simple-graph` |
| `coding-agent` (routing target) | `lgos-api-coding-agent:8000` | `lgos/coding-agent` |
| `lgos-files` | `lgos-files-api:8000` | Files only |
| `openai` | `api.openai.com` | `openai/gpt-4.1-mini` and `openai/gpt-6-luna`; graph, embedding, and speech models |

The coding-agent provider raises Bifrost's request timeout, which bounds a
whole non-streaming response; a
[coding-agent request](graphs/coding-agent.md#streaming-and-state) can wait for
the shared workspace and then run until its own time limit. Streams keep the
default stream-idle timeout: LGOS
[keepalive comments](../explanation/openai-compatibility.md#streaming) reset it
while a request waits or runs a long command.

It also exposes the `LGOS PostgreSQL Reports` Virtual MCP at
`http://localhost:3000/mcp/lgos-postgres`. This named bundle selects six tools
from the `lgos_postgres` source client; that client reaches the internal DBHub
service with a separate bearer token. Both the source client and the Virtual
MCP use explicit tool-name lists, so neither opts future tools in
automatically. The UIs connect to the gateway's aggregate `/mcp` endpoint with
the same virtual key used for OpenAI requests; its Virtual MCP grant determines
the tools they discover. The named endpoint remains a gateway-owned interface
for the same bundle. See Bifrost's
[Virtual MCP documentation](https://docs.getbifrost.ai/mcp/virtual-mcps) and
[PostgreSQL Through Native MCP](graphs/mcp-postgres.md).

Bifrost's catalog owns the provider-qualified IDs. With Bifrost selected, the
UIs send a catalog ID such as `lgos/simple-graph` unchanged to native
`/openai/v1/responses`. Bifrost selects the provider from that prefix and
forwards `simple-graph` upstream. The `coding-agent` alias on `lgos` makes
`lgos/coding-agent` discoverable, and a native governance routing rule sends it
to the separate `coding-agent` provider. Model listing is disabled on that
provider, so it does not publish another public ID. The UIs identify graph
models by the `lgos/` namespace.

!!! warning "Bifrost ignores `x-model-provider` on Responses"

    A bare `simple-graph` with `x-model-provider: lgos` is spread across every
    provider the virtual key allows for that model, so keep the provider in the
    model ID.

Select the Bifrost values in the shared
[`.env.example`](https://github.com/ilkersigirci/langgraph-openai-serve/blob/main/demo/.env.example)
for both demo UIs.

The clients derive the Responses route, metadata route, and Files provider
from that explicit configuration. Host-side commands
must instead receive a URL reachable from the host.

## Model Metadata

Bifrost's catalog lists every graph but drops its LGOS metadata. The graph
providers therefore let clients read the API's own model list through
Bifrost's passthrough, and allow nothing else on it:

```json title="On the lgos and coding-agent providers"
"passthrough": {
  "allowed_routes": [{"methods": ["GET"], "path": "/v1/models"}]
}
```

```python title="Read an API's graphs with their metadata"
import os

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:3000/openai_passthrough/v1",
    api_key=os.environ["OPENAI_GATEWAY_API_KEY"],
    default_headers={"x-model-provider": "lgos"},
)
for model in client.models.list():
    metadata = model.model_extra["lgos"]
    print(model.id, metadata["description"], metadata["features"])
```

The metadata is always live: a changed or new graph needs no gateway change. The
UIs send one such request per provider, however many graphs it has.
Chainlit rereads it when a profile is selected, and Open WebUI when it loads its
model list.

A listed graph without metadata has **Limited functionality**. That is the coding
agent while either API is down, because Bifrost learns its `alias` from the demo
API's list. The demo API's own graphs leave the list while that API is down. All
of them return with the API.

Routing rules do not apply to the passthrough. `/v1/models` returns a model's
`alias`, such as `coding-agent/coding-agent` for `lgos/coding-agent`, and the UIs
look the metadata up under that provider and graph instead.

To add an independently deployed API, follow the coding-agent configuration: add
its provider with model listing disabled and the same passthrough policy, allow
it on the virtual key, because Bifrost checks the routed provider, expose each
graph as an alias on `lgos` whose value is `<provider>/<graph>`, and route it
with a native governance rule. For replicas of the same API, keep one provider
and point it at a stable service URL.

`keep_alive_timeout_in_seconds` of these providers stays below Uvicorn's five
seconds. Otherwise Bifrost reuses connections the API has closed, and requests
fail with 502.

For tracing, start the gateway with the
[OpenTelemetry overlay](opentelemetry.md#run-the-overlay) so Compose also
installs the trace exporter.

The bundled gateway requires `OPENAI_GATEWAY_API_KEY` on inference, Files,
catalog, speech, and MCP requests. Bifrost loads it as one native virtual key whose
provider policies allow `lgos`, `coding-agent`, and `lgos-files`, plus only the
default graph, embedding, and speech models on `openai`. By default the graph
APIs and coding agent present the same key as `DEMO_GRAPH_GATEWAY_API_KEY` for
their model calls, so add any other `DEMO_API_OPENAI_*` model to the virtual
key's `openai` allowlist, or to the graph APIs' key if you give them one. The
key is
attached to only the fixed PostgreSQL Virtual MCP. Replace the demo value
before exposing the gateway and retain Bifrost's required `sk-bf-` prefix.

The dashboard and management API require the admin account that
`governance.auth_config` reads from `BIFROST_ADMIN_USERNAME` and
`BIFROST_ADMIN_PASSWORD`. Compose's startup reconciliation sends those
credentials with HTTP Basic authentication. Replace the demo values
before exposing Bifrost beyond a trusted development host, and follow Bifrost's
[authentication guidance](https://docs.getbifrost.ai/deployment-guides/config-json/client#authentication)
to configure an encryption key and restrict browser origins. A virtual key
protects the data plane; the admin account protects the management API.

The dedicated `lgos-files` provider enables Bifrost's normalized `file_upload`,
`file_list`, `file_retrieve`, `file_content`, and `file_delete` operations.
Normalized Files operations are disabled on the graph providers. A client sends
`provider=lgos-files` as a query parameter for Files operations, then sends the
returned native `file_id` to either graph provider. Bifrost does not store the
bytes or replace the ID with an S3 URL.

Bifrost routes Files and Batch operations through the same key pool, so the
provider's key sets `use_for_batch_api: true`. Despite the field name, Files
uploads fail before reaching the upstream service when no key is opted into
that pool.

## Configuration Boundary

All Bifrost custom providers use `openai` as their base provider. `lgos`
enables only model listing, native Responses, and the model-list passthrough.
`lgos-files` enables only Files operations and targets the standalone S3-backed
demo Files service.
Upstream base URLs omit `/v1`, and the providers on the Compose network enable
private-network access.

When a graph accepts OpenAI custom tools, add a `datasheet_overrides` entry
like the one for `server-tool`. Bifrost checks the **base provider** (`openai`)
and the unprefixed graph ID. Set both `supports_custom_tools` and
`supports_function_calling` so the gateway neither rewrites the tools as
functions nor drops them. The same flags on `simple-graph` let LGOS reject
an unregistered custom tool with the original OpenAI error.

Enable `responses`, `responses_stream`, `responses_retrieve`, and
`responses_cancel` explicitly under each custom graph provider's
`allowed_requests`. Leave `model_retrieve` off: Bifrost's `/openai/v1` model
detail carries only standard fields. The upstream is Bifrost's
built-in `openai` provider with `OPENAI_UPSTREAM_API_KEY`; graphs and Codex
reach it through `/v1`. A built-in
provider accepts every request type, so normalized requests without a
`provider` parameter, such as Files and Batches, reach the upstream account. The
virtual key's model allowlist still applies to requests that name a model.
Bifrost resolves no
environment reference in `base_url`, so the upstream URL is literal in
`config.json`. To use another OpenAI-compatible upstream, copy the file to the
gitignored `config.local.json` beside it, change `base_url`, and set
`DEMO_BIFROST_CONFIG=../configs/bifrost/config.local.json`. Bifrost loads this
configuration at startup, so
restart the service after changing it. The graph providers do not enable Chat
Completions or Responses-to-Chat fallback.

The client header allowlist forwards `Idempotency-Key`, `traceparent`, and
`tracestate` through managed Responses requests. The first supports safe
background-create retries; the others preserve distributed trace context. See
the [OpenTelemetry guide](opentelemetry.md#signal-ownership).

## Background Responses

The UIs create background Responses with an `lgos/<graph>` model.
The `lgos` provider targets the demo API, which owns the background engine.
Retrieve and cancel carry no model, so the UIs send the same provider
in Bifrost's `provider` query parameter; without it, Bifrost routes them to its
built-in `openai` provider, the upstream, which does not know LGOS Responses. See
[Background Mock](graphs/background-mock.md) for startup and
[Run Responses In The Background](../how-to-guides/background-responses.md) for
the lifecycle contract.

The gateway uses `DUMMY` only for its private upstream connections because LGOS
authentication is not enabled. This is separate from the required client-facing
virtual key. Replace each upstream key when its target application enforces
authentication.

Bifrost's MCP manager initializes only when its native config store is enabled.
The bundled configuration therefore uses an ephemeral SQLite database at
`/tmp/config.db`; the checked-in JSON remains the source of truth on every
restart, matching the demo's otherwise stateless gateway configuration.
The JSON declares the Virtual MCP's key assignment. On a fresh store, Bifrost
reconciles that bundle before its file-defined key, so Compose repeats
the idempotent attachment after startup and keeps the health check red until it
is visible. The configuration also sets `disable_auto_tool_inject=true`, so MCP
tools reach a model only when Chainlit or Open WebUI supplies their schemas;
unrelated calls do not inherit database access.

## Usage Accounting

Usage-based token and cost controls require provider-reported token counts.
LGOS returns aggregated usage on a completed Response, including the terminal
streaming Response. Providers that do not report usage produce no usage object.
The graphs' own model calls reach Bifrost as separate `openai/*` requests, which
it prices from its public price list. With the same virtual key, its token
counts include both a graph's reported usage and the upstream calls behind it.

Open WebUI and Chainlit use Bifrost native Responses when
`OPENAI_GATEWAY_TYPE=bifrost`, discover provider-qualified models from its
native `/v1/models` catalog, and send those IDs unchanged to native inference.
Neither client contains a provider list.

Run `just demo/test-bifrost --editable` after starting the gateway.
It checks the native Responses, Files, MCP, and model-metadata contracts.

See Bifrost's
[custom-provider documentation](https://docs.getbifrost.ai/providers/custom-providers)
for gateway-owned behavior.
