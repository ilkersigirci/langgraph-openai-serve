# Use An OpenAI-Compatible Proxy

Direct LGOS is the protocol reference, while the maintained demo UIs enter
through either LiteLLM or Bifrost. A proxy must carry the native Responses
contract without an LGOS-specific response adapter or plugin. LiteLLM and
Bifrost remain deployment choices and are not part of the package.

## Native Responses Requirements

Configure a standard `/v1` OpenAI base URL and verify the proxy preserves:

- `POST /v1/responses`, including `store: false`, `safety_identifier`, `user`,
  string-valued `metadata`, client function tools, registered custom tools, and
  `web_search`;
- typed Responses SSE events, item IDs, output indices, sequence numbers, and
  assistant `phase` values;
- complete `function_call` items and matching `function_call_output` items for
  stateless tool continuation;
- complete `custom_tool_call` and `custom_tool_call_output` items for
  LGOS-executed custom tools;
- `previous_response_id` plus matching `function_call_output` items for
  interrupt continuation;
- background creation, `GET /v1/responses/{response_id}`, and
  `POST /v1/responses/{response_id}/cancel`, with the opaque ID sufficient for
  lifecycle routing after both client and gateway restarts;
- standard OpenAI error `type`, `param`, and `code` values;
- Files upload, list, retrieve, content, and delete operations through one file
  namespace independent of graph routing; and
- downstream disconnect propagation to the upstream streaming request.

LGOS does not require the proxy to retain Responses itself. Foreground work
rejects `store: true`; an opted-in background graph accepts it, and the
background engine keeps the result either way. `conversation` remains
unsupported, and `previous_response_id` is reserved for interrupt resumes. The
client owns the ordinary conversation input ledger. A proxy must not silently
turn `store: false` into a stored response.

The model IDs of `GET /v1/models` are sufficient for ordinary graph selection. A
client that uses LGOS descriptions, feature discovery, or runtime-settings forms
also needs each model's namespaced `lgos` property. Gateways build that list
themselves and drop the property unless you set up
[LiteLLM](#add-lgos-to-litellm) or [Bifrost](#add-lgos-to-bifrost) as
described below. It improves presentation but is not a prerequisite for a
standard Responses request.

## Verify The Deployed Version

Test the actual image digest and configuration with the ordinary OpenAI SDK.
At minimum cover non-streaming and streaming text, more than one commentary
item, function continuation, file upload and input, standard errors, and
disconnect cleanup. A proxy that returns valid final text can still be
incompatible if it synthesizes a new stream or drops `phase` and call IDs.

| Path | Current demo result | Intended use |
| --- | --- | --- |
| Direct LGOS | Full maintained contract | Protocol reference and diagnostics |
| LiteLLM managed routing | Native streaming, commentary, Files, file input, continuation, LGOS model metadata, successful Responses spend logging, and upstream error `type` and `param` pass; error `message` and `code` are rewritten | LiteLLM-selected UI inference, discovery, and Files |
| Bifrost passthrough `GET /openai_passthrough/v1/models` | Complete LGOS model metadata of one API | Bifrost-selected UI discovery and settings |
| Bifrost normalized route | Native Responses fields, Files, file input, commentary `phase`, continuation, `store: false`, and upstream error `type` and `param` pass; LGOS model metadata is unavailable | Bifrost-selected UI inference and Files |

These results describe the bundled configuration. Exact image tags and digests
are provided by `DEMO_LITELLM_IMAGE` in `demo/.env.example` for LiteLLM and
`demo/docker/apps/bifrost.yml` for Bifrost.

The [demo Docker guide](../demo/docker.md) documents the pinned LiteLLM image,
native-stream configuration, and test command, and the
[Bifrost guide](../demo/bifrost.md) the bundled Bifrost configuration. Do not
hide an upstream failure with a Chat fallback or LGOS-specific response field.

### Background Lifecycle Matrix

The background path is tested separately because create-only routing is not
enough. Retrieval, resuming, and cancellation carry only the saved Response ID;
a gateway must route that ID to any LGOS API replica using the same background
engine. See [how each gateway reports a stream's end](background-responses.md#gateway-compatibility).

| Pinned path | Background create, poll, cancel | Background stream and resume | Constraint |
| --- | --- | --- | --- |
| Direct LGOS | Pass | Pass | Replicas must use the same background engine. |
| LiteLLM managed `/v1` | Pass | Pass with the `homeserver-litellm` image; upstream LiteLLM cannot resume | Preserve LiteLLM's opaque client-visible ID; LGOS emits whole-second `created_at` values for LiteLLM parser compatibility. |
| Bifrost `/openai/v1` | Pass | Pass | Send the create model's provider prefix, such as `lgos`, as the `provider` query parameter on retrieve, resume, and cancel; without it, Bifrost uses its built-in `openai` provider. |

These are results for the pinned demo images and configurations, not promises
about other gateway releases. Run
`just demo/test-background-gateway --editable` against the exact route you plan
to expose. Test with a newly constructed SDK client and restart the gateway
between create and retrieve as part of deployment acceptance.

## Routing

A gateway may expose provider-qualified model IDs such as
`lgos/simple-graph`. Its native Responses route may require a documented
provider selector or may translate the prefix itself. Keep that behavior in
gateway configuration and send the unqualified graph name upstream. Clients
connected directly to LGOS use the registered graph name unchanged.

LiteLLM's documented
[Responses endpoint](https://docs.litellm.ai/docs/response_api) streams
natively only from deployments whose `model_info` sets
`supports_native_streaming: true`, whether they come from `config.yaml` or the
database. [Add LGOS](#add-lgos-to-litellm) that way.

The demo's LiteLLM option uses the pinned public `homeserver-litellm` image, configured
to honor the deployment capability and preserve text deltas and commentary
through managed `/v1/responses`. `DEMO_LITELLM_IMAGE` can select an alternative
compatible image; see [Docker Compose](../demo/docker.md#demo-services) for
configuration and validation. The integration suite checks native text deltas
and commentary through both demo graph providers.

The maintained UIs use `OPENAI_GATEWAY_TYPE=litellm|bifrost`. With either
gateway they list `GET /v1/models`, read the `lgos` metadata of the models under
their prefix, and send the listed ID unchanged with Responses requests:

| Gateway | LGOS metadata | Responses | Files |
| --- | --- | --- | --- |
| LiteLLM | `/v1/models` | Managed `/v1/responses` | `/v1/files` with `provider=litellm_proxy` |
| Bifrost | [Passthrough](#add-lgos-to-bifrost) | Native `/openai/v1/responses` | `/v1/files` with `provider=lgos-files` |

LiteLLM's routing, accounting, policy, retry, and fallback features stay
available for inference. Bifrost's native Responses route preserves `phase`,
multiple commentary items, file input, function continuation, and upstream error
`type` and `param`.

LiteLLM recovers managed deployment routing from its opaque Response ID.
Bifrost routes model-less retrieve and cancel by the `provider` query
parameter, which OpenAI SDKs send with `extra_query`.

## Add LGOS To LiteLLM

### With The `homeserver-litellm` Image

One wildcard model covers every graph of an API, including those it adds later.
The public
[`homeserver-litellm` image](https://github.com/ilkersigirci/homeserver-docker/tree/main/Dockerfiles/LiteLLM#upstream-model-metadata)
keeps each graph's LGOS metadata on `GET /v1/models` for any deployment whose
Model Info sets `"upstream_model_metadata": true`. Add the model:

=== "Admin UI"

    Use **Model Management → Add Model**:

    | Field | Value |
    | --- | --- |
    | Provider | LiteLLM Gateway |
    | LiteLLM Model Name(s) | **Custom Model Name (Enter below)**, then `litellm_proxy/*` |
    | Public Model Name | `reports/*` |
    | API Base | The API's `/v1` URL as LiteLLM reaches it |
    | API Key | The API's key, or `DUMMY` for an API without one |
    | Advanced Settings → Model Info | `{"supports_native_streaming": true, "upstream_model_metadata": true}` |

=== "config.yaml"

    ```yaml
    model_list:
      - model_name: reports/*
        litellm_params:
          model: litellm_proxy/*
          api_base: http://10.0.0.20:8000/v1
          api_key: DUMMY
        model_info:
          supports_native_streaming: true
          upstream_model_metadata: true
    ```

Clients call a graph as `reports/chat`. A new graph works at once, and LiteLLM
lists it within about 17 minutes, or right after a LiteLLM restart. Changed
metadata of a listed graph appears within 30 seconds. `litellm_proxy` is
LiteLLM's name for the provider type, so keep it as is: the Public Model Name
alone sets your prefix.

One wildcard covers one API address. Give every further API its own prefix, such
as `sales/*` or `reports/ankara/*`; the more specific name wins, and each
separate entry sets `upstream_model_metadata: true` on its own Model Info. A
key or team needs access to each prefix it should list.

!!! warning "The same Public Model Name means replicas"

    LiteLLM balances requests between two models with the same name. Use it only
    for copies of one API that serve the same graphs and share PostgreSQL and the
    background engine.

If the API acts for the user in `safety_identifier`, enable the image's
[`caller_identity.stamp` callback](https://github.com/ilkersigirci/homeserver-docker/tree/main/Dockerfiles/LiteLLM#caller-identity)
and add `"caller_identity": true` to the Model Info. LiteLLM then sends the
authenticated user's ID; without it, clients can name any user.

### With The Official Image

The official image needs one model per graph, with a copy of the graph's
metadata. Print its Model Info from the API:

```bash
curl -fsS http://10.0.0.20:8000/v1/models/chat |
  jq -ec 'select(.lgos) | {lgos, supports_native_streaming: true}'
```

=== "Admin UI"

    Use **Model Management → Add Model**:

    | Field | Value |
    | --- | --- |
    | Provider | OpenAI |
    | LiteLLM Model Name(s) | **Custom Model Name (Enter below)**, then `openai/chat` |
    | Public Model Name | `reports/chat` |
    | API Base | The API's `/v1` URL as LiteLLM reaches it |
    | OpenAI API Key | The API's key, or `DUMMY` for an API without one |
    | Advanced Settings → Model Info | The printed JSON |

=== "config.yaml"

    Paste the printed JSON as `model_info`:

    ```yaml
    model_list:
      - model_name: reports/chat
        litellm_params:
          model: openai/chat
          api_base: http://10.0.0.20:8000/v1
          api_key: DUMMY
        model_info: {"lgos": {"description": "Chat"}, "supports_native_streaming": true}
    ```

Clients read the copy as `model_info.lgos` from LiteLLM's `GET /model/info`.
Replace it after a release that changes the graph.

!!! warning "The demo UIs need the `homeserver-litellm` image"

    They read the metadata from `GET /v1/models`, where the official image drops
    it. With that image, they list the graphs with **Limited functionality**.

## Add LGOS To Bifrost

Add each API as a custom provider in Bifrost's `config.json`. Its catalog lists
the graphs by itself but drops their metadata, so also let clients read the
API's own model list through Bifrost's passthrough, and nothing else:

```json
{
  "providers": {
    "reports": {
      "keys": [{"name": "reports", "value": "DUMMY", "models": ["*"], "weight": 1.0}],
      "network_config": {
        "base_url": "http://10.0.0.20:8000",
        "allow_private_network": true,
        "keep_alive_timeout_in_seconds": 4
      },
      "passthrough": {
        "allowed_routes": [{"methods": ["GET"], "path": "/v1/models"}]
      },
      "custom_provider_config": {
        "base_provider_type": "openai",
        "allowed_requests": {
          "list_models": true,
          "responses": true,
          "responses_stream": true,
          "responses_retrieve": true,
          "responses_cancel": true,
          "passthrough": true
        }
      }
    }
  }
}
```

Keep `keep_alive_timeout_in_seconds` below Uvicorn's five seconds. Otherwise
Bifrost reuses connections the API has closed, and requests fail with 502.

A client names the provider in a header and gets the graphs without its prefix:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:3000/openai_passthrough/v1",
    api_key="sk-bf-...",
    default_headers={"x-model-provider": "reports"},
)
metadata = {model.id: model.model_extra["lgos"] for model in client.models.list()}
print(metadata["chat"]["description"])
```

The virtual key must allow the provider. See the demo's
[Bifrost gateway](../demo/bifrost.md) for the complete configuration, including
Files, MCP, and two APIs under one prefix.

## Direct Chat Compatibility

Chat Completions remains available for direct compatibility clients running
simple graphs. If such a client is placed behind a proxy, verify modern tool
calls, metadata, usage, and stream cancellation separately. Complex features
such as streaming status commentary, checkpointed persistence, selecting
server tools, and interrupts use the Responses API.

## Request Correlation

Forward a trusted gateway-generated `X-Request-ID` unchanged. At the first
trusted edge, discard or replace a public client's value unless the deployment
explicitly permits caller-controlled correlation data. LGOS validates only the
header's shape; never use it for identity or authorization. See
[Production Logging and Request Correlation](production-logging.md#lgos-responsibilities).
