# Demo Settings And Commands

This reference describes the independently locked projects and Compose stack
under `demo/`. These commands and `DEMO_*` settings are not part of the
`langgraph-openai-serve` package API.

[`demo/.env.example`](https://github.com/ilkersigirci/langgraph-openai-serve/blob/main/demo/.env.example)
is the source of truth for demo environment values. Copy it to `demo/.env` and
customize it before starting services or running live integration tests.
Just loads it when present; exported environment variables take precedence.
Local tests, lint, formatting, type checks, and dependency synchronization can
run without it. This reference explains settings without duplicating their defaults.

## Projects

| Path | Purpose | Imports LGOS? |
| --- | --- | --- |
| `demo/api` | Example FastAPI and LangGraph application | Yes, from PyPI by default |
| `demo/files_api` | OpenAI-compatible Files service over S3, with document extraction | No |
| `demo/api-coding-agent` | Coding-agent showcase and persistent workspace (currently Codex) | Yes, from PyPI by default |
| `demo/ui/chainlit_ui` | Persistent OpenAI-protocol client | No |
| `demo/ui/openwebui` | Open WebUI Function sources and the command that installs them | No |
| `demo/docker` | Compose gateway configuration and service data directories | No |

Each Python project has its own `pyproject.toml`, virtual environment, and
`uv.lock`; `demo/` deliberately is not a uv workspace.

## Common Commands

Run these from the repository root. Configure `demo/.env` for service and
integration commands:

| Command | Purpose |
| --- | --- |
| `just demo/up <service>` | Start one Compose service and its dependencies; add `--dev` for checkout images or `--wait` to detach |
| `just demo/api [--editable] [--port <port>]` | Set up checkpoints and run one local graph API process |
| `just demo/background-worker [--editable]` | Run the independently deployed Hatchet worker for background Responses |
| `just demo/files [--port <port>]` | Run the independently locked local Files API process |
| `just demo/test-coding-agent [--editable]` | Check coding-agent shell execution, persisted edits, streaming, usage, and history through the running gateway |
| `just demo/test-openwebui` | Check the Open WebUI sync and the Generic Pipe against the running stack after an Open WebUI image change |
| `just demo/chainlit [--port <port>]` | Apply Chainlit migrations and run the local UI process |
| `just demo/marimo [--editable]` | Open the API notebook workspace |
| `just demo/sync-openwebui [<arguments>]` | Install the Open WebUI Functions through its API and set the Pipe's gateway valves; see [Open WebUI setup](open-webui.md#setup) |
| `just demo/compose` | Start the stack in dependency order and install the Open WebUI Functions when the `openwebui` profile is active |
| `just demo/compose --dev` | Build this checkout and run the same ordered startup |
| `just demo/compose --otel` | Run the ordered default stack with the OTEL overlay |
| `just demo/compose --dev --otel` | Build the checkout and run the ordered stack with the OTEL overlay |
| `just demo/compose --sso` | Run the ordered stack with OIDC login and each user's token sent to the gateway; combine with `--dev` or `--otel` |
| `just demo/compose --dev --chainlit-utils` | Build the checkout with Chainlit using an editable sibling [`chainlit-utils` checkout](docker.md#compose-modes) |
| `just demo/down` | Stop and remove every stack variant |
| `just demo/sync` | Synchronize every project from its lockfile |
| `just demo/test [--editable]` | Test every project, optionally overlaying the parent LGOS checkout |
| `just demo/test-postgres [--editable]` | Run API interrupt/Store persistence tests against PostgreSQL on port 3001 |
| `just demo/experiment <name> [--editable] [--no-langfuse] [--dataset <dataset>]` | Run a [Langfuse experiment](experiments.md) from `demo/api/experiments`, such as `lgos-rag`, with the host gateway's models; `--no-langfuse` records nothing, and `--dataset` runs a Langfuse dataset, such as `lgos-rag/curated`, instead of the Git-tracked cases |
| `just demo/test-background-gateway [--editable]` | Exercise create, streaming, new-client polling, cancellation, and idempotent replay through the selected gateway |
| `just demo/lint` | Check every project with Ruff |
| `just demo/format` | Format the Justfile and fix Python style in every project; accepts Ruff flags such as `--unsafe-fixes` |
| `just demo/type-check [--editable]` | Type-check every project |
| `just demo/check [--editable]` | Run tests, lint, type checks, and Compose validation |

Common service names are `lgos-db`, `lgos-demo-api`,
`lgos-api-coding-agent`, `lgos-background-worker`,
`lgos-files-api`, `lgos-postgres-mcp`, `lgos-bifrost`, `lgos-litellm`,
`lgos-chainlit`, and `lgos-openwebui`. Put arguments for the underlying command
after `--` when a recipe has its own options, for example
`just demo/test --editable -- -q`.

Use `just demo/` to list recipes in the `local`, `integration`, `checks`,
`docker prod`, and `docker dev` groups. Docker recipes use published images by
default, except the coding-agent service, which always builds locally. `--dev`
selects checkout builds and editable LGOS for both graph API projects. Shared recipes appear
in both Docker groups.

`just --usage demo/api` shows its options and defaults. The `--port` option
overrides the dotenv value; exported variables work too, for example
`LGOS_DEMO_API_PORT=3104 just demo/api`. Add Just's `--dry-run` before the recipe to
inspect commands. To validate Compose using the template without creating an
environment file, check both gateways in published, development, and telemetry
configurations:

```bash
just --dotenv-path demo/.env.example demo/compose-config
```

The local Chainlit process uses the host-reachable `DEMO_GATEWAY_HOST_URL`.
Open WebUI always runs its pinned published image. See the
[Chainlit](chainlit.md#run-the-ui) and [Open WebUI](open-webui.md#setup) guides.

`just demo/test-litellm --editable` and
`just demo/test-bifrost --editable` run the OpenAI SDK checks for the
respective bundled gateway. `just demo/test-background-gateway --editable`
selects the route from `OPENAI_GATEWAY_TYPE` and calls `lgos/background-mock`.
Override them with `--base-url` and `--model`, for example
`--model lgos/alice/background-mock` on a shared LiteLLM.
`OPENAI_GATEWAY_TYPE=litellm|bifrost` selects the
gateway used by both maintained UIs. Responses and Files use its normal
managed/native routes, and each graph's metadata is read through
[LiteLLM](../how-to-guides/openai-proxies.md#add-lgos-to-litellm) or
[Bifrost](bifrost.md#model-metadata).

## Stack Settings

| Setting | Purpose |
| --- | --- |
| `DEMO_IMAGE_TAG` | Tag selected for the published demo images; the coding-agent image is built locally |
| `DEMO_ENVIRONMENT` | Lowercase stack name, `local` by default, that sets the Hatchet namespace and telemetry environment. Give each stack on [shared services](shared-services.md) its own |
| `PUID` | Host user ID used by Compose services |
| `PGID` | Host group ID used by Compose services |
| `LGOS_*_PORT` | Host ports for the gateway, database, UIs, demo APIs, and Files API |
| `DEMO_GATEWAY_HOST_URL` | Gateway root used by the local Chainlit, API, worker, and notebook processes and integration tests |
| `OPENAI_GATEWAY_TYPE` | Gateway used by the demo UIs and model clients: `litellm` or `bifrost` |
| `COMPOSE_PROFILES` | Native Compose profiles; `.env.example` selects the bundled gateway via `${OPENAI_GATEWAY_TYPE}` and the bundled Open WebUI via `openwebui`. Leave either out to use a deployed one |
| `OPENAI_GATEWAY_BASE_URL` | Required gateway root without `/v1`; the example uses the selected service's Compose DNS name |
| `OPENAI_GATEWAY_API_KEY` | Shared static credential used by both UIs for model discovery, Responses, Files, speech, and MCP unless the [SSO overlay](docker.md#sso-overlay) sends each user's token; the bundled LiteLLM configuration uses it as its demo master key and Bifrost loads it as its scoped demo virtual key |
| `DEMO_GRAPH_GATEWAY_API_KEY` | Gateway credential the graph and coding-agent APIs use for their model calls. Defaults to `OPENAI_GATEWAY_API_KEY`; with the [SSO overlay](docker.md#sso-overlay) or in production, create a dedicated non-admin key in the gateway so the APIs never hold its admin key |
| `DEMO_AUDIO_STT_MODEL` | Gateway model ID both UIs use to transcribe microphone input through `/v1/audio/transcriptions`; Chainlit hides its microphone when empty |
| `DEMO_AUDIO_TTS_MODEL` | Gateway model ID both UIs use to speak answers through `/v1/audio/speech`; Chainlit hides its read-aloud button when empty |
| `DEMO_AUDIO_TTS_VOICE` | OpenAI voice for spoken answers; Chainlit defaults to `alloy` |
| `OPENAI_UPSTREAM_BASE_URL` | Root, without `/v1`, of the OpenAI-compatible upstream behind the bundled LiteLLM's `openai/*` models; defaults to the OpenAI API. Bifrost reads its upstream from `DEMO_BIFROST_CONFIG` |
| `OPENAI_UPSTREAM_API_KEY` | Upstream API key the bundled gateways use for their `openai/*` graph, embedding, and speech models |
| `DEMO_BIFROST_CONFIG` | Bifrost configuration file, relative to `demo/docker/apps/`. Point it at a gitignored `config.local.json` copy to change the upstream URL, which Bifrost cannot read from the environment |
| `LGOS_MCP_DB_PASSWORD` | Password for the dedicated read-only `lgos_mcp` PostgreSQL login; DBHub receives it through an interpolated individual connection field, so URL encoding is not required |
| `LGOS_MCP_AUTH_TOKEN` | Internal bearer token used by LiteLLM or Bifrost when it connects to DBHub |
| `DEMO_CHAINLIT_ENABLE_OAUTH_TOKEN_FORWARDING` | Forward the signed-in user's OAuth access token to the gateway instead of using the static Chainlit key when Chainlit runs outside Compose; the [SSO overlay](docker.md#sso-overlay) sets it. See [Chainlit login](chainlit.md#persistence-and-login) |
| `DEMO_SSO_ISSUER` | The OIDC issuer of the [SSO overlay](docker.md#sso-overlay), shared by both UIs' logins and LiteLLM's token validation, which finds its signing keys through the issuer's discovery document |
| `LITELLM_OIDC_AUDIENCE` | Audience those tokens must carry; both UIs request it with the `llm:invoke` scope the bundled LiteLLM requires |
| `DEMO_LITELLM_URL` | Public LiteLLM URL for its Admin UI SSO login with the SSO overlay |
| `LITELLM_CLIENT_ID`, `LITELLM_CLIENT_SECRET` | LiteLLM's OIDC client for that login |
| `DEMO_LITELLM_OAUTH_AUTHORIZATION_ENDPOINT`, `DEMO_LITELLM_OAUTH_TOKEN_ENDPOINT`, `DEMO_LITELLM_OAUTH_USERINFO_ENDPOINT` | The provider's endpoints for that login; LiteLLM does not use discovery |
| `BIFROST_ADMIN_USERNAME`, `BIFROST_ADMIN_PASSWORD` | Admin account for Bifrost's dashboard and management API, read by its `governance.auth_config`; Compose's startup reconciliation signs in with it. Replace the demo values before exposing Bifrost |
| `DEMO_LITELLM_IMAGE` | Required image reference; change it in `demo/.env` to select another compatible image. See [Docker Compose](docker.md#demo-services) |
| `RESTART_POLICY` | Restart policy for services configured by the OTEL overlay |
| `DEMO_OPENWEBUI_IMAGE` | Required image reference; change it in `demo/.env` to select another compatible image. See [Open WebUI setup](open-webui.md#setup) |
| `DEMO_OPENWEBUI_SECRET_KEY` | Open WebUI application secret; replace it outside local demos |

## Integration Test Settings

Live test recipes read their endpoints from the `DEMO_TEST_*` values in
`demo/.env.example`. The full gateway suites call the bundled gateway's
`lgos/<graph>` models and expect every graph enabled. Their native options can override those defaults:

```bash
just demo/test-postgres --uri postgresql://lgos:lgos@localhost:5432/lgos --editable
just demo/test-direct --base-url http://localhost:3104/v1 --files-url http://localhost:3106/v1
just demo/test-litellm --base-url http://localhost:3100/v1 -- --verbose
```

Use `just --usage demo/test-bifrost` for the endpoint options. `--editable` overlays the parent LGOS checkout;
arguments after `--` go to pytest. CI can export `DEMO_API_TEST_POSTGRES_URI`
and run `just demo/test-postgres --editable` without a dotenv file.

## OpenTelemetry Settings

These settings apply when using `just demo/compose --otel`,
optionally together with `--dev`:

| Setting | Purpose |
| --- | --- |
| `OTEL_COLLECTOR_GATEWAY_ENDPOINT` | Required. OTLP/HTTP base URL for the host or platform gateway |
| `OTEL_SERVICE_NAMESPACE` | Namespace default for application and Collector signals |
| `OTEL_HOST_NAME` | Required. Stable host identity added by the local Collector |

`DEMO_ENVIRONMENT` sets the `deployment.environment.name` of application and
Collector signals. The OTEL overlay uses the OpenTelemetry `always_on` sampler, so application
traces are exported without SDK sampling. The selected remote backend owns
retention.

The OTEL overlay requires both `OTEL_COLLECTOR_GATEWAY_ENDPOINT` and
`OTEL_HOST_NAME`; set them per machine in `demo/.env`. The endpoint URL scheme
controls transport security: use `https://` for TLS and `http://` only when the
gateway intentionally accepts cleartext OTLP/HTTP.

## Demo API Settings

The demo API and its worker run `lgos serve` and `lgos worker`. Their server
settings, including `LGOS_POSTGRES_URI`, `LGOS_INTERRUPT_TTL_MINUTES`,
`LGOS_BACKGROUND`, `LGOS_HATCHET_WORKER_SLOTS`, `LGOS_CORS_ORIGINS`, and
`LGOS_ENABLED_GRAPHS`, are described in
[Run The LGOS Server](../how-to-guides/server.md#settings).
The graphs share `OPENAI_GATEWAY_BASE_URL` with the UIs and call it with
`DEMO_GRAPH_GATEWAY_API_KEY`, which defaults to the UIs' key. Model calls use
`/v1`. The local API, worker, and notebook recipes set the gateway root to
`DEMO_GATEWAY_HOST_URL` and the key to `DEMO_GRAPH_GATEWAY_API_KEY`.

Graph-specific settings use the `DEMO_API_` prefix:

| Setting | Purpose |
| --- | --- |
| `DEMO_API_OPENAI_CHAT_COMPLETIONS_MODEL` | Gateway model ID for the Chat Completions graphs and the default of `simple-graph`'s `model` setting; it must call tools without reasoning-specific parameters |
| `DEMO_API_OPENAI_RESPONSES_MODEL` | Gateway model ID for the Responses graphs: `deep-research`, `file-input`, and `server-tool`. `simple-graph` also offers it through Chat Completions |
| `DEMO_API_OPENAI_EMBEDDING_MODEL` | Gateway embedding model ID used by `lgos-rag` |
| `DEMO_API_WEB_SEARCH_BACKEND` | `http` for self-hosted search or `openai` for the upstream Responses tool |
| `DEMO_API_WEB_SEARCH_URL` | SearXNG or Degoog JSON search endpoint used by the `http` backend |
| `DEMO_API_FILES_BASE_URL` | Central Files API read by the `file-input` and `deep-research` graphs. |
| `DEMO_API_FILES_DOCKER_URL` | The same Files API for the API containers. It must be the gateway's Files provider, which stores the attachments graphs receive by file ID. |
| `HATCHET_CLIENT_TOKEN` | Hatchet's native client credential shared by the demo API and worker; leave it out of committed files outside this local template. |
| `HATCHET_CLIENT_NAMESPACE` | Native Hatchet resource prefix shared by the demo API and worker; `.env.example` derives it from `DEMO_ENVIRONMENT`, so a worker runs only its own stack's jobs. |
| `HATCHET_CLIENT_OPENTELEMETRY_EXCLUDED_ATTRIBUTES` | Native SDK JSON list of span attributes to omit. The demo defaults to `["payload","additional_metadata"]`; trace propagation is preserved. |

The background demo uses the `create_hatchet_task` defaults: 30-minute
schedule and one-hour execution timeouts with no retries. Hatchet's data
retention decides how long Responses stay retrievable. Self-hosted deployments
should inject
any additional native `HATCHET_CLIENT_*` connection settings into both the API
and worker processes. The UIs show a background run's status and answer text as
they happen only on a tenant with
[durable streams](../how-to-guides/background-responses.md#enable-durable-streams);
without them, the final answer still arrives when the run ends.

The API serves the OpenAI routes at the package's default `/v1` prefix, which
the gateway wiring assumes. It also reads the package-owned
`LGOS_OPENAI_API_DOCS_ENABLED` and `LGOS_ENABLE_LANGFUSE` settings documented
in the package [Reference](../reference.md#settings). Langfuse's native
`LANGFUSE_TRACING_ENVIRONMENT`, which `.env.example` derives from
`DEMO_ENVIRONMENT`, labels the traces of the demo API, worker, and coding agent. Its settings model supports
a local `.env` file; the installed LGOS package itself reads only process
environment values or explicit constructor arguments.

## Coding Agent Settings

These settings belong to `demo/api-coding-agent`. Compose derives the base URL
and key from the gateway settings; the other defaults live in `demo/.env.example`.

| Setting | Purpose |
| --- | --- |
| `DEMO_CODING_AGENT_BASE_URL` | Responses base URL for Codex. Compose sets `${OPENAI_GATEWAY_BASE_URL}/v1`. |
| `DEMO_CODING_AGENT_API_KEY` | Model credential for Codex. Compose sets `DEMO_GRAPH_GATEWAY_API_KEY`; available inside the coding-agent container. |
| `DEMO_CODING_AGENT_MODEL` | Codex-compatible gateway model ID, defaulting to `DEMO_API_OPENAI_RESPONSES_MODEL`; separate from the public graph ID. |
| `DEMO_CODING_AGENT_TIMEOUT_SECONDS` | Active request time limit, excluding time waiting for another workspace request. Runtime cleanup may exceed the limit. |

See the [coding-agent graph guide](graphs/coding-agent.md) for its shared
workspace, container execution boundary, and invocation examples.

## Files API Settings

These settings belong only to the independent `demo/files_api` project.

| Setting | Purpose |
| --- | --- |
| `DEMO_API_FILES_PORT` | HTTP port used by `lgos-files-api`. |
| `DEMO_API_FILES_BUCKET` | Required S3-compatible bucket. |
| `DEMO_API_FILES_S3_ENDPOINT` | Optional S3-compatible endpoint; required by the Compose demo. |
| `DEMO_API_FILES_AWS_ACCESS_KEY_ID` | Required S3 access key passed explicitly to boto3. |
| `DEMO_API_FILES_AWS_SECRET_ACCESS_KEY` | Required S3 secret key passed explicitly to boto3. |
| `DEMO_API_FILES_AWS_DEFAULT_REGION` | Required S3 signing region passed explicitly to boto3. |
| `DEMO_API_FILES_MAX_UPLOAD_BYTES` | Largest accepted upload; the service defaults to OpenAI's 512 MiB, and the demo sets 32 MiB to fit its container's 64 MiB `/tmp`, where uploads are spooled. |
| `DEMO_API_FILES_MAX_CONCURRENT_EXTRACTIONS` | Documents extracted at once; the rest wait. Default `2`. |
| `DEMO_API_FILES_EXTRACTION_THREADS` | Threads xberg uses; size them to the container's CPU limit, since xberg otherwise sizes its pools, and its memory, by the host's cores. Default `1`. |
| `DEMO_API_FILES_EXTRACTION_TIMEOUT_SECONDS` | Longest extraction of one document once it has a slot; default `240`, below Open WebUI's 300-second wait, which starts at the upload. |

## Open WebUI Settings

These settings configure the Open WebUI container and `just demo/sync-openwebui`,
which also gives the Generic Pipe `OPENAI_GATEWAY_TYPE` and
`OPENAI_GATEWAY_BASE_URL` from [Stack Settings](#stack-settings).

| Setting | Purpose |
| --- | --- |
| `DEMO_OPENWEBUI_ADMIN_EMAIL` | Open WebUI's bootstrap admin, created only in an empty database |
| `DEMO_OPENWEBUI_ADMIN_PASSWORD` | Password of that admin; the SSO overlay disables password sign-in |
| `DEMO_OPENWEBUI_HOST_URL` | Open WebUI's URL from the host, where the sync runs |
| `DEMO_OPENWEBUI_FILES_PROVIDER` | The gateway's Files provider that Open WebUI's Files API requests select: `lgos-files` for Bifrost, `litellm_proxy` for LiteLLM |
| `DEMO_OPENWEBUI_SYNC_API_KEY` | An admin's API key for the sync, required by the SSO overlay; without it, the sync signs in as the bootstrap admin |
| `DEMO_OPENWEBUI_URL` | Public Open WebUI URL for the [SSO overlay](docker.md#sso-overlay); sets `WEBUI_URL` and the OIDC callback |
| `DEMO_OPENWEBUI_OAUTH_CLIENT_ID`, `DEMO_OPENWEBUI_OAUTH_CLIENT_SECRET` | The registered OIDC client for the SSO overlay |
| `DEMO_OPENWEBUI_OAUTH_SCOPES` | Scopes requested at SSO login, including the gateway's permission and `offline_access` |
| `DEMO_OPENWEBUI_OAUTH_AUTHORIZE_PARAMS` | Optional JSON authorize parameters for SSO login, such as an RFC 8707 `resource` |

See [Chainlit settings](chainlit.md#settings-reference),
[Open WebUI setup](open-webui.md#setup), and the
[example graph catalog](graphs/index.md)
for component-specific details.
