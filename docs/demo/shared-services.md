# Shared Services

One deployed LiteLLM and Open WebUI can serve every stack: the deployed one and
each developer's. `DEMO_ENVIRONMENT` names each stack in the services they
share, so stacks never run each other's background jobs or mix their traces:

| Shared service | `production` | `alice` |
| --- | --- | --- |
| LiteLLM model | `lgos/simple-graph` | `lgos/alice/simple-graph` |
| Hatchet namespace | `lgos-demo-production` | `lgos-demo-alice` |
| Langfuse and OpenTelemetry environment | `production` | `alice` |

Names are lowercase letters and digits, optionally joined by single hyphens.

## Develop Against Shared Services

1. In the **THIS STACK** block of `demo/.env`, set `DEMO_ENVIRONMENT` to your
   own name, such as `alice`, and replace every value that has a `Shared:`
   alternative: the gateway URL, your own virtual key, and the gateway's Files
   provider.
2. Optionally limit the demo API with `LGOS_ENABLED_GRAPHS='["simple-graph"]'`,
   then run `just demo/compose --dev`.
3. Once, have the gateway's operator
   [add one model](../how-to-guides/openai-proxies.md#add-lgos-to-litellm)
   for your stack: `lgos/alice/*`, with an address of your demo API that the
   gateway reaches, such as `http://10.0.0.20:3004/v1`. Your virtual key needs
   access to `lgos/alice/*`; `lgos/*` alone does not list your models. Your graph
   changes then appear by themselves.
4. When you retire the stack, have that model deleted, then run `just demo/down`.

The deployed stack uses `lgos/*` the same way. LiteLLM picks the more specific
name, so `lgos/alice/*` goes to your stack.

Only the deployment's operator runs `just demo/sync-openwebui` against the
shared Open WebUI, as `production`. Its Pipe already lists every model under
the namespace, so coordinate changes to the Function itself. Renaming a running
stack moves its background runs to a new Hatchet namespace; let running ones
finish first.

!!! warning "Only the gateway may reach the APIs"

    LGOS does not authenticate callers. It relies on LiteLLM, which
    authenticates users and enforces their model access, budgets, and usage
    logs. A caller who reaches an API port directly skips all of that and can
    claim any end user. Let only the gateway reach the published ports: allow
    its host in a firewall rule in Docker's `DOCKER-USER` chain, since
    published ports bypass `ufw`, or connect the gateway and the stacks
    through a private network with access rules. The coding agent runs shell
    commands for its callers, so do not add it to a shared gateway; only
    the bundled gateway routes to it.
