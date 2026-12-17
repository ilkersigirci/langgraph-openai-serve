# LangGraph Integration

A registered graph name becomes the OpenAI `model` value clients pass to
`/v1/responses` or `/v1/chat/completions`.

## Registration

`GraphRegistry` maps model names to `GraphConfig` values in its `graphs` dict:

```python
GraphRegistry(
    graphs={
        "chat": GraphConfig(
            graph=chat_graph,
            description="General-purpose chat graph.",
        ),
        "mcp-mock": GraphConfig(
            graph=mcp_mock_graph,
            description="Chat graph with asynchronously loaded tools.",
        ),
    }
)
```

`GraphConfig.graph` can be a compiled graph, sync factory, or async factory.
Async factories support setup such as MCP-style tool discovery before creating
a compiled graph.

## Adaptation

The default graph contract is:

- input: `{"messages": langchain_messages}`
- output: the last `AIMessage` in `result["messages"]`

Use `request_to_input`, `context_factory`, and `output_to_message` when the graph
has custom input, output, or context schemas. Those adapters keep the public HTTP
surface OpenAI-compatible while letting the graph stay idiomatic LangGraph.

Graphs that use LangGraph's `MessagesState` (or a `messages` channel reduced by
`add_messages`) explicitly decide which completed messages belong to their
conversation state. Shared-key subgraphs can update that channel directly;
private subgraphs must map selected results back in their wrapper. This state
choice does not, by itself, select live token streaming or concatenate several
messages into one OpenAI response.

### Context Versus Config

LGOS keeps LangGraph's invocation channels separate:

```python
graph.astream(
    graph_input,
    context=runtime_context,
    config=runnable_config,
)
```

- `graph_input` contains mutable workflow state, including converted messages.
- `runtime_context` starts with optional validated `GraphConfig.client_settings`
  settings and can be composed with server-owned values by
  `GraphConfig.context_factory(request, settings)`. Settings used directly must
  also be the graph's `context_schema`; every non-null factory result requires a
  context schema. LangGraph applies its native schema coercion when it runs the
  graph. Nodes receive the result as `runtime.context` on an injected
  `Runtime[Context]`.
- `runnable_config` contains callbacks and execution identity. For an
  interrupt-enabled graph, LGOS derives `config["configurable"]["thread_id"]`
  from the server's checkpoint scope, registered model, and server-generated
  run UUID. LGOS also adds a stable run name and request/model/operation
  correlation metadata for tracing.
  LangGraph also propagates the primitive configurable checkpoint `thread_id`
  to callbacks during interrupt-enabled execution.

Application settings that nodes consume belong in typed runtime context, not in
the configurable section of `RunnableConfig`. The internal checkpoint key is
different: the checkpointer needs it to restore state before node execution, so
it remains execution configuration. It is intentionally scoped by a
server-trusted value plus model and run; it is not derived from a UI conversation
ID.

Because LGOS supports Python 3.11 and newer, callback/config context propagates
automatically to nested async runnable calls. Node functions only need an
injected `RunnableConfig` when they inspect or modify execution configuration;
they do not need one solely to pass `config` to a nested model's `ainvoke()`.

See [Custom Graphs](../tutorials/custom-graphs.md#runtime-context) for a typed
server-owned context example and
[Configure LangGraph Runtime Settings](../how-to-guides/langgraph-runtime-settings.md)
for public settings, discovery, and request handling. LangGraph's official
[runtime](https://reference.langchain.com/python/langgraph/runtime/Runtime),
[streaming](https://docs.langchain.com/oss/python/langgraph/streaming), and
[persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
documentation for the underlying conventions.

## Runner Behavior

LGOS uses LangGraph's stable v2 output wrapper so interrupt handling remains
durable. Every request runs through `stream_run()`; the OpenAI response mode
selects its LangGraph stream modes, and server tools additionally need
intermediate updates.

=== "Complete response"

    When `stream` is omitted or `false`, `stream_run()` requests only root
    `values`, exactly like LangGraph's `ainvoke()`, plus root `updates` for
    requests selecting server tools so LGOS can collect native call/result
    items. It does not subscribe to message deltas, encode SSE, or include
    transient commentary. Both response modes use the same Responses item
    builder and consume interrupts from LangGraph's native v2 execution results.

=== "SSE response"

    When `stream=true`, the route returns an SSE response backed by
    `stream_run()`. The runner consumes `custom` and `values`, plus `updates` for
    requests selecting server tools. It also consumes `messages` for live text
    whether or not server tools are selected. Non-empty text from every
    `AIMessageChunk` in the graph's `messages` stream becomes a text chunk.
    Returning a message through the graph's `messages` state is not a
    live-streaming signal.
    Root-node updates expose selected tool activity while model tokens stream
    immediately; nested updates remain private. Graphs keep intermediate model
    text private by tagging those model calls with LangGraph's `nostream` tag;
    tool selection does not disable streaming for other model calls.
    The protocol adapter maps `status_event()` values to standard Responses
    commentary messages. Chat Completions ignores custom events. Root value
    parts supply the durable final output and complete interrupt set; LGOS
    accumulates parallel interrupts when LangGraph emits them across multiple
    parts. After execution quiesces, LGOS renders that native set as one
    complete interrupt batch. Unknown custom events stay private.

=== "Background response"

    When `background=true`, the HTTP request validates the request, submits it
    to the background engine, and returns without invoking the graph. The
    worker runs the foreground path above that matches the request's `stream`
    value, so interrupts and output rendering behave the same. See
    [Run Responses In The Background](../how-to-guides/background-responses.md).

Internal model calls that must not reach the assistant text stream carry
LangGraph's `nostream` tag, for example `ChatOpenAI(..., tags=[TAG_NOSTREAM])`
with `TAG_NOSTREAM` from `langgraph.constants`.
Graph authors must follow the
[assistant text parity contract](openai-compatibility.md#assistant-text-parity)
because a graph cannot retract an intermediate draft after it has streamed it.

Interrupt runs use exit durability and drain graph execution before exposing a
durable tool-call batch. A `GraphRegistry.run_coordinator` lease covers state
inspection, validation, and execution; busy leases fail with HTTP 409. LGOS
retains only checkpoints it has exposed as an interrupt and otherwise performs
best-effort terminal cleanup. The complete lifecycle is specified in
[OpenAI compatibility](openai-compatibility.md#durable-validation-and-recovery).

One prepared-run async context owns that lease and its checkpoint disposition.
State is left untouched until execution starts, becomes cleanup-eligible while
execution is incomplete, and becomes retained only when the runner commits a
validated interrupt batch. The context deletes terminal or incomplete temporary
state before releasing the lease. Cleanup is idempotent, shielded from outer
request cancellation, and never replaces an execution or cancellation failure.

The graph therefore needs an async checkpointer implementing `aget_tuple()`,
`aput()`, `aput_writes()`, and `adelete_thread()`, plus a coordinator shared by
all workers. See
[PostgreSQL Coordination](../reference.md#postgresql-coordination) for the
production adapter.

!!! note "Several questions in one node"

    LGOS uses LangGraph's native interrupt IDs as continuation identity. Every
    `interrupt()` call has its own ID, so a node may ask several questions, one
    pause at a time. LangGraph reruns the node from its start after each answer:
    keep the calls in the same order, and make any work before them safe to
    repeat. See LangGraph's
    [rules of interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts#rules-of-interrupts).

### Paused Runs Across Deployments

Paused state resumes against the graph implementation currently selected by
the model. Drain, expire, migrate, or route pending operations before changing
state schemas, pending nodes, or interrupt order. Keep the checkpoint scope
stable when a release must resume old state; otherwise keep the old release
routable. See LangGraph's official
[backward-compatibility contract](https://docs.langchain.com/oss/python/langgraph/backward-compatibility).

Status updates use LangGraph's native
[`custom` stream mode](https://docs.langchain.com/oss/python/langgraph/streaming#stream-custom-data).
No middleware is needed. Graph code emits a status exactly where it has enough
application context to describe the long-running work in user-facing language.

See [Custom Graphs](../tutorials/custom-graphs.md) for runnable examples.

### Direct Runner Calls

Python callers use `run_langgraph(request, messages, registry)` or
`run_langgraph_stream(request, messages, registry)` from
`langgraph_openai_serve.graph.runner`. Both accept a protocol-neutral
`GraphRequest` and a list of LangChain `BaseMessage` values. HTTP request decoding
belongs to the corresponding API adapter; the graph runner imports neither API's
request types.

`run_langgraph()` returns the final `AIMessage` or `LangGraphInterruptBatch`
directly. The streaming helper yields text and custom events followed by that
same output type. Both helpers prepare the run and close it before they return
or yield that output, so a caller can resume a paused run at once.

When continuing a paused run, pass the decoded `InterruptResume` as `resume=`.
Pass a server-trusted `checkpoint_scope=` consistently on the initial invocation
and every resume. The helpers delegate to the same `prepare_run()` and
`stream_run()` used by both HTTP routes. A run without streaming requests only
root graph values, exactly like LangGraph's `ainvoke()`.

The demo's `api/notebooks/graph_runner.py` compares direct execution with
Responses SDK calls. Open it with
`just demo/marimo --editable`.

## Request Cancellation

For streaming Responses and Chat Completions (`stream=true`), LGOS ties graph
iteration to the HTTP response lifetime. A request-scoped FastAPI dependency
owns the producer task and memory channel behind `StreamingResponse`. When the
client disconnects, dependency cleanup cancels that producer once and awaits it,
which closes the graph stream, then releases the prepared run. Every graph run
also reads LangGraph's stream from its own asyncio task. AnyIO cancellation,
which Starlette and the in-memory background engine use, repeats at every
await, and that leaves LangGraph node tasks running in parallel steps or once a
stream reads message or custom events or subgraphs. The task receives a single
cancellation instead, so cancelling any run, through asyncio or AnyIO, stops its
graph work. This uses the normal OpenAI streaming connection; LGOS adds no
custom cancellation route, header, or SSE event.

!!! warning "Cancellation is cooperative"

    Asynchronous work stops at cancellation points. Blocking code may continue,
    and a proxy that keeps consuming the upstream response also keeps the graph
    alive. The upstream model provider decides whether closing its connection
    stops remote generation or billing. This path does not cover `stream=false`
    and does not create a durable, addressable cancellation record.
