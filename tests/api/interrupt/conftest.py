from typing import Any

import pytest
from anyio import Event
from fastapi import FastAPI
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langgraph_openai_serve import (
    GraphConfig,
    GraphFeature,
    GraphRegistry,
    LanggraphOpenaiServe,
)
from langgraph_openai_serve.graph.interrupt import InMemoryRunCoordinator
from tests.graph.support.interrupt import (
    InterruptAnswerState,
    make_interrupt_graph,
    make_multi_interrupt_graph,
    make_multiple_interrupts_in_one_node_graph,
    make_nested_multi_interrupt_graph,
    make_nested_multiple_interrupts_in_one_node_graph,
    make_parallel_interrupt_graph,
    make_parallel_nested_interrupt_graph,
)

from .support import (
    CHECKPOINT_SCOPE_HEADER,
    CONCURRENT_MODEL,
    INVALID_PAYLOAD_MODEL,
    MODEL,
    MULTI_TURN_MODEL,
    NESTED_MODEL,
    NESTED_MULTI_TURN_MODEL,
    NESTED_ONE_NODE_MULTI_TURN_MODEL,
    ONE_NODE_MULTI_TURN_MODEL,
    PARALLEL_MODEL,
)


@pytest.fixture
def fastapi_app(sqlite_checkpointer: AsyncSqliteSaver) -> FastAPI:
    resume_entered = Event()
    resume_release = Event()
    side_effects = {"count": 0}

    async def concurrent_approval(
        _state: InterruptAnswerState,
    ) -> dict[str, list[str]]:
        decision = interrupt({"question": "concurrent"})
        side_effects["count"] += 1
        resume_entered.set()
        await resume_release.wait()
        return {"answers": [str(decision)]}

    concurrent_graph = (
        StateGraph(InterruptAnswerState)
        .add_node("approve", concurrent_approval)
        .add_edge(START, "approve")
        .add_edge("approve", END)
        .compile(checkpointer=sqlite_checkpointer)
    )

    def empty_answers(_request: Any, _messages: Any) -> dict[str, list[str]]:
        return {"answers": []}

    def render_answers(output: dict[str, list[str]]) -> AIMessage:
        return AIMessage(content=",".join(output["answers"]))

    def render_sorted_answers(output: dict[str, list[str]]) -> AIMessage:
        return AIMessage(content=",".join(sorted(output["answers"])))

    def interrupt_config(graph: Any, **kwargs: Any) -> GraphConfig:
        return GraphConfig(
            graph=graph,
            description="DUMMY",
            features={GraphFeature.INTERRUPTS},
            **kwargs,
        )

    graph_registry = GraphRegistry(
        graphs={
            MODEL: interrupt_config(
                make_interrupt_graph(checkpointer=sqlite_checkpointer),
            ),
            PARALLEL_MODEL: interrupt_config(
                make_parallel_interrupt_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_sorted_answers,
            ),
            MULTI_TURN_MODEL: interrupt_config(
                make_multi_interrupt_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_answers,
            ),
            CONCURRENT_MODEL: interrupt_config(
                concurrent_graph,
                request_to_input=empty_answers,
                output_to_message=lambda output: AIMessage(
                    content=output["answers"][0]
                ),
            ),
            INVALID_PAYLOAD_MODEL: interrupt_config(
                make_interrupt_graph(
                    {"value": float("nan")},
                    checkpointer=sqlite_checkpointer,
                ),
            ),
            NESTED_MODEL: interrupt_config(
                make_parallel_nested_interrupt_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_sorted_answers,
            ),
            NESTED_MULTI_TURN_MODEL: interrupt_config(
                make_nested_multi_interrupt_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_answers,
            ),
            ONE_NODE_MULTI_TURN_MODEL: interrupt_config(
                make_multiple_interrupts_in_one_node_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_answers,
            ),
            NESTED_ONE_NODE_MULTI_TURN_MODEL: interrupt_config(
                make_nested_multiple_interrupts_in_one_node_graph(sqlite_checkpointer),
                request_to_input=empty_answers,
                output_to_message=render_answers,
            ),
        },
        run_coordinator=InMemoryRunCoordinator(),
    )
    app = (
        LanggraphOpenaiServe(
            registry=graph_registry,
            checkpoint_scope=lambda request: request.headers.get(
                CHECKPOINT_SCOPE_HEADER,
                "default",
            ),
        )
        .bind_openai_api()
        .app
    )
    app.state.resume_entered = resume_entered
    app.state.resume_release = resume_release
    app.state.side_effects = side_effects
    return app
