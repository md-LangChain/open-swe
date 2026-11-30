"""A managed invocation's LangSmith trace ends with its root run."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langsmith import Client, tracing_context
from langsmith.run_trees import RunTree
from typing_extensions import TypedDict

from managed_deepagents._run_input import ManagedCompiledAgent
from managed_deepagents._turn_trace import ManagedTurnTracer, turn_trace_config


class UserInterrupt(Exception):  # noqa: N818 - Agent Server's name
    """Stands in for ``langgraph_api.errors.UserInterrupt``, which is matched by name."""

    def __init__(self, message: str = "User interrupted the run") -> None:
        super().__init__(message)


class UserRollback(UserInterrupt):
    def __init__(self, message: str = "User requested rollback of the run") -> None:
        super().__init__(message)


class UserTimeout(Exception):  # noqa: N818 - Agent Server's name
    pass


def _superseded(strategy: str) -> str:
    return f"superseded by run 00000000-0000-4000-8000-000000000001 (multitask_strategy={strategy})"


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (None, "completed"),
        (asyncio.CancelledError(UserInterrupt(_superseded("interrupt"))), "superseded"),
        (asyncio.CancelledError(UserRollback(_superseded("rollback"))), "superseded"),
        (asyncio.CancelledError(UserInterrupt()), "cancelled"),
        (asyncio.CancelledError(UserRollback()), "cancelled"),
        (GeneratorExit(), "cancelled"),
        # Agent Server's ``asyncio.wait_for`` run deadline cancels with nothing to say why.
        (asyncio.CancelledError(), "failed"),
        (TimeoutError("run deadline exceeded"), "failed"),
        (asyncio.CancelledError(TimeoutError("run deadline exceeded")), "failed"),
        (asyncio.CancelledError(UserTimeout("run deadline exceeded")), "failed"),
        (asyncio.CancelledError(UserTimeout(TimeoutError("run deadline exceeded"))), "failed"),
        (asyncio.CancelledError(UserInterrupt("superseded by run x (or so it says)")), "cancelled"),
        (RuntimeError("provider failed"), "failed"),
    ],
)
def test_root_records_its_end_reason(failure: BaseException | None, reason: str) -> None:
    client = MagicMock(spec=Client)
    tracer = ManagedTurnTracer(client=client, project_name="test")
    root_id = uuid4()
    tracer.on_chain_start({}, {}, run_id=root_id)
    if failure is None:
        tracer.on_chain_end({"answer": "done"}, run_id=root_id)
    else:
        tracer.on_chain_error(failure, run_id=root_id)
    patch = _patches(client)[root_id]
    assert _metadata(patch)["end_reason"] == reason
    assert bool(patch.get("error")) == (reason == "failed")
    if failure is not None and reason == "failed":
        assert type(failure).__name__ in str(patch["error"])


def test_a_cancelled_root_that_timed_out_stays_failed_whatever_else_it_wraps() -> None:
    client = MagicMock(spec=Client)
    tracer = ManagedTurnTracer(client=client, project_name="test")
    root_id = uuid4()
    interrupt = UserInterrupt()
    interrupt.__cause__ = TimeoutError("deadline")
    tracer.on_chain_start({}, {}, run_id=root_id)
    tracer.on_chain_error(asyncio.CancelledError(interrupt), run_id=root_id)
    assert _metadata(_patches(client)[root_id])["end_reason"] == "failed"


def test_root_termination_closes_children_and_suppresses_late_spans() -> None:
    client = MagicMock(spec=Client)
    tracer = ManagedTurnTracer(client=client, project_name="test")
    root_id, tool_id, model_id, nested_id = uuid4(), uuid4(), uuid4(), uuid4()
    root = tracer.on_chain_start({}, {}, run_id=root_id, name="turn")
    tracer.on_tool_start({}, "input", run_id=tool_id, parent_run_id=root_id)
    tracer.on_chain_start({}, {}, run_id=nested_id, parent_run_id=tool_id)
    tracer.on_chat_model_start(
        {}, [[HumanMessage(content="hello")]], run_id=model_id, parent_run_id=root_id
    )
    tracer.on_chain_error(asyncio.CancelledError(UserInterrupt()), run_id=root_id)
    ended = {run_id: patch["end_time"] for run_id, patch in _patches(client).items()}
    assert ended == dict.fromkeys((root_id, tool_id, model_id, nested_id), root.end_time)

    patched = client.update_run.call_count
    posted = client.create_run.call_count
    # The work still unwinding reports in, and more of it starts.
    tracer.on_tool_end("late result", run_id=tool_id)
    tracer.on_llm_error(RuntimeError("late error"), run_id=model_id)
    late_id = uuid4()
    tracer.on_chain_start({}, {}, run_id=late_id, parent_run_id=nested_id)
    tracer.on_tool_start({}, "late", run_id=uuid4(), parent_run_id=late_id)
    tracer.on_chat_model_start(
        {}, [[HumanMessage(content="late")]], run_id=uuid4(), parent_run_id=root_id
    )
    tracer.on_chain_end({}, run_id=late_id)
    assert client.create_run.call_count == posted
    assert client.update_run.call_count == patched


def test_copies_share_the_invocation_lifecycle() -> None:
    client = MagicMock(spec=Client)
    tracer = ManagedTurnTracer(client=client, project_name="test")
    root_id, child_id = uuid4(), uuid4()
    tracer.on_chain_start({}, {}, run_id=root_id)
    copied = tracer.copy_with_metadata_defaults(metadata={"ls_agent_type": "subagent"})
    assert isinstance(copied, ManagedTurnTracer)
    copied.on_chain_start({}, {}, run_id=child_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)
    assert child_id in _patches(client)
    # The copy sees the ended root, so its late work is not sent.
    posted = client.create_run.call_count
    copied.on_chain_start({}, {}, run_id=uuid4(), parent_run_id=child_id)
    assert client.create_run.call_count == posted


def test_a_run_keeps_its_destinations_and_external_parent() -> None:
    client = MagicMock(spec=Client)
    original = LangChainTracer(
        client=client, project_name="destination", tags=["kept"], metadata={"team": "a"}
    )
    parent = RunTree(name="external request", run_type="chain", ls_client=client)
    with tracing_context(enabled=True, parent=parent):
        config = turn_trace_config(None, {"callbacks": [original]})
    assert config is not None
    manager = config["callbacks"]
    assert isinstance(manager, BaseCallbackManager)
    assert manager.parent_run_id == parent.id
    [tracer] = manager.handlers
    assert manager.inheritable_handlers == [tracer]
    assert isinstance(tracer, ManagedTurnTracer)
    assert (tracer.client, tracer.project_name, tracer.tags, tracer.tracing_metadata) == (
        client,
        "destination",
        ["kept"],
        {"team": "a"},
    )
    assert tracer.run_map[str(parent.id)] is parent
    # The invocation's lifecycle is its own: the caller's tracer is untouched.
    root_id = uuid4()
    tracer.on_chain_start({}, {}, run_id=root_id, parent_run_id=parent.id)
    assert str(root_id) not in original.run_map
    assert _created(client)[root_id]["parent_run_id"] == parent.id
    # A run with no parent goes to the tracer's own project.
    other_id = uuid4()
    tracer.on_chain_start({}, {}, run_id=other_id)
    assert _created(client)[other_id]["session_name"] == "destination"


def test_the_environment_tracer_is_replaced_too() -> None:
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client, project_name="from-env"):
        config = turn_trace_config(None, None)
    assert config is not None
    manager = config["callbacks"]
    assert isinstance(manager, BaseCallbackManager)
    [tracer] = [h for h in manager.handlers if isinstance(h, LangChainTracer)]
    assert isinstance(tracer, ManagedTurnTracer)
    assert tracer.project_name == "from-env"


def test_an_untraced_run_keeps_its_config() -> None:
    config: dict[str, Any] = {"configurable": {"thread_id": "t"}}
    with tracing_context(enabled=False):
        assert turn_trace_config(None, config) is config


def test_a_run_nested_in_a_traced_run_keeps_its_parents_tracer() -> None:
    client = MagicMock(spec=Client)
    seen: list[object] = []
    nested = RunnableLambda(lambda value: seen.append(turn_trace_config(None, None)) or value)
    tracer = LangChainTracer(client=client, project_name="test")
    RunnableLambda(nested.invoke).invoke("x", {"callbacks": [tracer]})
    assert seen == [None]


# ManagedCompiledAgent end to end.


class State(TypedDict, total=False):
    step: str


def _agent(node: Any) -> ManagedCompiledAgent:
    graph = (
        StateGraph(State)
        .add_node("first", lambda _: {"step": "first"})
        .add_node("work", node)
        .add_edge(START, "first")
        .add_edge("first", "work")
        .add_edge("work", END)
        .compile()
    )
    graph.__class__ = ManagedCompiledAgent
    return graph  # type: ignore[return-value]


def _stalled() -> tuple[asyncio.Event, Any]:
    started = asyncio.Event()

    async def work(_: State) -> State:
        started.set()
        await asyncio.Event().wait()
        return {}

    return started, work


@pytest.mark.parametrize(
    ("cancel", "reason"),
    [
        (UserInterrupt(_superseded("interrupt")), "superseded"),
        (UserInterrupt(), "cancelled"),
        (None, "failed"),
    ],
)
def test_a_cancelled_managed_run_ends_its_trace(cancel: BaseException | None, reason: str) -> None:
    client = MagicMock(spec=Client)

    async def run() -> None:
        started, work = _stalled()
        agent = _agent(work)
        task = asyncio.create_task(
            agent.ainvoke(
                {},
                {"run_name": "turn", "callbacks": [LangChainTracer(client=client)]},
            )
        )
        await started.wait()
        task.cancel(cancel)
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    root = _root(client, "turn")
    patches = _patches(client)
    assert _metadata(patches[root])["end_reason"] == reason
    assert bool(patches[root].get("error")) == (reason == "failed")
    # Every span the run opened was closed by the time its root was, and none after.
    assert set(_created(client)) <= patches.keys()
    assert all(patch["end_time"] <= patches[root]["end_time"] for patch in patches.values())


def test_a_managed_run_past_its_deadline_preserves_the_root_error() -> None:
    client = MagicMock(spec=Client)

    async def run() -> None:
        _, work = _stalled()
        agent = _agent(work)
        with tracing_context(enabled=True, client=client):
            await asyncio.wait_for(agent.ainvoke({}, {"run_name": "turn"}), timeout=0.1)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    patch = _patches(client)[_root(client, "turn")]
    assert _metadata(patch)["end_reason"] == "failed"
    assert "CancelledError" in str(patch["error"])


@pytest.mark.parametrize("use_async", [False, True])
def test_a_closed_managed_stream_is_cancelled_not_failed(use_async: bool) -> None:
    client = MagicMock(spec=Client)
    agent = _agent(lambda _: {"step": "work"})
    config: Any = {"run_name": "turn", "callbacks": [LangChainTracer(client=client)]}

    async def consume_one() -> None:
        stream = agent.astream({}, config)
        await anext(stream)
        await stream.aclose()

    if use_async:
        asyncio.run(consume_one())
    else:
        stream = agent.stream({}, config)
        next(stream)
        stream.close()
    patch = _patches(client)[_root(client, "turn")]
    assert _metadata(patch)["end_reason"] == "cancelled"
    assert not patch.get("error")


@pytest.mark.parametrize("use_async", [False, True])
def test_a_finished_or_failed_managed_run_records_why(use_async: bool) -> None:
    client = MagicMock(spec=Client)
    parent = RunTree(name="external request", run_type="chain", ls_client=client)

    def fail(_: State) -> State:
        raise RuntimeError("provider failed")

    for name, node in (("done", lambda _: {"step": "work"}), ("broken", fail)):
        agent = _agent(node)
        config: Any = {"run_name": name}
        with tracing_context(enabled=True, client=client, parent=parent):
            try:
                if use_async:
                    asyncio.run(agent.ainvoke({}, config))
                else:
                    agent.invoke({}, config)
            except RuntimeError:
                assert name == "broken"
    patches = _patches(client)
    assert _metadata(patches[_root(client, "done")])["end_reason"] == "completed"
    assert _metadata(patches[_root(client, "broken")])["end_reason"] == "failed"
    assert "provider failed" in str(patches[_root(client, "broken")]["error"])
    # Both stayed under the request that started them.
    for name in ("done", "broken"):
        assert _created(client)[_root(client, name)]["parent_run_id"] == parent.id


@pytest.mark.parametrize("use_async", [False, True])
def test_a_managed_run_with_tracing_metadata_keeps_its_nodes_in_its_trace(use_async: bool) -> None:
    """Tracing metadata on a run, such as a launched worker's ``ls_agent_type``, makes
    langchain-core hand the run's children its own copy of each tracer."""
    client = MagicMock(spec=Client)
    parent = RunTree(name="start_async_task", run_type="tool", ls_client=client)
    agent = _agent(lambda _: {"step": "work"})
    config: Any = {"run_name": "worker"}
    with tracing_context(
        enabled=True, client=client, parent=parent, metadata={"ls_agent_type": "subagent"}
    ):
        if use_async:
            asyncio.run(agent.ainvoke({}, config))
        else:
            agent.invoke({}, config)
    created = _created(client)
    assert len(created) == client.create_run.call_count
    worker = _root(client, "worker")
    assert created[worker]["parent_run_id"] == parent.id
    nodes = {run["name"]: run for run in created.values() if run["name"] in ("first", "work")}
    assert set(nodes) == {"first", "work"}
    for node in nodes.values():
        assert (node["parent_run_id"], node["trace_id"]) == (worker, parent.trace_id)


@pytest.mark.parametrize("use_async", [False, True])
def test_a_nested_managed_graph_shares_its_parents_trace(use_async: bool) -> None:
    client = MagicMock(spec=Client)
    child = _agent(lambda _: {"step": "child"})

    async def acall(state: State) -> State:
        return await child.ainvoke(state, {"run_name": "child"})

    def call(state: State) -> State:
        return child.invoke(state, {"run_name": "child"})

    parent = _agent(acall if use_async else call)
    config: Any = {"run_name": "turn", "callbacks": [LangChainTracer(client=client)]}
    if use_async:
        asyncio.run(parent.ainvoke({}, config))
    else:
        parent.invoke({}, config)
    posted = [call.kwargs["id"] for call in client.create_run.call_args_list]
    # Traced once, by the parent's tracer, with one end reason for the invocation.
    assert len(posted) == len(set(posted))
    patches = _patches(client)
    assert _metadata(patches[_root(client, "turn")])["end_reason"] == "completed"
    assert "end_reason" not in _metadata(patches[_root(client, "child")])


class _Starts(BaseCallbackHandler):
    """A callback bound beside a tracer, which must keep running once per run."""

    def __init__(self) -> None:
        self.roots = 0

    def on_chain_start(self, *args: Any, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        if parent_run_id is None:
            self.roots += 1


@pytest.mark.parametrize("use_async", [False, True])
def test_a_tracer_bound_to_the_graph_is_replaced_too(use_async: bool) -> None:
    """LangGraph merges a graph's bound callbacks into each call's, so a tracer bound with
    ``with_config`` would trace the run a second time beside its turn tracer."""
    client = MagicMock(spec=Client)
    starts = _Starts()
    tracer = LangChainTracer(client=client)
    agent = _agent(lambda _: {"step": "work"})
    bound = agent.with_config({"run_name": "turn", "callbacks": [tracer, starts]})
    if use_async:
        asyncio.run(bound.ainvoke({}))
    else:
        bound.invoke({})
    assert len(_created(client)) == client.create_run.call_count == 3
    assert _metadata(_patches(client)[_root(client, "turn")])["end_reason"] == "completed"
    assert starts.roots == 1
    # The bound graph is unchanged, so its next run is traced the same way.
    assert bound.config is not None
    assert bound.config["callbacks"] == [tracer, starts]


def test_a_cancelled_run_of_a_graph_with_a_bound_tracer_ends_its_trace() -> None:
    client = MagicMock(spec=Client)

    async def run() -> None:
        started, work = _stalled()
        agent = _agent(work).with_config(
            {"run_name": "turn", "callbacks": [LangChainTracer(client=client)]}
        )
        task = asyncio.create_task(agent.ainvoke({}))
        await started.wait()
        task.cancel(UserInterrupt(_superseded("interrupt")))
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    root = _root(client, "turn")
    root_updates = [
        call.kwargs for call in client.update_run.call_args_list if call.kwargs["run_id"] == root
    ]
    assert len(_created(client)) == client.create_run.call_count
    assert len(root_updates) == 1
    assert _metadata(root_updates[0])["end_reason"] == "superseded"
    assert not root_updates[0].get("error")


def _created(client: MagicMock) -> dict[UUID, Mapping[str, Any]]:
    return {call.kwargs["id"]: call.kwargs for call in client.create_run.call_args_list}


def _root(client: MagicMock, name: str) -> UUID:
    [run_id] = [run_id for run_id, run in _created(client).items() if run["name"] == name]
    return run_id


def _patches(client: MagicMock) -> dict[UUID, Mapping[str, Any]]:
    """Each run's last update."""
    return {call.kwargs["run_id"]: call.kwargs for call in client.update_run.call_args_list}


def _metadata(patch: Mapping[str, Any]) -> Mapping[str, Any]:
    extra = patch.get("extra")
    metadata = extra.get("metadata") if isinstance(extra, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}
