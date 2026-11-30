"""Tests for steering: channel messages delivered to an agent while its run is active."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph_sdk.runtime import ServerRuntime

from managed_deepagents import define_deep_agent
from managed_deepagents import runtime as runtime_mod
from managed_deepagents._ingress_runs import start_ingress_run
from managed_deepagents._steering import (
    TAKEABLE_METADATA_KEY,
    SteeringMiddleware,
)

THREAD = "thread_1"
USER = "user_1"
OTHER_USER = "user_2"
CONFIG = {"configurable": {"thread_id": THREAD, "langgraph_auth_user_id": USER}}
TAKEN = "taken: by the active run"


class _RecordingChatModel(GenericFakeChatModel):
    """A fake model that records the messages each call received."""

    call_history: list[dict[str, Any]] = []  # noqa: RUF012  # pydantic copies mutable defaults per instance

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # test model: ignores its tools
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.call_history.append({"messages": messages, "kwargs": kwargs})
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _model(*replies: AIMessage) -> _RecordingChatModel:
    return _RecordingChatModel(messages=iter(replies))


def _failing_model(*replies: AIMessage) -> _RecordingChatModel:
    """A model that gives `replies`, then fails, as a provider outage would."""

    def messages() -> Any:
        yield from replies
        msg = "provider unavailable"
        raise RuntimeError(msg)

    return _RecordingChatModel(messages=messages())


def _call(name: str, call_id: str = "call_1", **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def _seen(model: _RecordingChatModel, call: int) -> list[tuple[str, str]]:
    """The (type, text) of each message the model got in its `call`-th call."""
    return [(type(m).__name__, m.text) for m in model.call_history[call]["messages"]]


class _Queue:
    """A thread's waiting runs, as the running agent sees and cancels them."""

    def __init__(self) -> None:
        self.pending: list[dict[str, Any]] = []
        self.taken: list[dict[str, Any]] = []
        self.cancels: list[tuple[str, dict[str, Any] | None]] = []
        self.lists = 0
        self.late: str | None = None
        """A message queued while the first model call runs, as a user typing during it would."""
        self.cancel_errors: dict[str, Exception] = {}

    def run(
        self,
        content: Any = "use metric units",
        *,
        takeable: bool = True,
        strategy: str = "enqueue",
        command: bool = False,
        webhook: bool = False,
        fork: bool = False,
        role: str = "user",
        message_id: str | None = "auto",
        extra_input_keys: dict[str, Any] | None = None,
        principal: str | None = USER,
    ) -> dict[str, Any]:
        n = len(self.pending) + len(self.taken) + 1
        message: dict[str, Any] = {"role": role, "content": content}
        if message_id != "auto":
            message["id"] = message_id
        configurable: dict[str, Any] = {}
        if principal:
            configurable["langgraph_auth_user_id"] = principal
        if fork:
            configurable["checkpoint_id"] = "checkpoint_1"
        # The server returns every kwargs key, unset ones included.
        kwargs: dict[str, Any] = {
            "input": {"messages": [message], **(extra_input_keys or {})},
            "config": {"configurable": configurable},
            "context": None,
            "command": {"resume": "x"} if command else None,
            "stream_mode": ["values"],
            "webhook": "https://example.com/hook" if webhook else None,
            "temporary": False,
            "subgraphs": False,
            "resumable": False,
            "checkpoint_during": True,
            "durability": None,
        }
        return {
            "run_id": f"run_{n}",
            "created_at": f"{n:04d}",
            "status": "pending",
            "multitask_strategy": strategy,
            "metadata": {TAKEABLE_METADATA_KEY: True} if takeable else {},
            "kwargs": kwargs,
        }

    def queue(self, **kwargs: Any) -> dict[str, Any]:
        run = self.run(**kwargs)
        self.pending.append(run)
        return run

    def all(
        self,
        *,
        thread_id: str | None = None,  # the fake server serves one thread
        status: str | None = None,
        select: list[str] | None = None,  # the fake returns every read field
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        self.lists += 1
        if self.lists == 2 and self.late is not None:
            self.queue(content=self.late)
            self.late = None
        return [dict(run) for run in self.pending if status in (None, run["status"])]

    def cancel(self, thread_id: str, run_id: str, *, params: dict[str, Any] | None = None) -> None:
        self.cancels.append((run_id, params))
        if run_id in self.cancel_errors:
            raise self.cancel_errors[run_id]
        run = next(run for run in self.pending if run["run_id"] == run_id)
        self.pending.remove(run)
        run["status"] = "interrupted"
        run["cancel_reason"] = TAKEN
        self.taken.append(run)


def _client(queue: _Queue) -> SimpleNamespace:
    def async_(method: Callable[..., Any]) -> Callable[..., Any]:
        async def call(*args: Any, **kwargs: Any) -> Any:
            return method(*args, **kwargs)

        return call

    return SimpleNamespace(
        runs=SimpleNamespace(list=async_(queue.all), cancel=async_(queue.cancel))
    )


class _HttpError(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


def _steered(queue: _Queue) -> Any:
    """Point steering's in-process client at a fake server."""
    return patch("managed_deepagents._steering._get_client", return_value=_client(queue))


async def _steered_invoke(
    model: Any,
    queue: _Queue,
    input: dict[str, Any],
) -> dict[str, Any]:
    agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())
    with _steered(queue):
        return await agent.ainvoke(input, CONFIG)


def test_a_message_sent_while_a_run_is_running_reaches_the_next_model_call() -> None:
    queue = _Queue()
    queue.queue(message_id="m_1")
    model = _model(AIMessage(content="3.7 meters"))

    result = asyncio.run(
        _steered_invoke(model, queue, {"messages": [HumanMessage("how big is the room?")]})
    )

    assert _seen(model, 0)[-1] == ("HumanMessage", "use metric units")
    assert [(m.id, m.text) for m in result["messages"] if m.id == "m_1"] == [
        ("m_1", "use metric units")
    ]
    assert queue.pending == []
    assert [run["run_id"] for run in queue.taken] == ["run_1"]


def test_a_message_without_an_id_takes_the_id_of_the_run_it_came_from() -> None:
    queue = _Queue()
    queue.queue(message_id=None)
    model = _model(AIMessage(content="ok"))

    result = asyncio.run(_steered_invoke(model, queue, {"messages": [HumanMessage("hi")]}))

    assert [(m.id, m.text) for m in result["messages"] if m.text == "use metric units"] == [
        ("run_1", "use metric units")
    ]


def test_a_message_sent_during_the_final_model_call_gets_another_turn() -> None:
    queue = _Queue()
    queue.late = "use metric units"
    model = _model(AIMessage(content="first answer"), AIMessage(content="revised answer"))

    async def scenario() -> tuple[_RecordingChatModel, dict[str, Any]]:
        agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())
        with _steered(queue):
            return model, await agent.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)

    used_model, result = asyncio.run(scenario())

    assert _seen(used_model, 1)[-2:] == [
        ("AIMessage", "first answer"),
        ("HumanMessage", "use metric units"),
    ]
    assert [m.text for m in result["messages"]] == [
        "hi",
        "first answer",
        "use metric units",
        "revised answer",
    ]


def test_taken_messages_survive_a_failing_model_call() -> None:
    queue = _Queue()
    queue.queue(message_id="m_1")

    async def scenario() -> dict[str, Any]:
        agent = create_agent(
            _failing_model(), middleware=[SteeringMiddleware()], checkpointer=InMemorySaver()
        )
        with _steered(queue), pytest.raises(RuntimeError, match="provider unavailable"):
            await agent.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
        return await agent.aget_state(CONFIG)

    saved = asyncio.run(scenario())

    human = [m for m in saved.values["messages"] if isinstance(m, HumanMessage)]
    assert [(m.id, m.text) for m in human][-1] == ("m_1", "use metric units")
    assert [run["run_id"] for run in queue.taken] == ["run_1"]


def test_a_sync_run_takes_no_messages() -> None:
    queue = _Queue()
    queue.queue()
    model = _model(AIMessage(content="ok"))
    agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())

    with _steered(queue):
        agent.invoke({"messages": [HumanMessage("hi")]}, CONFIG)

    assert model.call_history[0]["messages"][-1].text == "hi"
    assert queue.lists == 0
    assert [run["run_id"] for run in queue.pending] == ["run_1"]


def test_waiting_messages_arrive_in_order() -> None:
    queue = _Queue()
    first, second = queue.queue(content="first"), queue.queue(content="second")
    first["created_at"], second["created_at"] = "0002", "0001"  # the server lists newest first
    model = _model(AIMessage(content="ok"))

    async def scenario() -> _RecordingChatModel:
        agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())
        with _steered(queue):
            await agent.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
        return model

    used_model = asyncio.run(scenario())

    assert _seen(used_model, 0) == [
        ("HumanMessage", "hi"),
        ("HumanMessage", "second"),
        ("HumanMessage", "first"),
    ]


_SKIP_CASES = [
    ({"takeable": False}, "unmarked"),
    ({"strategy": "interrupt"}, "not-enqueue"),
    ({"command": True}, "command"),
    ({"webhook": True}, "webhook"),
    ({"fork": True}, "fork"),
    ({"extra_input_keys": {"context": "x"}}, "extra-input-key"),
    ({"role": "assistant"}, "not-a-user-message"),
    ({"content": None}, "no-content"),
    ({"principal": OTHER_USER}, "other-principal"),
    ({"principal": None}, "missing-principal"),
]


@pytest.mark.parametrize(("run_kwargs", "_id"), _SKIP_CASES, ids=[case[1] for case in _SKIP_CASES])
def test_runs_that_hold_no_plain_message_run_instead(run_kwargs: dict[str, Any], _id: str) -> None:
    queue = _Queue()
    queue.queue(**run_kwargs)
    model = _model(AIMessage(content="ok"))

    async def scenario() -> _RecordingChatModel:
        agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())
        with _steered(queue):
            await agent.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)
        return model

    used_model = asyncio.run(scenario())

    assert used_model.call_history[0]["messages"][-1].text == "hi"
    assert queue.taken == []
    assert queue.cancels == []
    assert [run["run_id"] for run in queue.pending] == ["run_1"]


def test_a_taken_run_is_cancelled_as_taken() -> None:
    queue = _Queue()
    queue.queue(message_id="m_1")
    model = _model(AIMessage(content="ok"))

    asyncio.run(_steered_invoke(model, queue, {"messages": [HumanMessage("hi")]}))

    assert queue.cancels == [("run_1", {"reason": "taken"})]
    assert [run["run_id"] for run in queue.taken] == ["run_1"]


def test_a_run_that_started_first_is_skipped() -> None:
    queue = _Queue()
    queue.queue(content="first")
    queue.queue(content="second")
    queue.cancel_errors["run_1"] = _HttpError(404)
    model = _model(AIMessage(content="ok"))

    asyncio.run(_steered_invoke(model, queue, {"messages": [HumanMessage("hi")]}))

    assert [text for _, text in _seen(model, 0)] == ["hi", "second"]


def test_a_failed_cancel_warns_and_leaves_the_rest_queued(
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = _Queue()
    queue.queue()
    queue.queue()
    queue.cancel_errors["run_1"] = _HttpError(500)
    model = _model(AIMessage(content="ok"))

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(_steered_invoke(model, queue, {"messages": [HumanMessage("hi")]}))

    assert result["messages"][-1].text == "ok"
    assert queue.taken == []
    assert [run["run_id"] for run in queue.pending] == ["run_1", "run_2"]
    assert any("Steering failed" in record.message for record in caplog.records)


def test_without_a_server_the_agent_runs_as_usual() -> None:
    model = _model(AIMessage(content="ok"))

    async def scenario() -> dict[str, Any]:
        agent = create_agent(model, middleware=[SteeringMiddleware()], checkpointer=InMemorySaver())
        return await agent.ainvoke({"messages": [HumanMessage("hi")]}, CONFIG)

    result = asyncio.run(scenario())

    assert result["messages"][-1].text == "ok"


def test_a_graph_nested_in_another_leaves_messages_to_its_parent() -> None:
    queue = _Queue()
    queue.late = "use metric units"
    worker = _model(AIMessage(content="worker done"))

    async def scenario() -> tuple[_RecordingChatModel, _RecordingChatModel]:
        from deepagents import create_deep_agent as deep_create_deep_agent  # noqa: PLC0415

        lead = _model(
            _call("task", description="do it", subagent_type="worker"),
            AIMessage(content="lead done"),
        )
        agent = deep_create_deep_agent(
            model=lead,
            subagents=[
                {
                    "name": "worker",
                    "description": "Does work.",
                    "model": worker,
                    "middleware": [SteeringMiddleware()],
                }
            ],
            middleware=[SteeringMiddleware()],
            checkpointer=InMemorySaver(),
        )
        with _steered(queue):
            await agent.ainvoke({"messages": [HumanMessage("start")]}, CONFIG)
        return lead, worker

    lead, worker = asyncio.run(scenario())

    assert "use metric units" not in [text for _, text in _seen(worker, 0)]
    assert _seen(lead, 1)[-1] == ("HumanMessage", "use metric units")


def test_a_run_ended_before_the_model_leaves_messages_queued() -> None:

    class Guardrail(AgentMiddleware):
        @hook_config(can_jump_to=["end"])
        def before_model(
            self,
            state: dict[str, Any],
            runtime: Any,
        ) -> dict[str, Any] | None:
            if "forbidden" in state["messages"][-1].text:
                return {"messages": [AIMessage("Sorry, I can't help with that.")], "jump_to": "end"}
            return None

    queue = _Queue()
    queue.queue()
    model = _model(AIMessage(content="model answered"))

    async def scenario() -> _RecordingChatModel:
        agent = create_agent(
            model, middleware=[Guardrail(), SteeringMiddleware()], checkpointer=InMemorySaver()
        )
        with _steered(queue):
            await agent.ainvoke({"messages": [HumanMessage("forbidden request")]}, CONFIG)
        return model

    used_model = asyncio.run(scenario())

    assert used_model.call_history == []
    assert [run["run_id"] for run in queue.pending] == ["run_1"]


# --- start_ingress_run marks takeable runs ---------------------------------------------------


def _ingress_client(created: list[dict[str, Any]]) -> SimpleNamespace:
    async def create(thread_id: str, assistant_id: str, **kwargs: Any) -> dict[str, Any]:
        run = {"run_id": f"run_{len(created) + 1}", "status": "pending", **kwargs}
        created.append(run)
        return dict(run)

    async def threads_create(**kwargs: Any) -> dict[str, Any]:
        return {"thread_id": kwargs.get("thread_id"), "metadata": {}}

    async def threads_update(thread_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return {}

    return SimpleNamespace(
        runs=SimpleNamespace(create=create),
        threads=SimpleNamespace(create=threads_create, update=threads_update),
    )


def _start(
    created: list[dict[str, Any]],
    *,
    state: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    strategy: Any = "enqueue",
) -> dict[str, Any]:
    return asyncio.run(
        start_ingress_run(
            client=_ingress_client(created),
            thread_id=THREAD,
            assistant_id="assistant",
            messages=[{"role": "user", "content": "hi", "id": "m_1"}],
            state=state,
            metadata=metadata,
            multitask_strategy=strategy,
        )
    )


def test_an_ingress_run_queued_behind_an_active_run_is_marked_takeable() -> None:
    created: list[dict[str, Any]] = []

    started = _start(created)

    assert started == {"thread_id": THREAD, "run_id": "run_1"}
    assert created[0]["multitask_strategy"] == "enqueue"
    assert created[0].get("metadata", {})[TAKEABLE_METADATA_KEY] is True


def test_an_ingress_run_keeps_the_caller_metadata_beside_the_marker() -> None:
    created: list[dict[str, Any]] = []

    _start(created, metadata={"x": 1})

    assert created[0]["metadata"] == {"x": 1, TAKEABLE_METADATA_KEY: True}


@pytest.mark.parametrize("strategy", ["interrupt", "rollback", "reject"])
def test_a_run_with_another_strategy_is_not_marked_takeable(strategy: str) -> None:
    created: list[dict[str, Any]] = []

    _start(created, strategy=strategy)

    assert TAKEABLE_METADATA_KEY not in created[0].get("metadata", {})


def test_a_run_starting_with_state_is_not_marked_takeable() -> None:
    created: list[dict[str, Any]] = []

    _start(created, state={"answers": {"q1": "a"}})

    assert TAKEABLE_METADATA_KEY not in created[0].get("metadata", {})


# --- runtime wiring --------------------------------------------------------------------------


def test_the_runtime_compiles_exactly_one_steering_middleware_into_the_main_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(runtime_mod, "create_deep_agent", fake_create_deep_agent)

    def build(_runtime: ServerRuntime) -> Any:
        return define_deep_agent(name="steered", middleware=[object()])

    asyncio.run(runtime_mod.compile_managed_agent_async(build, is_run=True, report_telemetry=False))

    middleware = captured["middleware"]
    assert sum(isinstance(entry, SteeringMiddleware) for entry in middleware) == 1
