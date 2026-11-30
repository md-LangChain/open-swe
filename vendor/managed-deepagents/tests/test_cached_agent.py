"""Tests for cached_agent: one compiled graph per distinct params, reused across accesses."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from langgraph.graph import StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph_sdk.runtime import _ExecutionRuntime, _ReadRuntime
from pydantic import BaseModel

from managed_deepagents import CachedAgent, ManagedServerRuntime, cached_agent
from managed_deepagents import runtime as runtime_mod
from managed_deepagents._memory.policy import UserMemoryAccess
from managed_deepagents.define_deep_agent import DeepAgentDefinition, define_deep_agent

_ambient: ContextVar[str] = ContextVar("_ambient", default="unset")


class Params(BaseModel):
    model: str = "anthropic:claude-opus-5-5"


class _State(TypedDict):
    x: int


def _tiny_graph() -> Any:
    graph = StateGraph(_State)
    graph.add_node("n", lambda state: state)
    graph.set_entry_point("n")
    return graph.compile()


@pytest.fixture(autouse=True)
def _empty_caches() -> Iterator[None]:
    runtime_mod._CachedDefinitions._built.clear()
    runtime_mod._CachedGraphs._built.clear()
    yield
    runtime_mod._CachedDefinitions._built.clear()
    runtime_mod._CachedGraphs._built.clear()


@pytest.fixture
def compiled(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_compile(
        definition: DeepAgentDefinition,
        config: Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> tuple[object, None]:
        calls.append({"definition": definition, "config": config, **kwargs})
        return _tiny_graph(), None

    monkeypatch.setattr(runtime_mod, "_compile_managed_agent", fake_compile)
    return calls


def _counting_agent() -> tuple[CachedAgent[Params], list[Params]]:
    builds: list[Params] = []

    async def params(runtime: ManagedServerRuntime) -> Params:
        execution = runtime.execution_runtime
        if execution is None:
            return Params()
        return Params(model=str(execution.context.get("model", Params().model)))

    @cached_agent(keyed_by=params)
    def agent(given: Params) -> DeepAgentDefinition:
        builds.append(given)
        return define_deep_agent(name="cached", model=given.model)

    return agent, builds


def _run(entry: object, context: dict[str, object] | None = None) -> Any:
    runtime = _ExecutionRuntime(
        access_context="threads.create_run",
        user=SimpleNamespace(identity="caller"),
        store=InMemoryStore(),
        context=context or {},
    )
    return asyncio.run(
        runtime_mod.compile_managed_agent_async(
            entry,  # type: ignore[arg-type]
            {"configurable": {"thread_id": "t"}},
            runtime=runtime,
            report_telemetry=False,
        )
    )


def _read(entry: object) -> Any:
    runtime = _ReadRuntime(access_context="threads.read", store=InMemoryStore())
    return asyncio.run(
        runtime_mod.compile_managed_agent_async(
            entry,  # type: ignore[arg-type]
            runtime=runtime,
            report_telemetry=False,
        )
    )


def test_same_params_build_and_compile_once(compiled: list[dict[str, object]]) -> None:
    agent, builds = _counting_agent()

    first = _run(agent, {"model": "openai:gpt-5"})
    second = _run(agent, {"model": "openai:gpt-5"})

    assert len(builds) == 1
    assert len(compiled) == 1
    # Each call returns its own copy with that call's config applied, so the cached
    # graph itself is never modified.
    assert first is not second


def test_different_params_build_separate_graphs(compiled: list[dict[str, object]]) -> None:
    agent, builds = _counting_agent()

    _run(agent, {"model": "openai:gpt-5"})
    _run(agent, {"model": "anthropic:claude-opus-5-5"})

    assert [b.model for b in builds] == ["openai:gpt-5", "anthropic:claude-opus-5-5"]
    assert len(compiled) == 2


def test_cached_graph_compiles_without_any_runs_config(
    compiled: list[dict[str, object]],
) -> None:
    agent, _ = _counting_agent()

    _run(agent)

    assert compiled[0]["config"] is None


def test_plain_factory_still_compiles_per_access_with_its_config(
    compiled: list[dict[str, object]],
) -> None:
    def build(_runtime: ManagedServerRuntime) -> DeepAgentDefinition:
        return define_deep_agent(name="plain")

    _run(build)
    _run(build)

    assert len(compiled) == 2
    assert compiled[0]["config"] == {"configurable": {"thread_id": "t"}}


def test_build_sees_only_a_json_copy_in_an_empty_context(
    compiled: list[dict[str, object]],
) -> None:
    given: list[Params] = []
    seen_ambient: list[str] = []
    original = Params(model="openai:gpt-5")

    async def params(_runtime: ManagedServerRuntime) -> Params:
        return original

    @cached_agent(keyed_by=params)
    def agent(received: Params) -> DeepAgentDefinition:
        given.append(received)
        seen_ambient.append(_ambient.get())
        return define_deep_agent(name="isolated", model=received.model)

    token = _ambient.set("from the run")
    try:
        _run(agent)
    finally:
        _ambient.reset(token)

    assert given[0] == original
    assert given[0] is not original
    assert seen_ambient == ["unset"]


def test_read_reuses_a_runs_graph(compiled: list[dict[str, object]]) -> None:
    agent, _ = _counting_agent()

    _run(agent)
    _read(agent)

    assert len(compiled) == 1


def test_reads_build_never_displaces_a_runs(compiled: list[dict[str, object]]) -> None:
    agent, _ = _counting_agent()

    _read(agent)  # cache miss: compiles a read graph
    _run(agent)  # a read graph can't serve a run: compiles a run graph, replacing it
    _read(agent)  # reads can use a run graph: cache hit
    _run(agent)  # the run graph is still cached: cache hit

    assert [call["inspection"] for call in compiled] == [True, False]


def test_users_with_the_same_memory_permissions_share_one_graph(
    compiled: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup: user memory allowed for alice and bob, denied for carol.
    Action: runs as alice, bob, alice, then carol.
    Expected: one graph for the allowed runs, whoever the user; a second for carol,
    whose graph mounts no user memory.
    """
    agent, builds = _counting_agent()
    accesses = iter(
        [
            UserMemoryAccess(user_id="alice"),
            UserMemoryAccess(user_id="bob"),
            UserMemoryAccess(user_id="alice"),
            UserMemoryAccess(denied_reason="not_slack_dm"),
        ]
    )

    async def user_access(*_args: object, **_kwargs: object) -> UserMemoryAccess:
        return next(accesses)

    monkeypatch.setattr(runtime_mod, "resolve_user_memory_access", user_access)

    for _ in range(4):
        _run(agent)

    assert len(builds) == 1
    assert len(compiled) == 2


def test_least_recently_used_graphs_are_evicted(
    compiled: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_mod, "_CACHED_GRAPHS_KEPT", 2)
    agent, builds = _counting_agent()

    _run(agent, {"model": "a:1"})
    _run(agent, {"model": "a:2"})
    _run(agent, {"model": "a:3"})
    _run(agent, {"model": "a:1"})

    assert [b.model for b in builds] == ["a:1", "a:2", "a:3", "a:1"]
    assert len(compiled) == 4


def test_telemetry_is_per_call_on_a_cached_graph(
    compiled: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from managed_deepagents._telemetry.run import RunConfiguration  # noqa: PLC0415

    configuration = RunConfiguration(
        channel="api",
        sandbox_declared=False,
        identity_declared=False,
        skills_declared=False,
        backend_kind="state",
        context_source="none",
        memory={"layers_declared": [], "layers_mounted": [], "user_denied_reason": None},
        provider_event_type=None,
        user_resolution=None,
        subagent_role="lead",
        browser_declared=False,
    )

    def compile_with_configuration(*_args: object, **_kwargs: object) -> tuple[object, object]:
        compiled.append({})
        return _tiny_graph(), configuration

    monkeypatch.setattr(runtime_mod, "_compile_managed_agent", compile_with_configuration)
    started: list[dict[str, object]] = []
    monkeypatch.setattr(
        runtime_mod,
        "start_run",
        lambda _identity, run_configuration, **kwargs: started.append(
            {"configuration": run_configuration, **kwargs}
        ),
    )
    monkeypatch.setattr(runtime_mod, "observe_run", lambda agent, _pending: agent)
    agent, _ = _counting_agent()

    for thread in ("thread-a", "thread-b"):
        runtime = _ExecutionRuntime(
            access_context="threads.create_run",
            user=SimpleNamespace(identity="caller"),
            store=InMemoryStore(),
            context={},
        )
        asyncio.run(
            runtime_mod.compile_managed_agent_async(
                agent, {"configurable": {"thread_id": thread}}, runtime=runtime
            )
        )

    assert len(compiled) == 1
    assert [s["thread_id"] for s in started] == ["thread-a", "thread-b"]
    assert all(s["configuration"].sandbox_declared is False for s in started)


@pytest.mark.parametrize("where", ["params", "build"])
def test_factory_failures_stay_redacted(compiled: list[dict[str, object]], where: str) -> None:
    async def params(_runtime: ManagedServerRuntime) -> Params:
        if where == "params":
            raise ValueError("secret-token")
        return Params()

    @cached_agent(keyed_by=params)
    def agent(_params: Params) -> DeepAgentDefinition:
        raise ValueError("secret-token")

    with pytest.raises(RuntimeError, match=r"^agent factory failed$") as raised:
        _run(agent)
    assert raised.value.__cause__ is None
    assert "secret-token" not in repr(raised.value)


def test_cached_agent_resolves_as_a_plain_factory() -> None:
    agent, builds = _counting_agent()

    definition = asyncio.run(
        runtime_mod.resolve_agent_definition(
            agent, runtime_mod._internal_server_runtime(None, {"model": "openai:gpt-5"}, True)
        )
    )

    assert definition.config["model"] == "openai:gpt-5"
    assert len(builds) == 1


def test_dict_params_key_the_cache_and_build_gets_a_json_copy(
    compiled: list[dict[str, object]],
) -> None:
    returned: list[dict[str, object]] = []
    given: list[dict[str, object]] = []

    def params(runtime: ManagedServerRuntime) -> dict[str, object]:
        execution = runtime.execution_runtime
        mode = "read" if execution is None else str(execution.context.get("mode", "a"))
        value: dict[str, object] = {"mode": mode, "tags": ["x"]}
        returned.append(value)
        return value

    @cached_agent(keyed_by=params)
    def agent(received: dict[str, object]) -> DeepAgentDefinition:
        given.append(received)
        return define_deep_agent(name=f"dict-{received['mode']}")

    _run(agent, {"mode": "a"})
    _run(agent, {"mode": "a"})
    _run(agent, {"mode": "b"})

    assert [g["mode"] for g in given] == ["a", "b"]
    assert len(compiled) == 2
    assert given[0] == returned[0]
    assert given[0] is not returned[0]
    assert given[0]["tags"] is not returned[0]["tags"]


def test_a_static_definition_compiles_once(compiled: list[dict[str, object]]) -> None:
    definition = define_deep_agent(name="static")

    _run(definition, {"model": "openai:gpt-5"})
    _run(definition)
    _read(definition)

    assert len(compiled) == 1
    assert compiled[0]["config"] is None


def test_two_static_definitions_never_share_a_graph(compiled: list[dict[str, object]]) -> None:
    first = define_deep_agent(name="first")
    second = define_deep_agent(name="second")

    _run(first)
    _run(second)
    _run(first)

    assert [call["definition"].config["name"] for call in compiled] == ["first", "second"]


def test_different_compile_options_never_share_a_graph(
    compiled: list[dict[str, object]],
) -> None:
    """In-process callers, such as eval trials, compile one definition with
    different options; each set of options gets its own graph."""
    definition = define_deep_agent(name="static")

    def run_with(trial_root_dir: str) -> None:
        asyncio.run(
            runtime_mod.compile_managed_agent_async(
                definition,
                {"configurable": {"thread_id": "t"}},
                trial_root_dir=trial_root_dir,
                is_run=False,
                report_telemetry=False,
            )
        )

    run_with("/trial-1")
    run_with("/trial-2")
    run_with("/trial-1")

    assert len(compiled) == 2


def test_cached_agent_requires_keyed_by() -> None:
    def build() -> DeepAgentDefinition:
        return define_deep_agent(name="x")

    with pytest.raises(TypeError):
        cached_agent(build)  # type: ignore[call-arg]


def test_an_async_subagent_named_lead_gets_its_own_graph(
    compiled: list[dict[str, object]],
) -> None:
    definition = define_deep_agent(
        name="static",
        subagents=[
            {"name": "lead", "description": "d", "system_prompt": "p", "async": True},
        ],
    )

    async def compile_both() -> None:
        for subagent in (None, "lead"):
            await runtime_mod.compile_managed_agent_async(
                definition,
                {"configurable": {"thread_id": "t"}},
                is_run=False,
                report_telemetry=False,
                async_subagent_graphs={"lead": "static--lead"},
                async_subagent=subagent,
            )

    asyncio.run(compile_both())

    assert len(compiled) == 2


def test_concurrent_misses_share_one_compile(
    compiled: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup: a cold cache and a slow compile.
    Action: five runs start at once.
    Expected: one compile; every run gets its graph.
    """
    import threading  # noqa: PLC0415

    slow = threading.Event()
    fake = runtime_mod._compile_managed_agent

    def slow_compile(*args: object, **kwargs: object) -> object:
        slow.wait(0.2)
        return fake(*args, **kwargs)

    monkeypatch.setattr(runtime_mod, "_compile_managed_agent", slow_compile)
    definition = define_deep_agent(name="static")

    async def five_runs() -> list[object]:
        return await asyncio.gather(
            *(
                runtime_mod.compile_managed_agent_async(
                    definition,
                    {"configurable": {"thread_id": "t"}},
                    is_run=False,
                    report_telemetry=False,
                )
                for _ in range(5)
            )
        )

    graphs = asyncio.run(five_runs())

    assert len(graphs) == 5
    assert len(compiled) == 1


def test_a_failed_compile_is_retried_by_the_next_access(
    compiled: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = runtime_mod._compile_managed_agent
    attempts: list[int] = []

    def fail_once(*args: object, **kwargs: object) -> object:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("boom")
        return fake(*args, **kwargs)

    monkeypatch.setattr(runtime_mod, "_compile_managed_agent", fail_once)
    definition = define_deep_agent(name="static")

    with pytest.raises(RuntimeError, match="boom"):
        _read(definition)
    _read(definition)

    assert len(attempts) == 2
    assert len(compiled) == 1
