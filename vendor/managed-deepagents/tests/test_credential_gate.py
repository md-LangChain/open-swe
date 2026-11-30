"""Tests for the pre-run credential gate."""

from __future__ import annotations

import asyncio
import threading
import time as time_module
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import managed_deepagents._connections as connections_mod
import managed_deepagents._credential_gate as gate_mod
from managed_deepagents._agent_auth import (
    AgentAuthContext,
    CredentialAuthorizationRequiredError,
    WorkspaceConnection,
)
from managed_deepagents._agent_auth_http import CredentialStoreUnavailableError
from managed_deepagents._connection_authorization import (
    CredentialAuthorizationDeferredError,
)
from managed_deepagents._connections import CredentialStoreError, connections
from managed_deepagents._credential_gate import (
    CREDENTIAL_GATE_MIDDLEWARE_NAME,
    CredentialConsumer,
    clear_credential_tool_cache_for_tests,
    create_credential_gate_middleware,
)
from managed_deepagents._telemetry.otel.context import (
    LogContext,
    enter_log_context,
    exit_log_context,
)

if TYPE_CHECKING:
    from tests.conftest import CapturedLogs

#: A stable declaration object, as a ``connectors/`` module would export.
DECLARATION = object()


class _FakeClock:
    """Stands in for the ``time`` module the cache reads its deadline from."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class _InterruptedError(RuntimeError):
    """Stands in for ``langgraph.types.interrupt`` raising on a fresh entry."""


@dataclass
class _FakeAgentAuth:
    workspace: dict[str, tuple[str, str]]
    granted: dict[str, str]
    reads: list[str]
    sessions: list[str]
    context: AgentAuthContext = field(
        default_factory=lambda: AgentAuthContext(base_url="https://aa.example", principal_id="p-1")
    )

    def find_workspace_connection(self, slug: str) -> WorkspaceConnection | None:
        row = self.workspace.get(slug)
        if row is None:
            return None
        kind, owner_policy = row
        return WorkspaceConnection(
            connection_id=f"conn-{slug}",
            kind=kind,
            owner_policy=owner_policy,
        )

    def _read_grant(self, connection: WorkspaceConnection, kind: str) -> str | None:
        slug = connection.connection_id.removeprefix("conn-")
        self.reads.append(slug)
        row = self.workspace.get(slug)
        if row is None or row[0] != kind:
            return None
        return self.granted.get(slug)

    def read_user_access_token_for_connection(self, connection: WorkspaceConnection) -> str | None:
        return self._read_grant(connection, "oauth2")

    def read_user_secret_for_connection(self, connection: WorkspaceConnection) -> str | None:
        return self._read_grant(connection, "secret")

    def start_authorization_session(self, slug: str) -> dict[str, str]:
        self.sessions.append(slug)
        return {
            "slug": slug,
            "connect_url": f"https://idp.example/{slug}",
            "auth_id": f"sess_{slug}",
        }


def _oauth_workspace(*slugs: str) -> dict[str, tuple[str, str]]:
    return dict.fromkeys(slugs, ("oauth2", "user"))


@pytest.fixture
def agent_auth(monkeypatch: pytest.MonkeyPatch) -> _FakeAgentAuth:
    fake = _FakeAgentAuth(workspace={}, granted={}, reads=[], sessions=[])
    monkeypatch.setattr(gate_mod, "AgentAuth", lambda _context: fake)
    monkeypatch.setattr(gate_mod, "with_managed_runtime", lambda tool: tool)
    return fake


@pytest.fixture(autouse=True)
def _clean_cache() -> Any:
    clear_credential_tool_cache_for_tests()
    yield
    clear_credential_tool_cache_for_tests()


@pytest.fixture
def interrupts(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def _interrupt(payload: object) -> None:
        seen.append(payload)
        raise _InterruptedError

    monkeypatch.setattr(gate_mod, "_interrupt", _interrupt)
    return seen


def _as_caller(monkeypatch: pytest.MonkeyPatch, user_id: str | None) -> None:
    identity = None if user_id is None else {"user": {"kind": "person", "id": user_id}}
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(gate_mod, "resolve_runtime_configurable", lambda runtime: runtime)
    monkeypatch.setattr(
        gate_mod,
        "resolve_agent_auth_context",
        lambda ident: AgentAuthContext(
            base_url="https://api.smith.langchain.com",
            agent_id="deployment-1",
            principal_id=ident["user"]["id"],
        ),
    )


class _Tool:
    def __init__(self, name: str) -> None:
        self.name = name
        self.metadata: dict[str, object] | None = None


class _ModelRequest:
    def __init__(self, tools: Sequence[object] | None = None) -> None:
        self.tools = list(tools or [])
        self.runtime = {}
        self.state: dict[str, object] = {}

    def override(self, **changes: object) -> _ModelRequest:
        request = _ModelRequest(self.tools)
        for key, value in changes.items():
            setattr(request, key, value)
        return request


class _ToolCallRequest:
    def __init__(self, name: str) -> None:
        self.tool = None
        self.tool_call = {"name": name, "id": f"call-{name}"}
        self.runtime: dict[str, object] = {}
        self.state: dict[str, object] = {}

    def override(self, **changes: object) -> _ToolCallRequest:
        request = _ToolCallRequest("")
        request.tool_call = self.tool_call
        request.state = self.state
        for key, value in changes.items():
            setattr(request, key, value)
        return request


def _consumer(
    tools: Sequence[str] = ("notion__search",),
    slugs: tuple[str, ...] = ("notion",),
    owner: object | None = None,
    calls: list[Mapping[str, str]] | None = None,
) -> CredentialConsumer:
    def load(access_tokens: Mapping[str, str], _context: AgentAuthContext) -> list[object]:
        if calls is not None:
            calls.append(dict(access_tokens))
        return [_Tool(name) for name in tools]

    references = tuple(connections.get(slug, owner or {"type": "user"}) for slug in slugs)
    return CredentialConsumer(declaration=DECLARATION, credentials=references, load=load)


def test_no_consumer_installs_no_middleware() -> None:
    assert create_credential_gate_middleware([]) is None


def test_middleware_is_named_for_credentials() -> None:
    middleware = create_credential_gate_middleware([_consumer()])

    assert middleware is not None
    assert middleware.name == CREDENTIAL_GATE_MIDDLEWARE_NAME
    assert CREDENTIAL_GATE_MIDDLEWARE_NAME == "mda-credential-gate"


def test_declared_owner_that_is_not_the_caller_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware(
        [_consumer(owner={"type": "user", "id": "someone-else"})]
    )
    assert middleware is not None

    with pytest.raises(CredentialStoreError, match="must match the authenticated principal"):
        middleware.before_agent(None, {})
    assert agent_auth.reads == []


def test_declared_owner_that_is_the_caller_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware(
        [_consumer(owner={"type": "user", "id": "principal-1"})]
    )
    assert middleware is not None

    middleware.before_agent(None, {})

    assert interrupts == []


def test_granted_caller_passes_through_and_loads_tools(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    middleware.before_agent(None, {})

    assert interrupts == []
    request = middleware.wrap_model_call(_ModelRequest([_Tool("authored")]), lambda seen: seen)
    assert [tool.name for tool in request.tools] == ["authored", "notion__search"]


def test_missing_grants_interrupt_once_with_connect_urls(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion", "linear")
    middleware = create_credential_gate_middleware([_consumer(slugs=("notion", "linear"))])
    assert middleware is not None

    with pytest.raises(_InterruptedError):
        middleware.before_agent(None, {})

    assert interrupts == [
        {
            "type": "credential_authorization_required",
            "message": "Connect the following integrations to continue.",
            "credentials": [
                {
                    "slug": "notion",
                    "kind": "oauth2",
                    "connect_url": "https://idp.example/notion",
                    "auth_id": "sess_notion",
                },
                {
                    "slug": "linear",
                    "kind": "oauth2",
                    "connect_url": "https://idp.example/linear",
                    "auth_id": "sess_linear",
                },
            ],
        }
    ]


def test_a_replayed_node_mints_one_session_then_stops(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
) -> None:
    _as_caller(monkeypatch, "principal-1")
    # A replayed node sees `interrupt` return the pending resume value.
    monkeypatch.setattr(gate_mod, "_interrupt", lambda _payload: None)
    agent_auth.workspace = _oauth_workspace("notion")
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    with pytest.raises(CredentialAuthorizationRequiredError, match="has not connected: notion"):
        middleware.before_agent(None, {})

    assert agent_auth.reads == ["notion"]
    assert agent_auth.sessions == ["notion"]


@pytest.mark.parametrize("user_id", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_missing_caller_gets_sign_in_guidance(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
    user_id: str | None,
    asynchronous: bool,
) -> None:
    _as_caller(monkeypatch, user_id)
    loads: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware(
        [_consumer(slugs=("notion", "linear", "notion"), calls=loads)]
    )
    assert middleware is not None

    result = (
        asyncio.run(middleware.abefore_agent(None, {}))
        if asynchronous
        else middleware.before_agent(None, {})
    )

    assert result["jump_to"] == "end"
    message = result["messages"][0]
    assert message["role"] == "assistant"
    assert "notion, linear" in message["content"]
    assert message["content"].count("notion") == 1
    assert "Retry as an authenticated user" in message["content"]
    assert agent_auth.reads == []
    assert agent_auth.sessions == []
    assert loads == []
    assert interrupts == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_missing_caller_ends_graph_without_model_or_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    asynchronous: bool,
) -> None:
    agents = pytest.importorskip("langchain.agents")
    fake_models = pytest.importorskip("langchain_core.language_models.fake_chat_models")
    _as_caller(monkeypatch, None)
    loads: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=loads)])
    # An empty response list makes any unexpected model invocation fail.
    graph = agents.create_agent(
        model=fake_models.FakeListChatModel(responses=[]), middleware=[middleware]
    )
    state = {"messages": [{"role": "user", "content": "Search my documents."}]}

    result = asyncio.run(graph.ainvoke(state)) if asynchronous else graph.invoke(state)

    assert result["messages"][-1].type == "ai"
    assert "notion" in result["messages"][-1].content
    assert not result.get("__interrupt__")
    assert loads == []
    assert agent_auth.reads == []
    assert agent_auth.sessions == []


def test_unauthenticated_run_continues_without_optional_tools(
    monkeypatch: pytest.MonkeyPatch, agent_auth: _FakeAgentAuth
) -> None:
    _as_caller(monkeypatch, None)
    base = _consumer(slugs=())
    optional = CredentialConsumer(
        declaration=base.declaration,
        credentials=(),
        load=base.load,
        requires_identity=False,
    )
    middleware = create_credential_gate_middleware([optional])
    assert middleware is not None

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert middleware.before_agent(None, {}) is None


def test_channel_event_runs_without_integrations_a_person_must_connect(
    monkeypatch: pytest.MonkeyPatch, agent_auth: _FakeAgentAuth, interrupts: list[object]
) -> None:
    identity = {"user": {"kind": "service", "id": "mda:channel"}, "source": {"provider": "github"}}
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(gate_mod, "resolve_runtime_configurable", lambda runtime: runtime)
    calls: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=calls)])
    assert middleware is not None

    with pytest.warns(RuntimeWarning, match="a github event runs as the channel"):
        assert middleware.before_agent(None, {}) is None
    seen: list[_ModelRequest] = []
    middleware.wrap_model_call(_ModelRequest(), seen.append)

    assert seen[0].tools == []
    assert calls == []
    assert agent_auth.reads == []
    assert agent_auth.sessions == []
    assert interrupts == []


@pytest.mark.parametrize("requires_identity", [False, True], ids=["tool-gateway", "user"])
def test_answering_the_connect_card_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    agent_auth: _FakeAgentAuth,
    *,
    requires_identity: bool,
) -> None:
    """Tool Gateway runs without the connection and keeps its other tools; a user connection
    still ends the run."""
    _as_caller(monkeypatch, "principal-1")
    monkeypatch.setattr(gate_mod, "tool_gateway_context", lambda caller: caller)
    # Resuming replays the interrupt, which then returns.
    monkeypatch.setattr(gate_mod, "_interrupt", lambda _payload: None)
    credentials = _CONNECT_LINEAR["credentials"]

    def load_needing_linear(_tokens: Mapping[str, str], _context: object) -> list[object]:
        raise CredentialAuthorizationDeferredError(credentials, [_Tool("kit_search")])

    needing = CredentialConsumer(
        declaration=DECLARATION,
        credentials=(),
        load=load_needing_linear,
        cache_tools=False,
        requires_identity=requires_identity,
    )
    middleware = create_credential_gate_middleware([needing, _consumer(slugs=())])
    assert middleware is not None
    seen: list[_ModelRequest] = []

    if requires_identity:
        with pytest.raises(CredentialAuthorizationRequiredError):
            middleware.wrap_model_call(_ModelRequest(), seen.append)
        return
    with caplog.at_level("WARNING"):
        middleware.wrap_model_call(_ModelRequest(), seen.append)
    assert "still not connected: Linear" in caplog.text
    assert sorted(tool.name for tool in seen[0].tools) == ["kit_search", "notion__search"]


def test_studio_resume_on_a_channel_conversation_runs_without_user_integrations(
    monkeypatch: pytest.MonkeyPatch, agent_auth: _FakeAgentAuth, interrupts: list[object]
) -> None:
    identity = {"user": {"kind": "person", "id": "studio-alice"}, "source": {"provider": "studio"}}
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(gate_mod, "resolve_runtime_configurable", lambda runtime: runtime)
    monkeypatch.setattr(connections_mod, "on_channel_thread", lambda: True)
    calls: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=calls)])
    assert middleware is not None

    with pytest.warns(RuntimeWarning, match="continues a channel's conversation"):
        assert middleware.before_agent(None, {}) is None
    seen: list[_ModelRequest] = []
    middleware.wrap_model_call(_ModelRequest(), seen.append)

    assert seen[0].tools == []
    assert calls == []
    assert agent_auth.reads == []
    assert agent_auth.sessions == []
    assert interrupts == []


def test_github_sender_runs_without_integrations_they_would_have_to_connect(
    monkeypatch: pytest.MonkeyPatch, agent_auth: _FakeAgentAuth, interrupts: list[object]
) -> None:
    identity = {"user": {"kind": "person", "id": "github:7"}, "source": {"provider": "github"}}
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(gate_mod, "resolve_runtime_configurable", lambda runtime: runtime)
    calls: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=calls)])
    assert middleware is not None

    with pytest.warns(RuntimeWarning, match="does not map its github sender to a user"):
        assert middleware.before_agent(None, {}) is None
    seen: list[_ModelRequest] = []
    middleware.wrap_model_call(_ModelRequest(), seen.append)

    assert seen[0].tools == []
    assert calls == []
    assert agent_auth.sessions == []
    assert interrupts == []


def test_linked_slack_person_keeps_integrations_on_their_channel_conversation(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    identity = {
        "user": {"kind": "person", "id": "principal-1"},
        "source": {"provider": "slack", "thread_id": "thread-1"},
    }
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(connections_mod, "on_channel_thread", lambda: True)
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    loads: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=loads)])
    assert middleware is not None

    middleware.before_agent(None, {})

    assert loads == [{"notion": "ya29.caller"}]
    assert interrupts == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_uncached_consumers_load_once_per_run(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    asynchronous: bool,
) -> None:
    _as_caller(monkeypatch, "alice")
    loads: list[Mapping[str, str]] = []
    base = _consumer(slugs=(), calls=loads)
    consumer = CredentialConsumer(
        declaration=base.declaration, credentials=(), load=base.load, cache_tools=False
    )
    middleware = create_credential_gate_middleware([consumer])
    assert middleware is not None
    runtime = SimpleNamespace(execution_info=SimpleNamespace(run_id="run-1"))
    model = _ModelRequest()
    model.runtime = runtime
    tool = _ToolCallRequest("notion__search")
    tool.runtime = runtime

    async def receive(request: Any) -> Any:
        return request

    def trial() -> None:
        if asynchronous:
            asyncio.run(middleware.abefore_agent({}, runtime))
            for _ in range(2):
                assert asyncio.run(middleware.awrap_model_call(model, receive)).tools
                assert asyncio.run(middleware.awrap_tool_call(tool, receive)).tool is not None
        else:
            middleware.before_agent({}, runtime)
            for _ in range(2):
                assert middleware.wrap_model_call(model, lambda request: request).tools
                assert middleware.wrap_tool_call(tool, lambda request: request).tool is not None

    trial()
    assert len(loads) == 1
    _as_caller(monkeypatch, "bob")
    trial()
    assert len(loads) == 2
    runtime.execution_info.run_id = "run-2"
    trial()
    assert len(loads) == 3
    trial()
    assert len(loads) == 4


def test_run_cache_checks_identity_and_run_on_every_lookup(
    monkeypatch: pytest.MonkeyPatch, agent_auth: _FakeAgentAuth
) -> None:
    _as_caller(monkeypatch, "alice")
    loads: list[Mapping[str, str]] = []
    base = _consumer(slugs=(), calls=loads)
    middleware = create_credential_gate_middleware(
        [
            CredentialConsumer(
                declaration=base.declaration, credentials=(), load=base.load, cache_tools=False
            )
        ]
    )
    assert middleware is not None
    request = _ModelRequest()
    request.runtime = SimpleNamespace(execution_info=SimpleNamespace(run_id="run-1"))
    middleware.wrap_model_call(request, lambda request: request)
    middleware.wrap_model_call(request, lambda request: request)
    assert len(loads) == 1
    _as_caller(monkeypatch, None)
    assert not middleware.wrap_model_call(request, lambda request: request).tools
    _as_caller(monkeypatch, "bob")
    middleware.wrap_model_call(request, lambda request: request)
    assert len(loads) == 2
    request.runtime.execution_info.run_id = "run-2"
    middleware.wrap_model_call(request, lambda request: request)
    assert len(loads) == 3
    request.runtime.execution_info.run_id = None
    middleware.wrap_model_call(request, lambda request: request)
    middleware.wrap_model_call(request, lambda request: request)
    assert len(loads) == 5


@pytest.mark.parametrize("asynchronous", [False, True])
def test_graph_reuses_tools_across_model_and_tool_nodes(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Model:
            return self

    _as_caller(monkeypatch, "alice")
    tool = StructuredTool.from_function(lambda: "ok", name="search", description="Search")
    loads: list[str] = []

    def load(_tokens: Mapping[str, str], context: AgentAuthContext) -> list[Any]:
        loads.append(context.principal_id)
        return [tool]

    gate = create_credential_gate_middleware(
        [CredentialConsumer(declaration=object(), credentials=(), load=load, cache_tools=False)]
    )
    model = Model(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "call-1"}]),
            AIMessage(content="done"),
        ]
    )
    graph = create_agent(model=model, middleware=[gate])
    for expected in (1, 2):
        state = {"messages": [{"role": "user", "content": "search"}]}
        config = {"run_id": uuid4()}
        result = (
            asyncio.run(graph.ainvoke(state, config))
            if asynchronous
            else graph.invoke(state, config)
        )
        assert result["messages"][-1].content == "done"
        assert len(loads) == expected


@pytest.mark.parametrize("asynchronous", [False, True])
def test_lapsed_grant_interrupts_and_resumes_with_same_run_tools(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    asynchronous: bool,
) -> None:
    _as_caller(monkeypatch, "alice")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "initial"
    loads: list[str] = []
    invoked: list[str] = []

    def search() -> str:
        token = agent_auth.granted.get("notion")
        if token is None:
            raise RuntimeError("missing grant reached tool")
        invoked.append(token)
        return "ok"

    tool = StructuredTool.from_function(search, name="search", description="Search")

    def load(_tokens: Mapping[str, str], context: AgentAuthContext) -> list[Any]:
        loads.append(context.principal_id)
        return [tool]

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Model:
            return self

        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            result = super()._generate(*args, **kwargs)
            if result.generations[0].message.tool_calls:
                agent_auth.granted.pop("notion", None)
            return result

    middleware = create_credential_gate_middleware(
        [
            CredentialConsumer(
                declaration=object(),
                credentials=(connections.get("notion", {"type": "user"}),),
                load=load,
                cache_tools=False,
            )
        ]
    )
    graph = create_agent(
        model=Model(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "call"}]),
                AIMessage(content="done"),
            ]
        ),
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )
    config = {"run_id": uuid4(), "configurable": {"thread_id": "reconnect"}}

    def invoke(value: Any) -> Any:
        return (
            asyncio.run(graph.ainvoke(value, config))
            if asynchronous
            else graph.invoke(value, config)
        )

    paused = invoke({"messages": [{"role": "user", "content": "search"}]})
    assert paused["__interrupt__"][0].value["type"] == "credential_authorization_required"
    assert paused["__interrupt__"][0].value["credentials"][0]["slug"] == "notion"
    assert invoked == []
    assert loads == ["alice"]
    agent_auth.granted["notion"] = "reconnected"
    resumed = invoke(Command(resume=True))
    assert resumed["messages"][-1].content == "done"
    assert not resumed.get("__interrupt__")
    assert invoked == ["reconnected"]
    assert loads == ["alice"]


def test_tools_survive_a_resume_that_rebuilds_the_middleware(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    loads: list[Mapping[str, str]] = []

    first = create_credential_gate_middleware([_consumer(calls=loads)])
    assert first is not None
    first.before_agent(None, {})

    # A resumed run re-enters through a fresh graph factory, so the middleware
    # instance that served the first turn is gone.
    resumed = create_credential_gate_middleware([_consumer(calls=loads)])
    assert resumed is not None
    request = resumed.wrap_model_call(_ModelRequest(), lambda seen: seen)

    assert [tool.name for tool in request.tools] == ["notion__search"]
    assert loads == [{"notion": "ya29.caller"}]


def test_tool_call_resolves_without_a_preceding_model_call(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    request = middleware.wrap_tool_call(_ToolCallRequest("notion__search"), lambda seen: seen)

    assert request.tool is not None
    assert request.tool.name == "notion__search"


def test_one_caller_never_sees_another_callers_tools(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    _as_caller(monkeypatch, "alice")
    middleware.before_agent(None, {})
    _as_caller(monkeypatch, "bob")
    middleware.before_agent(None, {})

    # Two callers, so the declaration is loaded once per principal.
    assert agent_auth.reads == ["notion", "notion", "notion", "notion"]


def test_a_lapsed_cache_entry_is_reloaded(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    clock = _FakeClock()
    monkeypatch.setattr(gate_mod, "time", clock)
    loads: list[Mapping[str, str]] = []
    middleware = create_credential_gate_middleware([_consumer(calls=loads)])
    assert middleware is not None

    middleware.before_agent(None, {})
    assert len(loads) == 1

    middleware.before_agent(None, {})
    assert len(loads) == 1

    clock.now = gate_mod._TOOL_CACHE_TTL_SECONDS * 2
    middleware.before_agent(None, {})

    assert len(loads) == 2


@pytest.mark.parametrize("cache_tools", [False, True])
def test_threads_racing_a_lapsed_entry_load_once(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
    cache_tools: bool,
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    clock = _FakeClock()
    monkeypatch.setattr(gate_mod, "time", clock)
    started = threading.Barrier(2)
    loads: list[Mapping[str, str]] = []

    def load(access_tokens: Mapping[str, str], _context: AgentAuthContext) -> list[object]:
        loads.append(dict(access_tokens))
        # Hold the load open so a second thread reaches the cache meanwhile.
        time_module.sleep(0.05)
        return [_Tool("notion__search")]

    consumer = CredentialConsumer(
        declaration=DECLARATION,
        credentials=(connections.get("notion", {"type": "user"}),),
        load=load,
        cache_tools=cache_tools,
    )
    middleware = create_credential_gate_middleware([consumer])
    assert middleware is not None

    middleware.before_agent(None, {})
    assert len(loads) == 1
    clock.now = gate_mod._TOOL_CACHE_TTL_SECONDS * 2

    def refresh() -> None:
        started.wait()
        request = _ModelRequest([])
        request.runtime = SimpleNamespace(execution_info=SimpleNamespace(run_id="run"))
        middleware.wrap_model_call(request, lambda seen: seen)

    threads = [threading.Thread(target=refresh) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(loads) == 2


@pytest.mark.parametrize("cache_tools", [False, True])
def test_a_failed_load_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
    cache_tools: bool,
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    attempts: list[int] = []

    def load(_access_tokens: Mapping[str, str], _context: AgentAuthContext) -> list[object]:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("mcp unreachable")
        return [_Tool("notion__search")]

    middleware = create_credential_gate_middleware(
        [
            CredentialConsumer(
                declaration=DECLARATION,
                credentials=(connections.get("notion", {"type": "user"}),),
                load=load,
                cache_tools=cache_tools,
            )
        ]
    )
    assert middleware is not None

    runtime = SimpleNamespace(execution_info=SimpleNamespace(run_id="run"))
    with pytest.raises(RuntimeError, match="mcp unreachable"):
        middleware.before_agent(None, runtime)
    middleware.before_agent(None, runtime)

    assert len(attempts) == 2


def test_async_hooks_gate_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion")
    agent_auth.granted["notion"] = "ya29.caller"
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    async def _drive() -> _ModelRequest:
        await middleware.abefore_agent(None, {})

        async def handler(seen: _ModelRequest) -> _ModelRequest:
            return seen

        return await middleware.awrap_model_call(_ModelRequest(), handler)

    request = asyncio.run(_drive())

    assert [tool.name for tool in request.tools] == ["notion__search"]


#: The interrupt a refused Linear call raises, in the shape every channel renders.
_CONNECT_LINEAR = {
    "type": "credential_authorization_required",
    "message": "Connect the following integrations to continue.",
    "credentials": [
        {
            "slug": "mt-linear",
            "kind": "oauth2",
            "connect_url": "https://idp.example/linear",
            "auth_id": "sess-linear",
            "provider": "Linear",
        }
    ],
}


@pytest.fixture
def resumes(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Interrupts that return, as ``interrupt`` does when the run resumes."""
    seen: list[object] = []
    monkeypatch.setattr(gate_mod, "_interrupt", seen.append)
    return seen


def test_other_tool_failures_are_raised(
    monkeypatch: pytest.MonkeyPatch, resumes: list[object]
) -> None:
    _as_caller(monkeypatch, "principal-1")
    middleware = create_credential_gate_middleware([_consumer(tools=(), slugs=())])
    assert middleware is not None

    def handler(_request: _ToolCallRequest) -> str:
        raise RuntimeError("kit unavailable")

    with pytest.raises(RuntimeError, match="kit unavailable"):
        middleware.wrap_tool_call(_ToolCallRequest("kit_linear_create_issue"), handler)
    assert resumes == []


_STUDIO_LOCAL_DEV = {"user": {"kind": "service", "id": "studio"}, "source": {"provider": "studio"}}
_LINKED_SLACK_PERSON = {
    "user": {"kind": "person", "id": "U123"},
    "source": {"provider": "slack"},
    "agent_auth_principal_id": "principal-1",
}


def test_consumers_load_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion", "linear")
    agent_auth.granted.update(notion="ya29.notion", linear="ya29.linear")
    # Each load waits for the other, so a serial gate would time out.
    both_loading = threading.Barrier(2, timeout=5)

    def consumer(slug: str) -> CredentialConsumer:
        def load(_access_tokens: Mapping[str, str], _context: AgentAuthContext) -> list[object]:
            both_loading.wait()
            return [_Tool(f"{slug}__search")]

        return CredentialConsumer(
            declaration=object(),
            credentials=(connections.get(slug, {"type": "user"}),),
            load=load,
        )

    middleware = create_credential_gate_middleware([consumer("notion"), consumer("linear")])
    assert middleware is not None

    request = middleware.wrap_model_call(_ModelRequest(), lambda seen: seen)

    assert [tool.name for tool in request.tools] == ["notion__search", "linear__search"]
    assert interrupts == []


def test_concurrent_loads_missing_grants_interrupt_once(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion", "linear")
    middleware = create_credential_gate_middleware(
        [
            CredentialConsumer(
                declaration=object(),
                credentials=(connections.get(slug, {"type": "user"}),),
                load=lambda _tokens, _context: [],
            )
            for slug in ("notion", "linear")
        ]
    )
    assert middleware is not None

    with pytest.raises(_InterruptedError):
        middleware.wrap_model_call(_ModelRequest(), lambda seen: seen)

    assert len(interrupts) == 1
    payload = interrupts[0]
    assert isinstance(payload, dict)
    assert [credential["slug"] for credential in payload["credentials"]] == ["notion", "linear"]


def test_concurrent_load_failure_propagates_in_consumer_order(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    _as_caller(monkeypatch, "principal-1")
    agent_auth.workspace = _oauth_workspace("notion", "linear")
    agent_auth.granted.update(notion="ya29.notion", linear="ya29.linear")

    def failing(message: str) -> Any:
        def load(_tokens: Mapping[str, str], _context: AgentAuthContext) -> list[object]:
            raise RuntimeError(message)

        return load

    middleware = create_credential_gate_middleware(
        [
            CredentialConsumer(
                declaration=object(),
                credentials=(connections.get(slug, {"type": "user"}),),
                load=failing(f"{slug} unreachable"),
            )
            for slug in ("notion", "linear")
        ]
    )
    assert middleware is not None

    with pytest.raises(RuntimeError, match="notion unreachable"):
        middleware.wrap_model_call(_ModelRequest(), lambda seen: seen)
    assert interrupts == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "error",
    [CredentialStoreUnavailableError("temporarily unavailable", 502), RuntimeError("load failed")],
)
def test_static_tools_skip_credential_lookups(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, error: Exception
) -> None:
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    unavailable = Mock(side_effect=error)
    monkeypatch.setattr(gate_mod, "_load_all", unavailable)
    request = _ToolCallRequest("read_file")
    request.tool = _Tool("read_file")
    calls: list[object] = []

    def handler(value: object) -> str:
        calls.append(value)
        return "tool result"

    if asynchronous:

        async def async_handler(value: object) -> str:
            return handler(value)

        result = asyncio.run(middleware.awrap_tool_call(request, async_handler))
    else:
        result = middleware.wrap_tool_call(request, handler)
    assert result == "tool result"
    assert calls == [request]
    unavailable.assert_not_called()


@pytest.fixture
def credential_log_context() -> Iterator[LogContext]:
    context = LogContext(
        trace_id="a" * 32, attributes={"org_id": "org-1", "deployment_id": "deployment-1"}
    )
    token = enter_log_context(context)
    try:
        yield context
    finally:
        exit_log_context(token)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", [502, None])
def test_transient_lookup_failure_is_recoverable_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    asynchronous: bool,
    status: int | None,
    captured_logs: CapturedLogs,
    credential_log_context: LogContext,
) -> None:
    _as_caller(monkeypatch, "principal-1")
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    def unavailable(*args: object) -> list[object]:
        raise CredentialStoreUnavailableError("must-not-leak", status)

    monkeypatch.setattr(gate_mod, "_load_all", unavailable)
    request = _ToolCallRequest("notion__search")
    request.tool_call["id"] = "call-1"
    calls: list[object] = []
    if asynchronous:

        async def handler(value: object) -> None:
            calls.append(value)

        message = asyncio.run(middleware.awrap_tool_call(request, handler))
        assert asyncio.run(middleware.awrap_model_call(_ModelRequest(), handler)) is None
    else:
        message = middleware.wrap_tool_call(request, calls.append)
        assert middleware.wrap_model_call(_ModelRequest(), calls.append) is None
    assert message.status == "error"
    assert message.tool_call_id == "call-1"
    assert len(calls) == 1
    monkeypatch.setattr(gate_mod, "_ensure_grants", unavailable)
    blocked = (
        asyncio.run(middleware.abefore_agent(None, {}))
        if asynchronous
        else middleware.before_agent(None, {})
    )
    assert blocked["jump_to"] == "end"
    assert "temporarily unavailable" in blocked["messages"][0]["content"]
    assert [record.attributes for record in captured_logs.records] == [
        {
            **credential_log_context.attributes,
            "stage": stage,
            "error.kind": "credential_store_unavailable",
            **({"http.status_code": status} if status is not None else {}),
        }
        for stage in ("tool_call", "model_call", "before_agent")
    ]
    for record in captured_logs.records:
        assert record.severity == "WARN"
        assert record.body == "credential store unavailable"
        assert record.trace_id == credential_log_context.trace_id
        assert record.span_id == credential_log_context.span_id


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("bound", [False, True])
def test_transient_failure_inside_tool_returns_error_without_retry(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, bound: bool
) -> None:
    _as_caller(monkeypatch, "principal-1")
    monkeypatch.setattr(gate_mod, "_load_all", lambda *_args: [])
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None
    request = _ToolCallRequest("execute")
    request.tool_call["id"] = "call-outage"
    if bound:
        request.tool = _Tool("execute")
    handler = Mock(side_effect=CredentialStoreUnavailableError("must-not-leak", 429))

    async def async_handler(value: object) -> Any:
        return handler(value)

    message = (
        asyncio.run(middleware.awrap_tool_call(request, async_handler))
        if asynchronous
        else middleware.wrap_tool_call(request, handler)
    )
    assert message.status == "error"
    assert message.tool_call_id == "call-outage"
    assert "temporarily unavailable" in message.content
    assert "must-not-leak" not in message.content
    handler.assert_called_once()
    handler.side_effect = RuntimeError("unrelated failure")
    if asynchronous:
        with pytest.raises(RuntimeError, match="unrelated failure"):
            asyncio.run(middleware.awrap_tool_call(request, async_handler))
    else:
        with pytest.raises(RuntimeError, match="unrelated failure"):
            middleware.wrap_tool_call(request, handler)


def _agent_owned_schedule(monkeypatch: pytest.MonkeyPatch, *, scheduled: bool = True) -> object:
    configurable: dict[str, object] = {"langgraph_auth_user": {"mda_scheduled_run": scheduled}}
    identity = {
        "user": {"kind": "service", "id": "mda:schedule:assistant-1"},
        "source": {"provider": "schedule"},
    }
    monkeypatch.setattr(gate_mod, "build_runtime_identity", lambda _configurable: identity)
    monkeypatch.setattr(gate_mod, "resolve_runtime_configurable", lambda runtime: runtime)

    def no_person(_identity: object) -> AgentAuthContext:
        raise CredentialStoreError("service callers cannot own OAuth grants")

    monkeypatch.setattr(gate_mod, "resolve_agent_auth_context", no_person)
    agent = AgentAuthContext(
        base_url="https://api.smith.langchain.com",
        agent_id="deployment-1",
        principal_id="",
        api_key="platform-key",
    )
    monkeypatch.setattr(gate_mod, "tool_gateway_context", lambda caller: caller or agent)
    return configurable


def test_agent_owned_schedule_loads_tool_gateway_as_the_agent(
    monkeypatch: pytest.MonkeyPatch,
    agent_auth: _FakeAgentAuth,
    interrupts: list[object],
) -> None:
    runtime = _agent_owned_schedule(monkeypatch)
    contexts: list[AgentAuthContext] = []
    user_loads: list[object] = []

    def load_gateway(_tokens: Mapping[str, str], context: AgentAuthContext) -> list[object]:
        contexts.append(context)
        return [_Tool("parallel_search")]

    user = CredentialConsumer(
        declaration=object(),
        credentials=(connections.get("notion", {"type": "user"}),),
        load=lambda *args: user_loads.append(args) or [_Tool("notion_search")],
        cache_tools=False,
    )
    gateway = CredentialConsumer(
        declaration=object(),
        credentials=(),
        load=load_gateway,
        cache_tools=False,
        requires_identity=False,
    )
    middleware = create_credential_gate_middleware([user, gateway])
    assert middleware is not None

    with pytest.warns(RuntimeWarning, match="acts for no person"):
        assert middleware.before_agent(None, runtime) is None
    request = _ModelRequest([_Tool("authored")])
    request.runtime = runtime
    seen = middleware.wrap_model_call(request, lambda passed: passed)

    assert [tool.name for tool in seen.tools] == ["authored", "parallel_search"]
    assert contexts
    assert {context.principal_id for context in contexts} == {""}
    assert user_loads == []
    assert agent_auth.reads == []
    assert agent_auth.sessions == []
    assert interrupts == []


def test_only_an_agent_owned_schedule_uses_tool_gateway_as_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Channel events, unmapped senders, outside callers and anonymous runs have no
    person either, but must not use the agent's connected accounts."""
    monkeypatch.setattr(gate_mod, "_auth_context", lambda _runtime: None)
    monkeypatch.setattr(gate_mod, "_agent_owned_schedule", lambda _runtime: False)
    loads: list[object] = []
    gateway = CredentialConsumer(
        declaration=object(),
        credentials=(),
        load=lambda *args: loads.append(args) or [_Tool("kit_search")],
        cache_tools=False,
        requires_identity=False,
    )
    middleware = create_credential_gate_middleware([gateway])
    assert middleware is not None
    seen: list[_ModelRequest] = []

    middleware.wrap_model_call(_ModelRequest([_Tool("authored")]), seen.append)

    assert [tool.name for tool in seen[0].tools] == ["authored"]
    assert loads == []


def test_unscheduled_service_caller_still_needs_a_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _agent_owned_schedule(monkeypatch, scheduled=False)
    middleware = create_credential_gate_middleware([_consumer()])
    assert middleware is not None

    with pytest.raises(CredentialStoreError, match="service callers"):
        middleware.before_agent(None, runtime)
