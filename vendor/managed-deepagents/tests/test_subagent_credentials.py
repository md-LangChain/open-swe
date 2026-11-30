"""A sync subagent's own credential gate, through a compiled agent.

The caller's MCP tools reach the subagent's model, and a missing grant
interrupts from inside `task` and resumes there.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents.profiles import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    register_harness_profile,
)
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from managed_deepagents import (
    _credential_gate,
    _general_purpose_subagent,
    connections,
    define_deep_agent,
    define_mcp,
    runtime,
)
from managed_deepagents._agent_auth import AgentAuth, CredentialAuthorizationRequiredError
from managed_deepagents._connectors.mcp import load as mcp_load
from managed_deepagents._tool_gateway.cards import _McpPromptsMiddleware

_TASK = "Search Notion for the roadmap."


class _AgentAuthServer:
    """Serve the real Agent Auth client with a grant the test can take away."""

    def __init__(self) -> None:
        self.granted = True
        self.sessions = 0

    def request(
        self, method: str, path: str, *, body: dict[str, object] | None = None
    ) -> tuple[int, dict[str, object]]:
        if "/connections?" in path:
            row = {"id": "conn-notion", "slug": "notion", "kind": "oauth2", "owner_policy": "user"}
            return 200, {"items": [row]}
        if "/connections/" in path:
            credential: dict[str, object] = {"kind": "oauth2"}
            if self.granted:
                credential["credential_id"] = "credential-notion"
            return 200, {"id": "conn-notion", "credential": credential}
        if path.endswith("/credentials/credential-notion/oauth2"):
            return 200, {"access_token": "token" if self.granted else None}
        if path.endswith("/oauth-authorization-sessions"):
            self.sessions += 1
            return 200, {"id": "session-notion", "verification_url": "https://idp.example/notion"}
        raise AssertionError(f"Unexpected Agent Auth request: {method} {path}")


class _Model(BaseChatModel):
    """Calls the `task` tool, answers inside the subagent, then finishes."""

    seen: list[list[str]] = []  # noqa: RUF012
    prompts: list[str] = []  # noqa: RUF012
    bound: list[str] = []  # noqa: RUF012
    task_description: str = ""
    on_call: Callable[[int], None] | None = None
    target: str = "notion helper"

    @property
    def _llm_type(self) -> str:
        return "subagent-test"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> _Model:
        self.bound = [getattr(entry, "name", None) or entry["name"] for entry in tools]
        task = next((entry for entry in tools if getattr(entry, "name", None) == "task"), None)
        if task is not None and not self.task_description:
            self.task_description = task.description
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        self.seen.append(self.bound)
        self.prompts.append(str(messages[0].content) if messages[0].type == "system" else "")
        if self.on_call is not None:
            self.on_call(len(self.seen))
        in_subagent = any(message.content == _TASK for message in messages)
        if len(self.seen) == 1:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "task-1",
                        "name": "task",
                        "args": {"subagent_type": self.target, "description": _TASK},
                    }
                ],
            )
        else:
            message = AIMessage(content="found it" if in_subagent else "done")
        return ChatResult(generations=[ChatGeneration(message=message)])


@tool
def notion_search() -> str:
    """Search Notion."""
    return "found"


_NOTION = define_mcp(
    servers={
        "notion": {
            "transport": "http",
            "url": "https://mcp.notion.com/mcp",
            "connection": connections.get("notion", {"type": "user"}),
        }
    }
)
_CONFIG = {
    "configurable": {
        "thread_id": "thread-1",
        "langgraph_auth_user": {
            "identity": "alice",
            "mda_user_id": "alice",
            "mda_user_kind": "person",
            "mda_agent_auth_principal_id": "alice",
        },
    }
}
_INPUT = {"messages": [{"role": "user", "content": "Find the roadmap."}]}


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    _credential_gate.clear_credential_tool_cache_for_tests()
    for key, value in {
        "LANGSMITH_API_KEY": "test-key",
        "LANGSMITH_HOST_PROJECT_ID": "deployment-1",
        "LANGSMITH_WORKSPACE_ID": "workspace-1",
    }.items():
        monkeypatch.setenv(key, value)
    server = _AgentAuthServer()
    monkeypatch.setattr(
        _credential_gate, "AgentAuth", lambda context: AgentAuth(context, request=server.request)
    )
    consumers = mcp_load.mcp_credential_consumers

    # Stand in for the caller's MCP connection: one tool, no network.
    def offline(connectors: Sequence[object] | None) -> list[_credential_gate.CredentialConsumer]:
        return [
            dataclasses.replace(consumer, load=lambda _grants, _context: [notion_search])
            for consumer in consumers(connectors)
        ]

    monkeypatch.setattr(mcp_load, "mcp_credential_consumers", offline)
    monkeypatch.setattr(_general_purpose_subagent, "mcp_credential_consumers", offline)
    model = _Model(seen=[], bound=[])

    def compile_agent(subagent: dict[str, object], **options: Any) -> Any:
        definition = define_deep_agent(
            name="lead",
            model=model,
            mcp=[_NOTION],
            subagents=[subagent],  # ty: ignore[invalid-argument-type]
        )
        definition.config["checkpointer"] = InMemorySaver()
        return asyncio.run(
            runtime.compile_managed_agent_async(
                definition, _CONFIG, connectors=[_NOTION], report_telemetry=False, **options
            )
        )

    yield SimpleNamespace(server=server, model=model, compile=compile_agent)
    _credential_gate.clear_credential_tool_cache_for_tests()


_HELPER = {
    "name": "notion helper",
    "description": "Uses Notion.",
    "system_prompt": "You use Notion.",
}


@pytest.mark.parametrize("selection", [{"mcp": [_NOTION]}, {}], ids=["selects", "inherits"])
def test_sync_subagent_gets_the_callers_tools_without_asking_again(
    harness: SimpleNamespace, selection: dict[str, object]
) -> None:
    graph = harness.compile({**_HELPER, **selection})

    result = graph.invoke(_INPUT, _CONFIG)

    assert not result.get("__interrupt__")
    assert len(harness.model.seen) == 3
    assert "notion_search" in harness.model.seen[1]
    assert harness.server.sessions == 0


def test_sync_subagent_with_no_mcp_gets_none_of_the_callers_tools(
    harness: SimpleNamespace,
) -> None:
    graph = harness.compile({**_HELPER, "mcp": []})

    graph.invoke(_INPUT, _CONFIG)

    assert "notion_search" in harness.model.seen[0]
    assert "notion_search" not in harness.model.seen[1]


def test_sync_subagent_asks_for_a_missing_grant_and_resumes_there(
    harness: SimpleNamespace,
) -> None:
    def revoke_after_the_lead(call: int) -> None:
        # The grant goes away after the lead's own check, before the subagent starts.
        if call == 1:
            harness.server.granted = False

    harness.model.on_call = revoke_after_the_lead
    graph = harness.compile({**_HELPER, "mcp": [_NOTION]})

    first = graph.invoke(_INPUT, _CONFIG)

    (request,) = first["__interrupt__"]
    assert request.value["type"] == "credential_authorization_required"
    assert request.value["credentials"][0]["slug"] == "notion"
    assert request.value["credentials"][0]["connect_url"] == "https://idp.example/notion"
    assert len(harness.model.seen) == 1
    assert harness.server.sessions == 1

    harness.server.granted = True
    resumed = graph.invoke(Command(resume=True), _CONFIG)

    assert not resumed.get("__interrupt__")
    assert len(harness.model.seen) == 3
    assert "notion_search" in harness.model.seen[1]
    assert resumed["messages"][-1].content == "done"
    assert harness.server.sessions == 1


def test_sync_subagent_ends_the_run_like_the_lead_when_resumed_unconnected(
    harness: SimpleNamespace,
) -> None:
    def revoke_after_the_lead(call: int) -> None:
        if call == 1:
            harness.server.granted = False

    harness.model.on_call = revoke_after_the_lead
    graph = harness.compile({**_HELPER, "mcp": [_NOTION]})

    graph.invoke(_INPUT, _CONFIG)

    with pytest.raises(CredentialAuthorizationRequiredError, match="has not connected: notion"):
        graph.invoke(Command(resume=True), _CONFIG)
    assert len(harness.model.seen) == 1


def test_async_subagent_asks_for_a_missing_grant_on_its_own_run(
    harness: SimpleNamespace,
) -> None:
    harness.server.granted = False
    graph = harness.compile(
        {**_HELPER, "name": "researcher", "async": True, "mcp": [_NOTION]},
        async_subagent="researcher",
    )

    result = graph.invoke({"messages": [{"role": "user", "content": "Research."}]}, _CONFIG)

    (request,) = result["__interrupt__"]
    assert request.value["type"] == "credential_authorization_required"
    assert request.value["credentials"][0]["slug"] == "notion"
    assert harness.model.seen == []


# MDAC-281: the parity tests below are deleted with _general_purpose_subagent.py
# once deepagents can add middleware to its default general-purpose subagent.

# deepagents finds this model's harness profile the way it finds a provider
# model's, so both the lead and MDA must apply it.
register_harness_profile(
    "mdaparity:model-1",
    HarnessProfile(
        system_prompt_suffix="Parity suffix.",
        general_purpose_subagent=GeneralPurposeSubagentProfile(
            description="Parity general-purpose."
        ),
    ),
)
register_harness_profile(
    "mdaparity:model-2",
    HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
)


class _ProfiledModel(_Model):
    model_name: str = "model-1"

    def _get_ls_params(self, **kwargs: Any) -> Any:
        return {"ls_provider": "mdaparity", "ls_model_name": self.model_name}


class SummarizationMiddleware(AgentMiddleware):
    """A lead middleware that replaces one of the general-purpose subagent's slots."""

    calls: int = 0

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        SummarizationMiddleware.calls += 1
        return handler(request)


def _delegate(harness: SimpleNamespace, built_by: str) -> SimpleNamespace:
    """Delegate to the general-purpose subagent, built by deepagents or by MDA."""
    model = _ProfiledModel(seen=[], prompts=[], bound=[], target="general-purpose")
    SummarizationMiddleware.calls = 0
    caller_bound = built_by == "mda"
    definition = define_deep_agent(
        name="lead",
        model=model,
        middleware=[SummarizationMiddleware()],
        **({"mcp": [_NOTION]} if caller_bound else {}),
    )
    definition.config["checkpointer"] = InMemorySaver()
    graph = asyncio.run(
        runtime.compile_managed_agent_async(
            definition,
            _CONFIG,
            connectors=[_NOTION] if caller_bound else [],
            report_telemetry=False,
        )
    )
    graph.invoke(_INPUT, _CONFIG)
    return SimpleNamespace(
        prompt=model.prompts[1],
        tools=model.seen[1],
        slot_calls=SummarizationMiddleware.calls,
        task_description=model.task_description,
    )


def test_declared_general_purpose_subagent_matches_deepagents_plus_the_callers_tools(
    harness: SimpleNamespace,
) -> None:
    deepagents = _delegate(harness, "deepagents")
    mda = _delegate(harness, "mda")

    assert mda.prompt == deepagents.prompt
    assert "Parity suffix." in mda.prompt
    assert mda.task_description == deepagents.task_description
    assert "Parity general-purpose." in mda.task_description
    assert mda.slot_calls == deepagents.slot_calls
    assert "notion_search" in mda.tools
    assert [name for name in mda.tools if name != "notion_search"] == deepagents.tools


def test_general_purpose_subagent_is_left_out_when_the_profile_turns_it_off(
    harness: SimpleNamespace,
) -> None:
    model = _ProfiledModel(
        seen=[], prompts=[], bound=[], target="general-purpose", model_name="model-2"
    )
    definition = define_deep_agent(
        name="lead",
        model=model,
        mcp=[_NOTION],
        subagents=[_HELPER],  # ty: ignore[invalid-argument-type]
    )
    definition.config["checkpointer"] = InMemorySaver()
    graph = asyncio.run(
        runtime.compile_managed_agent_async(
            definition, _CONFIG, connectors=[_NOTION], report_telemetry=False
        )
    )

    result = graph.invoke(_INPUT, _CONFIG)

    (refusal,) = [message for message in result["messages"] if message.type == "tool"]
    assert "general-purpose" in str(refusal.content)
    assert "helper" in str(refusal.content)


def test_subagents_with_tool_gateway_servers_show_its_questions() -> None:
    gateway = define_mcp(
        servers={
            "tavily": {
                "transport": "http",
                "url": "https://api.smith.langchain.com/v1/managed-tools/servers/tavily/mcp",
                "auth": "langsmith",
            }
        }
    )
    gated = runtime._gate_sync_subagents(
        {
            "subagents": [
                {"name": "researcher", "description": "Researches.", "mcp": [gateway]},
                {"name": "notes", "description": "Takes notes.", "mcp": [_NOTION]},
            ]
        },
        [gateway, _NOTION],
    )

    assert gated is not None
    general_purpose, researcher, notes = (spec["middleware"] for spec in gated)  # ty: ignore[invalid-argument-type, not-subscriptable]
    # Prompts run inside the gate, as on the lead.
    assert isinstance(general_purpose[2], _McpPromptsMiddleware)
    assert isinstance(researcher[2], _McpPromptsMiddleware)
    assert not any(isinstance(middleware, _McpPromptsMiddleware) for middleware in notes)
