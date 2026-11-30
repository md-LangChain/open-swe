"""Credential gate topology and tool-call interrupts in a compiled agent graph."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Literal

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph_sdk.runtime import ServerRuntime, _ExecutionRuntime, _ReadRuntime

from managed_deepagents import (
    DeepAgentDefinition,
    ManagedRunContext,
    connections,
    define_deep_agent,
    define_mcp,
    define_sandbox,
    runtime,
)
from managed_deepagents import _credential_gate as gate_mod
from managed_deepagents import _sandbox_proxy as sandbox_proxy
from managed_deepagents._agent_auth import AgentAuthContext
from managed_deepagents._connectors.mcp import load as mcp_load
from tests.mcp_server import KIT_PATH, LINEAR


class _Model(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "credential-gate-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Model:
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


@pytest.mark.parametrize("consumer", ["sandbox", "mcp"])
@pytest.mark.parametrize("access_context", ["threads.read", "threads.update"])
def test_factory_inspection_keeps_credential_gate_without_loading_resources(
    monkeypatch: pytest.MonkeyPatch,
    consumer: str,
    access_context: Literal["threads.read", "threads.update"],
) -> None:
    connection = connections.get("example", {"type": "user"})
    model = _Model()

    def build(_runtime: ServerRuntime[ManagedRunContext]) -> DeepAgentDefinition:
        if consumer == "sandbox":
            return define_deep_agent(
                name="credential-inspection",
                model=model,
                sandbox=define_sandbox(
                    proxy_config={
                        "rules": [{"headers": [{"name": "Authorization", "value": connection}]}]
                    }
                ),
            )
        return define_deep_agent(
            name="credential-inspection",
            model=model,
            # Subagents get their own gate, which must not load anything either.
            subagents=[{"name": "helper", "description": "Helps.", "system_prompt": "Help."}],
            mcp=[
                define_mcp(
                    servers={
                        "example": {
                            "transport": "http",
                            "url": "https://example.com/mcp",
                            "connection": connection,
                        }
                    }
                )
            ],
        )

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("inspection must not load resources or credentials")

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_resolve_managed_sandbox", forbidden)
        patch.setattr(runtime, "_create_langsmith_sandbox", forbidden)
        patch.setattr(sandbox_proxy, "resolve_sandbox_proxy_config", forbidden)
        patch.setattr(runtime, "_open_context_backend", forbidden)
        patch.setattr(runtime, "load_tools_by_connector", forbidden)
        patch.setattr(gate_mod, "AgentAuth", forbidden)
        patch.setattr(connections, "resolve", forbidden)
        inspected = asyncio.run(
            runtime.compile_managed_agent_async(
                build,
                report_telemetry=False,
                runtime=_ReadRuntime(access_context=access_context, store=InMemoryStore()),
            )
        )

    reference = asyncio.run(
        runtime.compile_managed_agent_async(
            build,
            report_telemetry=False,
            runtime=_ExecutionRuntime(
                access_context="threads.create_run", store=InMemoryStore(), context={}
            ),
        )
    )
    assert "mda-credential-gate.before_agent" in reference.get_graph().nodes
    assert list(inspected.get_graph().nodes) == list(reference.get_graph().nodes)
    assert inspected.get_graph().edges == reference.get_graph().edges
    assert inspected.get_input_jsonschema() == reference.get_input_jsonschema()
    assert inspected.get_output_jsonschema() == reference.get_output_jsonschema()


class _ParallelCalls(BaseChatModel):
    """Makes ``calls`` in one turn, then answers once their results are in."""

    calls: list[dict[str, Any]]

    @property
    def _llm_type(self) -> str:
        return "credential-gate-parallel"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ParallelCalls:
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        if isinstance(messages[-1], ToolMessage):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="", tool_calls=self.calls))]
        )


_GITHUB = {
    **LINEAR,
    "slug": "mt-github",
    "display_name": "GitHub",
    "verification_url": "https://idp.example/github",
    "auth_id": "sess-github",
}
_STORED_RICH = {
    "name": "rich",
    "description": "Rich through GitHub.",
    "inputSchema": {"type": "object"},
}


def _echo(call_id: str) -> dict[str, Any]:
    return {"name": "kit_echo", "args": {"value": "issue"}, "id": call_id}


def _kit_agent(
    monkeypatch: pytest.MonkeyPatch,
    server: Any,
    probe: Callable[..., object],
    calls: list[dict[str, Any]],
) -> Any:
    """An agent over the loopback kit, run by a person who can connect, making ``calls``."""
    monkeypatch.setattr(mcp_load, "request_agent_auth_json", probe)
    context = AgentAuthContext(
        base_url=server.url.removesuffix(KIT_PATH),
        principal_id="01999999-9999-7999-8999-999999999999",
        api_key="workspace-key",
    )
    person = gate_mod._Caller(
        context=context, identity={"user": {"kind": "person", "id": context.principal_id}}
    )
    monkeypatch.setattr(gate_mod, "_auth_context", lambda _runtime: person)
    kit = {"transport": "http", "url": server.url, "include_tools": ["echo", "rich"]}
    gate = gate_mod.create_credential_gate_middleware(
        mcp_load.mcp_credential_consumers([define_mcp(servers={"kit": kit})])
    )
    assert gate is not None
    return create_agent(
        _ParallelCalls(calls=calls), middleware=[gate], checkpointer=InMemorySaver()
    )
