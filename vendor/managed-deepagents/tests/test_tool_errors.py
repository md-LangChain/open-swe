"""Tool errors reach the model instead of ending the run."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.store.memory import InMemoryStore
from langgraph_sdk.runtime import ServerRuntime, _ExecutionRuntime
from langsmith.sandbox import SandboxOperationError
from pydantic import Field

from managed_deepagents import (
    DeepAgentDefinition,
    ManagedRunContext,
    RunEndingError,
    define_deep_agent,
    runtime,
)
from managed_deepagents._agent_auth import CredentialAuthorizationRequiredError
from managed_deepagents._channels.slack.files import SlackConnectionError


class _Model(BaseChatModel):
    tool_call: dict[str, Any] = Field(
        default_factory=lambda: {"id": "call", "name": "run", "args": {}}
    )
    reply: str = "done"

    @property
    def _llm_type(self) -> str:
        return "tool-errors-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Model:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        result = (
            AIMessage(content=self.reply)
            if isinstance(messages[-1], ToolMessage)
            else AIMessage(content="", tool_calls=[self.tool_call])
        )
        return ChatResult(generations=[ChatGeneration(message=result)])


def _run_agent(
    error: Exception, *, in_subagent: bool = False, middleware: list[Any] | None = None
) -> dict[str, Any]:
    @tool
    def run() -> str:
        """Run a command in the sandbox."""
        raise error

    def build(_runtime: ServerRuntime[ManagedRunContext]) -> DeepAgentDefinition:
        if not in_subagent:
            return define_deep_agent(
                name="tool-errors", model=_Model(), tools=[run], middleware=middleware or []
            )
        task = {"description": "go", "subagent_type": "worker"}
        return define_deep_agent(
            name="tool-errors",
            model=_Model(tool_call={"id": "task", "name": "task", "args": task}),
            subagents=[
                {
                    "name": "worker",
                    "description": "Runs commands.",
                    "system_prompt": "Run the command.",
                    "model": _Model(reply="recovered"),
                    "tools": [run],
                }
            ],
        )

    graph = asyncio.run(
        runtime.compile_managed_agent_async(
            build,
            report_telemetry=False,
            runtime=_ExecutionRuntime(
                access_context="threads.create_run", store=InMemoryStore(), context={}
            ),
        )
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))


def test_tool_error_reaches_the_model_and_the_run_continues() -> None:
    result = _run_agent(SandboxOperationError("stream ended before started"))

    error = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert "SandboxOperationError: stream ended before started" in error.content
    assert result["messages"][-1].content == "done"


def test_person_who_did_not_connect_still_ends_the_run() -> None:
    with pytest.raises(CredentialAuthorizationRequiredError):
        _run_agent(CredentialAuthorizationRequiredError(["notion"]))


def test_tool_error_in_a_sync_subagent_reaches_the_subagent_model() -> None:
    result = _run_agent(SandboxOperationError("stream ended before started"), in_subagent=True)

    task = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert task.content == "recovered"
    assert result["messages"][-1].content == "done"


class _SandboxGoneError(RunEndingError):
    pass


def test_run_ending_error_ends_the_run() -> None:
    with pytest.raises(_SandboxGoneError):
        _run_agent(_SandboxGoneError("sandbox stopped answering"))


def test_run_ending_error_in_a_sync_subagent_ends_the_run() -> None:
    with pytest.raises(_SandboxGoneError):
        _run_agent(_SandboxGoneError("sandbox stopped answering"), in_subagent=True)


def test_run_ending_error_raised_by_authored_middleware_ends_the_run() -> None:
    """The author's middleware decides: it returns the errors the model can act on and
    raises the ones that end the run, from the error it saw."""

    class _Decides(AgentMiddleware):
        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            try:
                return await handler(request)
            except SandboxOperationError as exc:
                raise _SandboxGoneError(str(exc)) from exc

    with pytest.raises(_SandboxGoneError) as raised:
        _run_agent(SandboxOperationError("connection refused"), middleware=[_Decides()])
    assert isinstance(raised.value.__cause__, SandboxOperationError)


def test_mdas_own_run_ending_errors_are_run_ending_errors() -> None:
    """One public test tells an author's middleware whether MDA ends the run on an error."""
    assert isinstance(CredentialAuthorizationRequiredError(["notion"]), RunEndingError)
    assert issubclass(SlackConnectionError, RunEndingError)
