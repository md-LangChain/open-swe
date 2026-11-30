"""Tool Gateway's questions reach the run's person as the connect and approval cards."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import ToolMessage
from mcp_types import ElicitRequestFormParams, ElicitRequestURLParams

from managed_deepagents._tool_gateway import cards as prompts

_GMAIL_URL = "https://accounts.google.com/o/oauth2/v2/auth?state=gmail"
_APPROVAL_KEY = "langsmith_tool_approval"
_CONNECTED = {
    "type": "credential_authorization_completed",
    "connected_slugs": ["langsmith-google"],
}
_NOT_CONNECTED = {"type": "credential_authorization_completed", "connected_slugs": []}


class _Request:
    def __init__(self) -> None:
        self.tool: object | None = None
        self.tool_call = {"name": "kit_gmail_send", "id": "call-1", "args": {}}
        self.runtime: dict[str, object] = {}
        self.state: dict[str, object] = {}


def _connect() -> Any:
    """A Tool Gateway connect prompt naming its connection and session in ``_meta``."""
    credential = {"slug": "langsmith-google", "display_name": "Gmail", "auth_id": "sess-gmail"}
    return ElicitRequestURLParams(
        mode="url",
        message="Connect Gmail to continue",
        url=_GMAIL_URL,
        elicitationId="sess-gmail",
        _meta={"com.langchain.langsmith/credential": credential},
    )


def _approval() -> Any:
    return ElicitRequestFormParams(
        mode="form",
        message="Approve gmail_send (Gmail)? Required by send-approval.",
        requestedSchema={"type": "object", "properties": {}},
    )


async def _ask(key: str, params: Any) -> str:
    """Tool Gateway's prompt as MDA's elicitation callback sees it inside a tool call.

    Returns the answer sent back, or "stopped" when the call stops unanswered so the
    person can be asked.
    """
    try:
        result = await prompts.answer_tool_gateway_prompt(
            params.message,
            None,
            params,
            # As the MCP client does: the prompt's _meta rides on the context.
            SimpleNamespace(request_id=key, meta=params.meta),
        )
    except prompts._AskPersonError:
        return "stopped"
    return result.action


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> tuple[list[object], list[object]]:
    """Cards shown, and the person's answers, in order."""
    asked: list[object] = []
    resumes: list[object] = []

    def interrupt(payload: object) -> object:
        asked.append(payload)
        return resumes.pop(0)

    monkeypatch.setattr(prompts, "interrupt", interrupt)
    monkeypatch.setattr(prompts, "connecting_caller", lambda _runtime: object())
    return asked, resumes


def _call(handler: Any) -> Any:
    middleware = prompts.create_mcp_prompts_middleware()
    return asyncio.run(middleware.awrap_tool_call(_Request(), handler))  # type: ignore[arg-type]


def test_a_tool_gateway_prompt_with_no_one_to_answer_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prompts, "connecting_caller", lambda _runtime: None)
    actions: list[str] = []

    async def handler(_request: object) -> str:
        actions.append(await _ask("langsmith_connect_gmail", _connect()))
        return "The user did not connect Gmail"

    # Tool Gateway answers a declined prompt with its own error.
    assert _call(handler) == "The user did not connect Gmail"
    assert actions == ["decline"]


def test_connect_then_approve_in_one_call(answers: tuple[list[object], list[object]]) -> None:
    """Each card is shown in the shape Studio and Slack render, and the call runs again
    after each answer. On resume the call runs from the start, so the connect card's
    answer is not mistaken for the approval."""
    asked, resumes = answers
    resumes.extend([_CONNECTED, _CONNECTED, {"decisions": [{"type": "approve"}]}])
    connected: list[bool] = []

    async def handler(_request: object) -> str:
        if not connected:
            connected.append(True)
            await _ask("langsmith_connect_gmail", _connect())
            return "not connected"
        if await _ask(_APPROVAL_KEY, _approval()) != "accept":
            return "not approved"
        return "sent"

    assert _call(handler) == "sent"
    connect, approve, _again = asked
    assert connect == {
        "type": "credential_authorization_required",
        "message": "Connect the following integrations to continue.",
        "credentials": [
            {
                "slug": "langsmith-google",
                "kind": "oauth2",
                "connect_url": _GMAIL_URL,
                "auth_id": "sess-gmail",
                "provider": "Gmail",
            }
        ],
    }
    assert approve == {
        "action_requests": [
            {
                "name": "kit_gmail_send",
                "args": {},
                "description": "Approve gmail_send (Gmail)? Required by send-approval.",
            }
        ],
        "review_configs": [
            {"action_name": "kit_gmail_send", "allowed_decisions": ["approve", "reject"]}
        ],
    }


@pytest.mark.parametrize(
    ("question", "answer", "error"),
    [
        pytest.param("connect", _NOT_CONNECTED, "Gmail is not connected", id="not-connected"),
        pytest.param("approve", {"decisions": [{"type": "reject"}]}, "declined", id="rejected"),
    ],
)
def test_a_person_saying_no_returns_a_tool_error(
    answers: tuple[list[object], list[object]], question: str, answer: object, error: str
) -> None:
    _asked, resumes = answers
    resumes.append(answer)

    async def handler(_request: object) -> str:
        if question == "connect":
            await _ask("langsmith_connect_gmail", _connect())
        else:
            await _ask(_APPROVAL_KEY, _approval())
        return "unreachable"

    result = _call(handler)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert error in str(result.content)


def test_a_tool_gateway_refusal_reaches_the_model(
    answers: tuple[list[object], list[object]],
) -> None:
    from managed_deepagents._mcp_problem import McpProblemError  # noqa: PLC0415

    async def handler(_request: object) -> str:
        raise RuntimeError("call failed") from McpProblemError("monthly limit reached", 429)

    result = _call(handler)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "monthly limit reached" in str(result.content)
