"""Slack handlers choose each run's thread, and Stop and buttons reach those runs.

A Slack handler may return a list of runs, as GitHub's, Linear's and HTTP's do:
at most one on the Slack thread's own conversation, the others on threads it
chooses. Every thread a channel's handlers choose is owned by one key, so Stop
and an answer from the Slack thread that started a run reach it there, and
never another Slack thread's run.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from managed_deepagents import SlackChannelAddress
from managed_deepagents._channels.trigger import channel as slack_channel_module
from managed_deepagents._channels.trigger import ingress
from managed_deepagents._channels.trigger.http import TriggerMessageDecision
from managed_deepagents._channels.trigger.ingress import (
    DELIVERS_METADATA,
    STARTED_FROM_METADATA,
    handler_threads_key,
)
from tests.test_channels_slack_endpoint import (
    SLACK_CONVERSATION_THREAD_ID,
    _slack_event,
    _slack_run_channel,
)
from tests.test_trigger_message_smoke import (
    _IDENTITY_PRINCIPAL_ID,
    _SOURCE_THREAD_KEY,
    _THREAD_ID,
    _envelope,
    _interrupt_resume_envelope,
    _Request,
    _resume_on_the_lead,
    _run_cancel_envelope,
    handle_trigger_channel_event_request,
)

_PERSISTENT = "0b7c4f9e-6c1f-4a43-9d0e-3c3a54a1c2b7"
_OWNER = handler_threads_key("team-chat")
_SUCCESS = {"status": "success", "values": {"messages": []}}
_WAITING = {
    "status": "interrupted",
    "values": {"__interrupt__": [{"id": "interrupt-1", "value": {"question": "ok?"}}]},
}


def _run(content: str, **options: object) -> dict[str, Any]:
    run: dict[str, Any] = {"messages": [{"role": "human", "content": content}], "state": {}}
    run.update(options)
    return run


class _Agent:
    """The Agent Server as the channel starts and observes runs on it."""

    def __init__(self, observed: dict[str, object] | None = None) -> None:
        self.started: list[dict[str, Any]] = []
        self.observed: list[dict[str, Any]] = []
        self.deleted: list[dict[str, Any]] = []
        self._observed = observed or _SUCCESS

    async def start(self, **kwargs: Any) -> dict[str, str]:
        self.started.append(kwargs)
        return {"thread_id": str(kwargs["thread_id"]), "run_id": f"run-{len(self.started)}"}

    async def observe(self, **kwargs: Any) -> dict[str, object]:
        self.observed.append(kwargs)
        return self._observed

    async def delete(self, **kwargs: Any) -> None:
        self.deleted.append(kwargs)


def _send(
    agent: _Agent,
    decision: TriggerMessageDecision,
    **kwargs: object,
) -> tuple[object, list[Callable[[], Awaitable[None]]]]:
    scheduled: list[Callable[[], Awaitable[None]]] = []
    client = kwargs.pop("trigger_client", None) or SimpleNamespace(
        post_runtime_event=AsyncMock(), post_action=AsyncMock()
    )

    async def decide(_event: object, _thread: object, _actor: object) -> TriggerMessageDecision:
        return decision

    response = asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            assistant_id="agent",
            raw_body=json.dumps(_envelope([{"type": "human", "content": "hi"}])).encode(),
            schedule=scheduled.append,
            start_agent=agent.start,
            observe_agent=agent.observe,
            delete_thread=agent.delete,
            decide_message=decide,
            trigger_client=client,
            **kwargs,
        )
    )
    return response, scheduled


def _drain(scheduled: list[Callable[[], Awaitable[None]]]) -> None:
    async def drain() -> None:
        while scheduled:
            await scheduled.pop(0)()

    asyncio.run(drain())


def _decide(handler: Callable[[], object]) -> TriggerMessageDecision:
    return asyncio.run(
        slack_channel_module._run_handler(_slack_event(), handler, _slack_run_channel())
    )


def test_a_handler_splits_its_runs_between_the_conversation_and_its_threads() -> None:
    def handler() -> object:
        return [
            {"input": "on the conversation", "multitask_strategy": "enqueue"},
            {
                "input": "on the channel's session",
                "thread": {"mode": "persistent", "id": _PERSISTENT},
            },
        ]

    decision = _decide(handler)

    assert decision.type == "input"
    assert decision.input is not None
    assert decision.input["multitask_strategy"] == "enqueue"
    assert [run["thread"] for run in decision.runs] == [{"mode": "persistent", "id": _PERSISTENT}]


def test_a_run_on_the_conversations_own_thread_is_the_conversations_run() -> None:
    def handler() -> object:
        return [
            {
                "input": "on the conversation",
                "thread": {"mode": "persistent", "id": SLACK_CONVERSATION_THREAD_ID.upper()},
            }
        ]

    decision = _decide(handler)

    assert decision.type == "input"
    assert decision.input is not None
    assert "thread" not in decision.input
    assert decision.runs == ()


def test_auto_post_sets_the_conversations_reply_and_a_threads_answer() -> None:
    def handler() -> object:
        return [
            {"input": "quiet", "auto_post": False},
            {
                "input": "answers here",
                "thread": {"mode": "persistent", "id": _PERSISTENT},
                "auto_post": True,
            },
            {"input": "posts nothing", "thread": {"mode": "ephemeral"}},
        ]

    decision = _decide(handler)

    assert decision.input is not None
    assert decision.input["reply"] == "none"
    delivers, silent = decision.runs
    assert delivers["deliver_to_conversation"] is True
    assert "deliver_to_conversation" not in silent


def test_auto_post_may_name_the_slack_thread_the_message_came_from() -> None:
    def handler() -> object:
        return [
            {
                "input": "summarize",
                "thread": {"mode": "ephemeral"},
                "auto_post": SlackChannelAddress(conversation_id="C1", thread_ts="171.1"),
            }
        ]

    [run] = _decide(handler).runs

    assert run["deliver_to_conversation"] is True


def test_auto_post_may_not_name_another_slack_thread(caplog: pytest.LogCaptureFixture) -> None:
    def handler() -> object:
        return [
            {
                "input": "summarize",
                "thread": {"mode": "ephemeral"},
                "auto_post": SlackChannelAddress(conversation_id="C1", thread_ts="999.1"),
            }
        ]

    with caplog.at_level(logging.ERROR):
        decision = _decide(handler)

    assert decision.type == "failed"
    assert "run autoPost must be true, false, or an address on this channel for now" in caplog.text


def test_a_handler_may_start_two_runs_on_the_conversation_no_more_than_on_http() -> None:
    def handler() -> object:
        return [
            {"input": "one"},
            {"input": "two", "thread": {"mode": "persistent", "id": SLACK_CONVERSATION_THREAD_ID}},
        ]

    assert _decide(handler).type == "failed"


def test_the_conversations_run_takes_its_own_multitask_strategy() -> None:
    agent = _Agent()
    decision = TriggerMessageDecision("input", _run("queued", multitask_strategy="enqueue"))

    response, _ = _send(agent, decision, multitask_strategy="interrupt")

    assert response.status_code == 202
    assert agent.started[0]["multitask_strategy"] == "enqueue"
    assert agent.started[0]["source_thread_key"] == _SOURCE_THREAD_KEY


def test_a_run_on_a_handlers_thread_is_stamped_with_the_slack_thread_it_came_from() -> None:
    agent = _Agent()
    run = _run(
        "on the channel's session",
        thread={"mode": "persistent", "id": _PERSISTENT},
        metadata={STARTED_FROM_METADATA: "forged", "team": "web"},
        multitask_strategy="enqueue",
    )

    response, scheduled = _send(agent, TriggerMessageDecision("input", None, (run,)))

    assert response.status_code == 202
    # Only the handler's thread starts a run: the conversation gets none.
    assert agent.started == []
    _drain(scheduled)
    [started] = agent.started
    assert started["thread_id"] == _PERSISTENT
    assert started["source_thread_key"] == _OWNER
    assert started["user_id"] == _IDENTITY_PRINCIPAL_ID
    assert started["multitask_strategy"] == "enqueue"
    # MDA's stamp goes over the handler's, which can't claim another Slack thread.
    assert started["metadata"] == {STARTED_FROM_METADATA: _SOURCE_THREAD_KEY, "team": "web"}
    assert started["binding"]["reply"] == "none"
    # Status and buttons still go to the Slack thread the message came from.
    assert started["binding"]["source_thread_key"] == _SOURCE_THREAD_KEY
    [observed] = agent.observed
    assert observed["source_thread_key"] == _OWNER
    # A persistent thread stays.
    assert agent.deleted == []


_BREAKOUT = SlackChannelAddress(conversation_id="C2", thread_ts="180.1")
_BREAKOUT_KEY = "slack:v1:A1:T1:C2:180.1"


def test_a_run_may_belong_to_another_slack_thread() -> None:
    def handler() -> object:
        return [
            {
                "input": "carry on there",
                "thread": {"mode": "persistent", "id": _PERSISTENT},
                "conversation": _BREAKOUT,
            }
        ]

    [run] = _decide(handler).runs

    assert run["conversation"] == {"conversation_id": "C2", "thread_id": "180.1"}


@pytest.mark.parametrize(
    "run",
    [
        # Only a run on a thread the handler chose; the conversation's run is the event's.
        {"input": "x", "conversation": _BREAKOUT},
        {
            "input": "x",
            "thread": {"mode": "persistent", "id": SLACK_CONVERSATION_THREAD_ID},
            "conversation": _BREAKOUT,
        },
        # A Slack thread: a conversation with its thread's root.
        {
            "input": "x",
            "thread": {"mode": "ephemeral"},
            "conversation": SlackChannelAddress(conversation_id="C2"),
        },
        {
            "input": "x",
            "thread": {"mode": "ephemeral"},
            "conversation": SlackChannelAddress(conversation_id="c2:x", thread_ts="180.1"),
        },
        {"input": "x", "thread": {"mode": "ephemeral"}, "conversation": "C2"},
    ],
    ids=["no-thread", "conversations-thread", "no-thread-ts", "bad-id", "not-a-target"],
)
def test_a_runs_conversation_must_be_a_slack_thread_on_a_chosen_thread(
    run: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR):
        decision = _decide(lambda: [run])

    assert decision.type == "failed"
    assert "run conversation must be a Slack thread on a thread the handler chose" in caplog.text


def test_a_run_that_belongs_to_another_slack_thread_reports_there_and_stops_from_there() -> None:
    agent = _Agent()
    client = SimpleNamespace(post_runtime_event=AsyncMock(), post_action=AsyncMock())
    run = _run(
        "carry on there",
        thread={"mode": "persistent", "id": _PERSISTENT},
        conversation={"conversation_id": "C2", "thread_id": "180.1"},
    )

    decision = TriggerMessageDecision("input", None, (run,))
    _, scheduled = _send(agent, decision, trigger_client=client)
    _drain(scheduled)

    [started] = agent.started
    # Stop in that Slack thread finds the run, and its answer and buttons go there.
    assert started["metadata"] == {STARTED_FROM_METADATA: _BREAKOUT_KEY}
    assert started["binding"]["source_thread_key"] == _BREAKOUT_KEY
    assert started["binding"]["target"]["address"] == {
        "conversation_id": "C2",
        "thread_id": "180.1",
    }
    # Its status shows there, and nothing in the Slack thread the message came from.
    reported = [call.args[1] for call in client.post_runtime_event.await_args_list]
    assert [event["type"] for event in reported] == ["run.started", "run.completed"]
    for event in reported:
        assert event["source_thread_key"] == _BREAKOUT_KEY
        assert event["address"] == {"conversation_id": "C2", "thread_id": "180.1"}
    # The message that asked still gets its reaction where it is.
    [reaction] = client.post_action.await_args_list
    assert reaction.args[1]["type"] == "react"
    assert reaction.args[1]["source_thread_key"] == _SOURCE_THREAD_KEY


def test_a_run_that_delivers_to_the_conversation_answers_the_slack_thread() -> None:
    agent = _Agent()
    run = _run(
        "summarize",
        thread={"mode": "ephemeral"},
        deliver_to_conversation=True,
    )

    _, scheduled = _send(agent, TriggerMessageDecision("input", None, (run,)))
    _drain(scheduled)

    [started] = agent.started
    assert started["binding"]["reply"] == "auto"
    assert started["metadata"][DELIVERS_METADATA] is True


@pytest.mark.parametrize(("observed", "deleted"), [(_SUCCESS, True), (_WAITING, False)])
def test_an_ephemeral_thread_is_deleted_once_its_run_ends_unless_it_waits(
    observed: dict[str, object], deleted: bool
) -> None:
    agent = _Agent(observed)
    run = _run("one-off", thread={"mode": "ephemeral"})

    _, scheduled = _send(agent, TriggerMessageDecision("input", None, (run,)))
    _drain(scheduled)

    [started] = agent.started
    assert started["thread_id"] not in (_THREAD_ID, _PERSISTENT)
    assert bool(agent.deleted) is deleted
    if deleted:
        assert agent.deleted == [
            {
                "thread_id": started["thread_id"],
                "source_provider": "slack",
                "source_thread_key": _OWNER,
                "user_id": _IDENTITY_PRINCIPAL_ID,
            }
        ]


def test_runs_on_both_start_beside_each_other() -> None:
    agent = _Agent()
    decision = TriggerMessageDecision(
        "input",
        _run("on the conversation"),
        (_run("on the session", thread={"mode": "persistent", "id": _PERSISTENT}),),
    )

    _, scheduled = _send(agent, decision)
    _drain(scheduled)

    assert sorted(started["thread_id"] for started in agent.started) == sorted(
        [_THREAD_ID, _PERSISTENT]
    )


def _stop(**kwargs: object) -> object:
    return asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            raw_body=json.dumps(_run_cancel_envelope()).encode(),
            cancel_runs=AsyncMock(return_value=1),
            trigger_client=SimpleNamespace(post_runtime_event=None, post_action=None),
            **kwargs,
        )
    )


async def _no_decision(*_args: object) -> None:
    return None


def test_stop_cancels_the_runs_this_slack_thread_started_on_handler_threads() -> None:
    cancel_handler_runs = AsyncMock(return_value=2)

    response = _stop(cancel_handler_runs=cancel_handler_runs, decide_message=_no_decision)

    assert response.status_code == 202
    cancel_handler_runs.assert_awaited_once_with(
        channel_name="team-chat",
        source_provider="slack",
        started_from=_SOURCE_THREAD_KEY,
        user_id=_IDENTITY_PRINCIPAL_ID,
    )


def test_stop_searches_no_handler_threads_on_a_channel_without_handlers() -> None:
    cancel_handler_runs = AsyncMock(return_value=0)

    assert _stop(cancel_handler_runs=cancel_handler_runs).status_code == 202
    cancel_handler_runs.assert_not_awaited()


def test_stop_still_cancels_the_conversation_when_handler_threads_cant_be_searched() -> None:
    cancel_handler_runs = AsyncMock(side_effect=RuntimeError("secret upstream detail"))

    response = _stop(cancel_handler_runs=cancel_handler_runs, decide_message=_no_decision)

    assert response.status_code == 202


def _answer(handler_target: object, parked: list[object]) -> dict[str, Any]:
    resumed: dict[str, Any] = {}

    async def resume(**kwargs: Any) -> dict[str, str]:
        resumed.update(kwargs)
        return {"thread_id": str(kwargs["thread_id"]), "run_id": "run-2"}

    response = asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            assistant_id="agent",
            raw_body=json.dumps(_interrupt_resume_envelope()).encode(),
            schedule=lambda _work: None,
            resume_agent=resume,
            resume_target=_resume_on_the_lead,
            thread_interrupts=AsyncMock(return_value=parked),
            handler_resume_target=AsyncMock(return_value=handler_target),
            decide_message=_no_decision,
            trigger_client=SimpleNamespace(post_runtime_event=None, post_action=None),
        )
    )
    assert response.status_code == 202
    return resumed


def test_an_answer_resumes_the_handler_thread_that_waits_on_it() -> None:
    stamped = {STARTED_FROM_METADATA: _SOURCE_THREAD_KEY, DELIVERS_METADATA: True}
    resumed = _answer(
        {
            "thread_id": _PERSISTENT,
            "assistant_id": "agent",
            "source_thread_key": _OWNER,
            "reply": "auto",
            "run_metadata": stamped,
        },
        parked=[],
    )

    assert resumed["thread_id"] == _PERSISTENT
    assert resumed["source_thread_key"] == _OWNER
    assert resumed["binding"]["reply"] == "auto"
    # The resumed run carries the keys Stop and the next answer look for.
    assert resumed["metadata"] == stamped


def test_an_answer_the_conversation_waits_on_resumes_the_conversation() -> None:
    resumed = _answer(
        {"thread_id": _PERSISTENT, "assistant_id": "agent", "source_thread_key": _OWNER},
        parked=[{"id": "interrupt-1", "value": {}}],
    )

    assert resumed["thread_id"] == _THREAD_ID
    assert resumed["source_thread_key"] == _SOURCE_THREAD_KEY
    assert "metadata" not in resumed


class _Client:
    """The Agent Server's threads and runs, as the channel-level owner sees them."""

    def __init__(self, threads: list[dict[str, Any]], runs: dict[str, list[dict[str, Any]]]):
        self.cancelled: list[tuple[str, str]] = []
        self.searched: list[dict[str, object]] = []
        self.threads = SimpleNamespace(search=self._search)
        self.runs = SimpleNamespace(list=self._list, cancel=self._cancel)
        self._threads = threads
        self._runs = runs

    async def _search(self, **kwargs: object) -> list[dict[str, Any]]:
        self.searched.append(kwargs)
        return [t for t in self._threads if t.get("status") == kwargs.get("status")]

    async def _list(self, thread_id: str, **_: object) -> list[dict[str, Any]]:
        return self._runs.get(thread_id, [])

    async def _cancel(self, thread_id: str, run_id: str, **_: object) -> None:
        self.cancelled.append((thread_id, run_id))


def _client(monkeypatch: pytest.MonkeyPatch, client: _Client) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []

    def create(source: dict[str, str]) -> _Client:
        sources.append(source)
        return client

    monkeypatch.setattr(ingress, "_create_trigger_ingress_loopback_client", create)
    return sources


def _from(source_thread_key: str, status: str, run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": status,
        "assistant_id": "agent",
        "metadata": {STARTED_FROM_METADATA: source_thread_key},
    }


def test_stop_cancels_only_runs_its_own_slack_thread_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _Client(
        [{"thread_id": _PERSISTENT, "status": "busy"}],
        {
            _PERSISTENT: [
                _from("slack:v1:A1:T1:C1:other", "running", "run-b"),
                _from(_SOURCE_THREAD_KEY, "pending", "run-a"),
                _from(_SOURCE_THREAD_KEY, "success", "run-old"),
            ]
        },
    )
    sources = _client(monkeypatch, client)

    cancelled = asyncio.run(
        ingress.cancel_handler_thread_runs(
            channel_name="team-chat",
            source_provider="slack",
            started_from=_SOURCE_THREAD_KEY,
            user_id=_IDENTITY_PRINCIPAL_ID,
        )
    )

    assert cancelled == 1
    assert client.cancelled == [(_PERSISTENT, "run-a")]
    assert sources == [
        {"provider": "slack", "thread_key": _OWNER, "user_id": _IDENTITY_PRINCIPAL_ID}
    ]


def test_an_answer_finds_only_a_thread_its_own_slack_thread_waits_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "5f0e6f84-2a43-4d0b-8a8c-0d3c6e0f3b11"
    parked = {"interrupts": {"task": [{"id": "interrupt-1", "value": {}}]}}
    client = _Client(
        [
            {"thread_id": other, "status": "interrupted", **parked},
            {"thread_id": _PERSISTENT, "status": "interrupted", **parked},
        ],
        {
            other: [_from("slack:v1:A1:T1:C1:other", "interrupted", "run-b")],
            _PERSISTENT: [
                {
                    **_from(_SOURCE_THREAD_KEY, "interrupted", "run-a"),
                    "metadata": {
                        STARTED_FROM_METADATA: _SOURCE_THREAD_KEY,
                        DELIVERS_METADATA: True,
                    },
                }
            ],
        },
    )
    _client(monkeypatch, client)

    def find(interrupt_ids: list[str]) -> object:
        return asyncio.run(
            ingress.handler_thread_resume_target(
                channel_name="team-chat",
                source_provider="slack",
                started_from=_SOURCE_THREAD_KEY,
                interrupt_ids=interrupt_ids,
                user_id=_IDENTITY_PRINCIPAL_ID,
            )
        )

    assert find(["interrupt-1"]) == {
        "thread_id": _PERSISTENT,
        "assistant_id": "agent",
        "source_thread_key": _OWNER,
        "reply": "auto",
        "run_metadata": {STARTED_FROM_METADATA: _SOURCE_THREAD_KEY, DELIVERS_METADATA: True},
    }
    assert find(["interrupt-2"]) is None
    assert find([]) is None


def test_the_owner_of_handler_threads_is_one_key_per_channel() -> None:
    assert handler_threads_key("team-chat") == 'mda:v1:["team-chat","handler-threads"]'
    assert handler_threads_key("team-chat") != handler_threads_key("other")


class _RefusedError(Exception):
    """The Agent Server refusing a run, as the ingress client raises it."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"refused with {status_code}")
        self.status_code = status_code


def _send_to_moved_thread(status_code: int, *, visible: bool) -> tuple[object, AsyncMock]:
    async def refused(**_kwargs: object) -> dict[str, str]:
        raise _RefusedError(status_code)

    async def thread_exists(**_kwargs: object) -> bool:
        return visible

    post_action = AsyncMock(return_value={"id": "reply-1"})
    response = asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            assistant_id="agent",
            raw_body=json.dumps(_envelope([{"type": "human", "content": "hi"}])).encode(),
            schedule=lambda work: None,
            start_agent=refused,
            thread_exists=thread_exists,
            trigger_client=SimpleNamespace(post_runtime_event=AsyncMock(), post_action=post_action),
        )
    )
    return response, post_action


@pytest.mark.parametrize("status_code", [404, 409])
def test_a_message_in_a_thread_that_moved_hears_so_and_starts_nothing(status_code: int) -> None:
    # The conversation handed its thread to a new Slack thread: its own thread
    # refuses the run, and this conversation can no longer see it.
    response, post_action = _send_to_moved_thread(status_code, visible=False)

    assert response.status_code == 202  # type: ignore[attr-defined]
    [(_channel_id, body)] = [call.args for call in post_action.await_args_list]
    assert body["message"] == {"text": "This conversation moved to a new thread."}


@pytest.mark.parametrize(("status_code", "visible"), [(409, True), (500, False)])
def test_any_other_refused_run_still_fails(status_code: int, visible: bool) -> None:
    response, post_action = _send_to_moved_thread(status_code, visible=visible)

    assert response.status_code == 500  # type: ignore[attr-defined]
    post_action.assert_not_awaited()


@pytest.mark.parametrize(("visible", "last"), [(False, "run.started"), (True, "run.failed")])
def test_a_run_whose_status_read_is_a_404_fails_only_while_its_thread_is_visible(
    visible: bool, last: str
) -> None:
    # A run that hands its thread on can no longer read its own status.
    async def start(**_kwargs: object) -> dict[str, str]:
        return {"thread_id": _THREAD_ID, "run_id": "run-1"}

    async def observe(**_kwargs: object) -> dict[str, object]:
        raise _RefusedError(404)

    async def thread_exists(**_kwargs: object) -> bool:
        return visible

    scheduled: list[Callable[[], Awaitable[None]]] = []
    post_runtime_event = AsyncMock()
    asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            assistant_id="agent",
            raw_body=json.dumps(_envelope([{"type": "human", "content": "hi"}])).encode(),
            schedule=scheduled.append,
            start_agent=start,
            observe_agent=observe,
            thread_exists=thread_exists,
            trigger_client=SimpleNamespace(
                post_runtime_event=post_runtime_event, post_action=AsyncMock()
            ),
        )
    )
    _drain(scheduled)

    assert post_runtime_event.await_args_list[-1].args[1]["type"] == last
