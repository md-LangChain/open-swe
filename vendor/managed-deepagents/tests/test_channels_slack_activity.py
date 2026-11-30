"""Slack edits, deletions and reactions reach a channel that has a handler for them.

The channel asks Trigger Server for them (``forwardedEvents``) only when it has
an ``edit``, ``delete`` or ``reaction`` handler, and each starts only the run its
handler returns.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from managed_deepagents import SlackActivityEvent, SlackChannelEvent, channels
from managed_deepagents._channels.slack.events import (
    SLACK_FORWARDED_EVENTS,
    slack_activity_event,
)
from managed_deepagents._channels.trigger import http as trigger_http
from managed_deepagents._channels.trigger.http import (
    TriggerMessageBackground,
    TriggerMessageDecision,
)
from managed_deepagents._channels.trigger.types import parse_trigger_channel_event
from tests.test_trigger_message_smoke import (
    _CHANNEL_ID,
    _SOURCE_THREAD_KEY,
    _THREAD_ID,
    _Request,
    _signed_identity_context,
    handle_trigger_channel_event_request,
)

_ROOT = "171.1"


def _envelope(kind: dict[str, str], raw_event: dict[str, Any], text: str = "fixed") -> dict:
    return {
        "version": "1",
        "type": "provider_event",
        "provider": "slack",
        "event_id": "event-1",
        "delivery_id": "delivery-1",
        "created_at": "2026-10-30T12:00:00Z",
        "channel_id": _CHANNEL_ID,
        "source_thread_key": _SOURCE_THREAD_KEY,
        "address": {"conversation_id": "C1", "thread_id": _ROOT},
        "provider_event": kind,
        "raw_event": raw_event,
        "message": {"id": "171.2", "text": text},
        "identity_context": _signed_identity_context(),
    }


def _edit() -> dict:
    return _envelope(
        {"type": "message", "subtype": "message_changed"},
        {
            "type": "message",
            "subtype": "message_changed",
            "channel": "C1",
            "message": {"ts": "171.2", "user": "U1", "text": "fixed", "thread_ts": _ROOT},
        },
    )


def _reaction(kind: str = "reaction_added") -> dict:
    return _envelope(
        {"type": kind},
        {
            "type": kind,
            "user": "U2",
            "reaction": "thumbsup",
            "item_user": "UBOT",
            "item": {"type": "message", "channel": "C1", "ts": "171.2"},
        },
        text="Here is the fix",
    )


def _shortcut() -> dict:
    return _envelope(
        {"type": "message_action"},
        {
            "type": "message_action",
            "callback_id": "open_swe_explain",
            "user": {"id": "U3", "team_id": "T1"},
            "channel": {"id": "C1"},
            "message": {"ts": "171.2", "thread_ts": _ROOT, "text": "What does this do?"},
            "response_url": "https://hooks.slack.com/app/T1/1/abc",
        },
        text="What does this do?",
    )


@pytest.mark.parametrize(
    ("envelope", "field"),
    [(_reaction(), "reaction"), (_shortcut(), "callback_id")],
    ids=["reaction without its emoji", "shortcut without its callback_id"],
)
def test_an_activity_missing_what_its_key_reads_reaches_no_handler(
    envelope: dict, field: str
) -> None:
    del envelope["raw_event"][field]

    assert slack_activity_event(parse_trigger_channel_event(envelope)) is None


def test_a_provider_event_envelope_validates() -> None:
    assert parse_trigger_channel_event(_edit())["type"] == "provider_event"
    missing = _edit()
    del missing["raw_event"]
    with pytest.raises(ValidationError):
        parse_trigger_channel_event(missing)


@pytest.mark.parametrize(
    ("envelope", "key", "user_id", "reaction", "removed"),
    [
        (_edit(), "edit", "U1", None, False),
        (_reaction(), "reaction", "U2", "thumbsup", False),
        (_reaction("reaction_removed"), "reaction", "U2", "thumbsup", True),
        (_shortcut(), "shortcut", "U3", None, False),
    ],
)
def test_a_handler_reads_what_happened_to_the_message(
    envelope: dict, key: str, user_id: str, reaction: str | None, removed: bool
) -> None:
    event = slack_activity_event(parse_trigger_channel_event(envelope))

    assert isinstance(event, SlackActivityEvent)
    assert event.key == key
    assert event.user_id == user_id
    assert event.reaction == reaction
    assert event.removed is removed
    assert event.message_ts == "171.2"
    assert event.thread_ts == _ROOT
    assert event.channel_id == "C1"
    assert event.text == envelope["message"]["text"]
    assert event.action_id == ("open_swe_explain" if key == "shortcut" else None)


@pytest.mark.parametrize(
    ("on_event", "forwarded"),
    [
        ({"mention": lambda _e, _t: None}, None),
        ({"edit": lambda _e, _t: None}, ["message_changed"]),
        (
            {"reaction": lambda _e, _t: None, "delete": lambda _e, _t: None},
            ["message_deleted", "reaction_added", "reaction_removed"],
        ),
        ({"shortcut": lambda _e, _t: None}, ["message_action"]),
        # A key with no handler asks for nothing.
        ({"edit": None}, None),
    ],
)
def test_a_channel_asks_for_the_events_its_handlers_take(
    on_event: dict, forwarded: list[str] | None
) -> None:
    config = channels.slack(on_event=on_event).requirements("support")["providerConfig"]

    assert config.get("forwardedEvents") == forwarded


def _handle(envelope: dict, **kwargs: Any) -> tuple[object, AsyncMock]:
    start = AsyncMock(return_value={"thread_id": _THREAD_ID, "run_id": "run-1"})
    response = asyncio.run(
        handle_trigger_channel_event_request(
            _Request({"x-service-key": "present-for-prototype"}),
            source_provider="slack",
            assistant_id="agent",
            raw_body=json.dumps(envelope).encode(),
            schedule=lambda _work: None,
            start_agent=start,
            trigger_client=SimpleNamespace(post_runtime_event=None, post_action=None),
            **kwargs,
        )
    )
    return response, start


def test_a_provider_event_without_a_handler_starts_nothing() -> None:
    response, start = _handle(_edit())

    assert response.status_code == 202
    start.assert_not_awaited()


def test_a_provider_event_starts_the_run_its_handler_returns() -> None:
    messages = [{"role": "human", "content": "The issue's text was edited"}]

    async def decide(_event: object, _thread: object, _actor: object) -> TriggerMessageDecision:
        return TriggerMessageDecision("input", {"messages": messages, "state": {}})

    response, start = _handle(_edit(), decide_provider_event=decide)

    assert response.status_code == 202
    kwargs = start.await_args.kwargs
    assert kwargs["thread_id"] == _THREAD_ID
    assert kwargs["messages"] == messages
    assert kwargs["binding"]["event"] == {"type": "message", "messages": messages}
    assert kwargs["binding"]["raw_event"]["subtype"] == "message_changed"


def test_the_slack_channel_hands_an_edit_to_its_edit_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[SlackActivityEvent, object]] = []

    def on_edit(event: SlackActivityEvent, thread: object) -> str:
        seen.append((event, thread))
        return f"edited: {event.text}"

    captured: dict[str, object] = {}

    async def handle(_request: object, **options: object) -> object:
        captured.update(options)
        return object()

    monkeypatch.setattr(trigger_http, "handle_trigger_channel_event_request", handle)
    channel = channels.slack(on_event={"edit": on_edit})
    asyncio.run(channel.events({"name": "support", "request": object()}))
    decide = captured["decide_provider_event"]
    assert callable(decide)

    routed = asyncio.run(
        decide(
            parse_trigger_channel_event(_edit()),
            {"id": _THREAD_ID, "source_thread_key": _SOURCE_THREAD_KEY},
            None,
        )
    )
    # Every handler is asked once Trigger Server has its answer.
    assert isinstance(routed, TriggerMessageBackground)
    decision = asyncio.run(routed.decide())

    assert decision.type == "input"
    assert decision.input["messages"][0]["content"] == "edited: fixed"
    [(event, thread)] = seen
    assert event.key == "edit"
    assert thread.id == _THREAD_ID
    # A message handler never sees an edit, nor a channel without one.
    assert channels.slack(on_event={"mention": on_edit}).forwarded_events == ()


def test_the_slack_channel_hands_a_channels_own_change_to_its_channel_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[SlackChannelEvent] = []

    def on_channel(event: SlackChannelEvent, _thread: object) -> None:
        seen.append(event)

    captured: dict[str, object] = {}

    async def handle(_request: object, **options: object) -> object:
        captured.update(options)
        return object()

    monkeypatch.setattr(trigger_http, "handle_trigger_channel_event_request", handle)
    channel = channels.slack(on_event={"channel": on_channel})
    asyncio.run(channel.events({"name": "support", "request": object()}))
    decide = captured["decide_provider_event"]
    assert callable(decide)
    archived = {
        **_envelope({"type": "channel_archive"}, {"type": "channel_archive", "channel": "C1"}),
        # A channel's own change names no thread or message.
        "source_thread_key": "slack:v1:A1:T1:C1:channel",
        "address": {"conversation_id": "C1"},
    }
    del archived["message"]

    thread = {"id": _THREAD_ID, "source_thread_key": archived["source_thread_key"]}
    routed = asyncio.run(decide(parse_trigger_channel_event(archived), thread, None))
    # Every handler is asked once Trigger Server has its answer.
    assert isinstance(routed, TriggerMessageBackground)
    decision = asyncio.run(routed.decide())

    assert decision.type == "skipped"
    [event] = seen
    assert (event.key, event.type, event.channel_id, event.team_id) == (
        "channel",
        "channel_archive",
        "C1",
        "T1",
    )
    assert channel.forwarded_events == tuple(sorted(SLACK_FORWARDED_EVENTS["channel"]))
