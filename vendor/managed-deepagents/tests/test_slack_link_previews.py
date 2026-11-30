"""The previews Slack adds to pasted message links after a message is delivered."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from managed_deepagents._channels.messaging_registry import register_channel_messaging
from managed_deepagents._channels.slack import link_previews
from managed_deepagents._channels.slack.api import SlackApiError
from managed_deepagents._channels.slack.middleware import SlackFileTransferMiddleware
from managed_deepagents._channels.types import ChannelError
from managed_deepagents._connections import connections
from managed_deepagents._telemetry.otel import LogContext, enter_log_context, exit_log_context

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.conftest import CapturedLogs

SOURCE = "opaque-source-key"
DM_LINK = "https://acme.slack.com/archives/D3/p1776281321762831"
OTHER_LINK = "https://acme.slack.com/archives/D4/p1776281321762832"
PREVIEW = {
    "is_msg_unfurl": True,
    "from_url": DM_LINK,
    "author_name": "Robin",
    "text": "Expedited review requested",
}


async def no_wait(_: float) -> None:
    return None


async def token() -> str:
    return "secret"


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(calls=[], pages=[])

    async def fake_slack_api(
        bot: str, method: str, body: Mapping[str, object], **options: object
    ) -> Mapping[str, object]:
        assert bot == "secret"
        assert method == "conversations.replies"
        assert options == {"http_method": "GET"}
        state.calls.append(dict(body))
        page = state.pages[min(len(state.calls) - 1, len(state.pages) - 1)]
        if isinstance(page, Exception):
            raise page
        return {"ok": True, "messages": page}

    monkeypatch.setattr(link_previews, "slack_api", fake_slack_api)
    return state


def runtime(raw_event: object) -> SimpleNamespace:
    register_channel_messaging([SimpleNamespace(name="slack", kind="slack")])
    user = {"mda_user_id": "user-1", "mda_source_provider": "slack", "mda_source_thread_id": SOURCE}
    channel = {
        "name": "slack",
        "provider": "slack",
        "source_thread_key": SOURCE,
        "delivery_id": "delivery-1",
        "transport": "trigger_server",
        "target": {
            "channel_id": "managed-channel",
            "source_thread_key": SOURCE,
            "address": {"conversation_id": "C1", "thread_id": "4.0"},
        },
        "event": {"type": "message", "messages": []},
        "raw_event": raw_event,
    }
    return SimpleNamespace(
        backend=None, context={"mda_channel": channel}, server_info=SimpleNamespace(user=user)
    )


def warnings(captured: CapturedLogs, run: Callable[[], object]) -> list[tuple[str, object]]:
    """The warnings ``run`` logs, with their attributes."""
    token = enter_log_context(LogContext(trace_id="a" * 32))
    try:
        run()
    finally:
        exit_log_context(token)
    return [
        (record.body, record.attributes) for record in captured.records if record.severity == "WARN"
    ]


def wait_for(raw_event: object) -> list[Mapping[str, object]] | None:
    return asyncio.run(
        link_previews.await_link_previews(
            raw_event, token=token, channel="C1", thread_ts="4.0", wait=no_wait
        )
    )


def test_reads_channel_and_ts_from_slack_message_links() -> None:
    assert link_previews.slack_message_links(
        f"see <{DM_LINK}|this> and {OTHER_LINK}?thread_ts=1.2 and "
        "https://evil.example/archives/C1/p1776281321762831"
    ) == {"D3:1776281321.762831", "D4:1776281321.762832"}
    assert link_previews.slack_message_links(
        "https://acme.enterprise.slack.com/archives/G5/p1776281321762833"
    ) == {"G5:1776281321.762833"}


def test_takes_the_preview_slack_adds_to_a_pasted_link(replies: SimpleNamespace) -> None:
    replies.pages = [
        [{"ts": "4.0"}, {"ts": "5.0"}],
        [{"ts": "4.0"}, {"ts": "5.0", "attachments": [{"fallback": "unrelated"}, PREVIEW]}],
    ]
    assert wait_for({"ts": "5.0", "text": f"we removed these <{DM_LINK}|{DM_LINK}>"}) == [PREVIEW]
    assert (
        replies.calls
        == [
            {
                "channel": "C1",
                "ts": "4.0",
                "latest": "5.0",
                "oldest": "5.0",
                "inclusive": "true",
                "limit": 2,
            }
        ]
        * 2
    )


def test_keeps_the_previews_that_arrived_when_another_never_does(
    replies: SimpleNamespace,
) -> None:
    replies.pages = [[{"ts": "5.0", "attachments": [PREVIEW]}]]
    assert wait_for({"ts": "5.0", "text": f"{DM_LINK} {OTHER_LINK}"}) == [PREVIEW]
    assert len(replies.calls) == len(link_previews.LINK_PREVIEW_WAITS)


def test_keeps_the_previews_that_arrived_when_a_later_read_fails(
    replies: SimpleNamespace, captured_logs: CapturedLogs
) -> None:
    replies.pages = [
        [{"ts": "5.0", "attachments": [PREVIEW]}],
        ChannelError("channel_provider_rate_limited", "Slack conversations.replies rate limited"),
    ]
    added: list[object] = []
    logged = warnings(
        captured_logs,
        lambda: added.append(wait_for({"ts": "5.0", "text": f"{DM_LINK} {OTHER_LINK}"})),
    )
    assert added == [[PREVIEW]]
    assert logged == [
        (
            "slack link previews could not be read (ChannelError channel_provider_rate_limited)",
            {"previews_kept": 1, "channel_error_code": "channel_provider_rate_limited"},
        )
    ]


def test_does_not_wait_for_links_the_delivered_message_already_previews(
    replies: SimpleNamespace,
) -> None:
    assert wait_for({"ts": "5.0", "text": DM_LINK, "attachments": [PREVIEW]}) is None
    assert wait_for({"ts": "5.0", "text": "no links here"}) is None
    assert replies.calls == []


def test_the_middleware_adds_the_late_preview_to_the_run(
    replies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def get(slug: str, owner: object) -> str:
        return "secret"

    async def sleep(_: float) -> None:
        return None

    monkeypatch.setattr(connections, "get", get)
    monkeypatch.setattr(link_previews.asyncio, "sleep", sleep)
    replies.pages = [[{"ts": "5.0", "attachments": [PREVIEW]}]]
    run = runtime({"ts": "5.0", "text": f"we removed these {DM_LINK}"})

    result = asyncio.run(SlackFileTransferMiddleware().abefore_agent({}, run))

    assert result is not None
    [message] = result["messages"]
    assert message.id == "link-previews:delivery-1"
    assert "<slack_message_content>" in message.content
    assert "Robin\nExpedited review requested" in message.content


def test_goes_on_without_previews_when_slack_cant_be_read(
    replies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, captured_logs: CapturedLogs
) -> None:
    async def get(slug: str, owner: object) -> str:
        return "secret"

    monkeypatch.setattr(connections, "get", get)
    run = runtime({"ts": "5.0", "text": DM_LINK})
    results: list[object] = []

    def read_twice() -> None:
        for code in ("missing_scope", "unlisted_code"):
            replies.calls.clear()
            replies.pages = [SlackApiError("conversations.replies", code)]
            results.append(asyncio.run(link_previews.link_previews(run, no_wait)))

    logged = warnings(captured_logs, read_twice)
    assert results == [None, None]
    rejected = {"previews_kept": 0, "channel_error_code": "channel_provider_rejected"}
    assert logged == [
        (
            "slack link previews could not be read (SlackApiError missing_scope)",
            {**rejected, "provider_error": "missing_scope"},
        ),
        (
            "slack link previews could not be read (SlackApiError other)",
            {**rejected, "provider_error": "other"},
        ),
    ]
