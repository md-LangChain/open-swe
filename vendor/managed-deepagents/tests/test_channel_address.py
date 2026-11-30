"""A channel's typed address: the provider conversation it posts to."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from managed_deepagents import (
    GitHubChannelAddress,
    LinearChannelAddress,
    SlackChannelAddress,
)
from managed_deepagents._channels.address import channel_address
from managed_deepagents._channels.binding import runtime_channel
from managed_deepagents._channels.runtime import channel_info
from managed_deepagents._thread_record import (
    next_thread_record,
    parse_thread_record,
    target_from_origin,
    thread_record_metadata,
)

KEY = "slack:v1:A1:T1:C1:171.1"


def _slack(address: dict[str, Any]) -> Any:
    return {
        "name": "slack",
        "provider": "slack",
        "source_thread_key": KEY,
        "delivery_id": "delivery-1",
        "transport": "trigger_server",
        "target": {
            "channel_id": "install-1",
            "address": {"team_id": "T1", **address},
            "source_thread_key": KEY,
        },
    }


def _direct(provider: str, target: object) -> Any:
    return {
        "name": provider,
        "provider": provider,
        "source_thread_key": f"{provider}:1",
        "delivery_id": "delivery-1",
        "transport": "direct",
        "target": target,
    }


def test_a_slack_address_names_the_conversation_and_thread_without_the_trigger_route() -> None:
    target = channel_address(_slack({"conversation_id": "C1", "thread_id": "171.1"}))
    assert target == SlackChannelAddress(conversation_id="C1", thread_ts="171.1")
    assert target is not None
    assert target.provider == "slack"


def test_a_null_thread_or_linear_id_reads_as_absent_as_in_npm() -> None:
    assert channel_address(
        _slack({"conversation_id": "C1", "thread_id": None})
    ) == SlackChannelAddress(conversation_id="C1")
    assert channel_address(
        _direct("linear", {"organizationId": "org-1", "issueId": "issue-1", "sessionId": None})
    ) == LinearChannelAddress(organization_id="org-1", issue_id="issue-1")


def test_a_schedule_that_starts_a_new_thread_has_no_thread() -> None:
    new_thread = {"type": "schedule", "new_thread": True}
    thread = _slack({"conversation_id": "C1", "thread_id": "171.1"})
    assert channel_address(thread, new_thread) == SlackChannelAddress(conversation_id="C1")
    assert channel_address(thread, {"type": "schedule", "new_thread": False}) == (
        SlackChannelAddress(conversation_id="C1", thread_ts="171.1")
    )
    linear = _direct(
        "linear",
        {
            "organizationId": "org-1",
            "issueId": "issue-1",
            "commentId": "comment-1",
            "sessionId": "s-1",
        },
    )
    assert channel_address(linear, new_thread) == LinearChannelAddress(
        organization_id="org-1", issue_id="issue-1"
    )


def test_github_and_linear_addresses_name_the_issue() -> None:
    assert channel_address(
        _direct("github", {"repository": "acme/app", "number": 7})
    ) == GitHubChannelAddress(repository="acme/app", number=7)
    assert channel_address(
        _direct(
            "linear",
            {
                "organizationId": "org-1",
                "issueId": "issue-1",
                "identifier": "ENG-1",
                "commentId": "comment-1",
            },
        )
    ) == LinearChannelAddress(
        organization_id="org-1", issue_id="issue-1", identifier="ENG-1", comment_id="comment-1"
    )


@pytest.mark.parametrize(
    "binding",
    [
        _slack({"conversation_id": "c1"}),
        _slack({"conversation_id": "C1", "thread_id": " 171.1"}),
        {**_slack({}), "transport": "direct", "target": {"conversationId": "C1"}},
        _direct("github", {"repository": "app", "number": 7}),
        _direct("github", {"repository": "acme/app", "number": 0}),
        _direct("github", {"repository": "acme/app", "number": True}),
        _direct("linear", {"issueId": "issue-1"}),
        _direct("http", {"id": "x"}),
    ],
    ids=[
        "slack-conversation",
        "slack-thread-spaces",
        "slack-direct",
        "github-repository",
        "github-number",
        "github-bool",
        "linear-organization",
        "http",
    ],
)
def test_a_malformed_or_untyped_address_is_none(binding: Any) -> None:
    assert channel_address(binding) is None


def test_the_address_survives_the_thread_record() -> None:
    binding = _slack({"conversation_id": "C1", "thread_id": "171.1"})
    record = parse_thread_record(
        thread_record_metadata(next_thread_record(None, binding, "alice")), exact=True
    )
    assert record is not None
    assert record.origin is not None
    stored = {**binding, "target": target_from_origin(record.origin.channel)}
    assert channel_address(stored) == channel_address(binding)


def test_a_runtime_channel_carries_its_address() -> None:
    binding = _direct("github", {"repository": "acme/app", "number": 7})
    channel = runtime_channel(binding)
    assert channel.address == GitHubChannelAddress(repository="acme/app", number=7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        channel.address.number = 8  # type: ignore[misc]
    assert channel_info(name="support", provider="http", event=None).address is None
