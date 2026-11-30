"""Unit tests for the ``schedules`` authoring API."""

from __future__ import annotations

import pytest

from managed_deepagents import (
    GitHubChannelAddress,
    ScheduleThreadConfig,
    SlackChannelAddress,
    ThreadConfig,
    define_schedule,
)
from managed_deepagents.schedules import ScheduleDefinition


class TestDefineSchedule:
    def test_returns_a_tagged_definition(self) -> None:
        schedule = define_schedule(
            cron="0 8 * * 1-5",
            timezone="UTC",
            prompt="Write the daily digest.",
            context={"team": "eng"},
        )

        assert isinstance(schedule, ScheduleDefinition)
        assert schedule.kind == "schedule"
        assert schedule.config["cron"] == "0 8 * * 1-5"
        assert schedule.config["prompt"] == "Write the daily digest."
        assert schedule.config["context"] == {"team": "eng"}
        with pytest.raises(ValueError, match="context"):
            define_schedule(cron="0 8 * * *", prompt="x", context=[])  # type: ignore[arg-type]

    def test_accepts_structured_input(self) -> None:
        schedule = define_schedule(
            cron="30 2 * * *",
            input={"messages": [{"role": "user", "content": "Sweep stale tickets."}]},
        )

        assert schedule.config["input"] == {
            "messages": [{"role": "user", "content": "Sweep stale tickets."}]
        }

    def test_rejects_non_five_field_cron(self) -> None:
        with pytest.raises(ValueError, match="5-field cron"):
            define_schedule(
                cron="0 8 * *",
                prompt="Digest",
            )

    def test_requires_exactly_one_of_prompt_or_input(self) -> None:
        with pytest.raises(ValueError, match="exactly one of `prompt` or `input`"):
            define_schedule(
                cron="0 8 * * *",
            )

        with pytest.raises(ValueError, match="exactly one of `prompt` or `input`"):
            define_schedule(
                cron="0 8 * * *",
                prompt="Digest",
                input={"text": "Digest"},
            )

    def test_persistent_thread_id_is_optional(self) -> None:
        schedule = define_schedule(
            cron="0 8 * * *",
            prompt="Digest",
            thread={"mode": "persistent"},
        )
        assert schedule.config["thread"] == {"mode": "persistent"}

    def test_rejects_blank_persistent_thread_id(self) -> None:
        with pytest.raises(ValueError, match=r"thread.*id"):
            define_schedule(
                cron="0 8 * * *",
                prompt="Digest",
                thread={"mode": "persistent", "id": " "},
            )

    def test_accepts_the_deprecated_slack_deliver_to_unchanged(self) -> None:
        deliver_to = {
            "channel": "slack",
            "to": {"type": "provider_conversation", "conversation_id": "C123"},
            "auto_post": True,
        }
        with pytest.warns(FutureWarning, match="deliver_to"):
            schedule = define_schedule(
                cron="0 9 * * 1",
                prompt="Say hello",
                deliver_to=deliver_to,  # type: ignore[arg-type]
            )
        assert schedule.config["deliver_to"] == deliver_to

    @pytest.mark.parametrize(
        ("target", "deliver_to"),
        [
            (
                SlackChannelAddress(conversation_id="C123"),
                {
                    "channel": "slack",
                    "to": {"type": "provider_conversation", "conversation_id": "C123"},
                },
            ),
            (
                SlackChannelAddress(conversation_id="C123", thread_ts="1.2", channel="team"),
                {
                    "channel": "team",
                    "to": {
                        "type": "provider_thread",
                        "conversation_id": "C123",
                        "thread_id": "1.2",
                    },
                },
            ),
        ],
    )
    def test_auto_post_is_stored_as_deliver_to(
        self, target: SlackChannelAddress, deliver_to: dict[str, object]
    ) -> None:
        # Deploy reads the stored deliver_to, so its shape stays.
        schedule = define_schedule(cron="0 9 * * 1", prompt="Say hello", auto_post=target)
        assert schedule.config["deliver_to"] == deliver_to

    def test_auto_post_false_posts_nowhere(self) -> None:
        schedule = define_schedule(cron="0 9 * * 1", prompt="Say hello", auto_post=False)
        assert "deliver_to" not in schedule.config

    @pytest.mark.parametrize(
        "auto_post",
        [
            True,
            GitHubChannelAddress(repository="owner/repo", number=1),
            SlackChannelAddress(conversation_id=" "),
            SlackChannelAddress(conversation_id="C1", thread_ts=""),
        ],
    )
    def test_auto_post_is_false_or_a_slack_target_for_now(self, auto_post: object) -> None:
        with pytest.raises(ValueError, match="auto_post") as raised:
            define_schedule(cron="0 9 * * 1", prompt="x", auto_post=auto_post)  # type: ignore[arg-type]
        assert str(raised.value) == (
            "define_schedule(...) requires `auto_post` to be False or a Slack address for now."
        )

    def test_auto_post_and_deliver_to_are_not_both_taken(self) -> None:
        with pytest.warns(FutureWarning), pytest.raises(ValueError, match="not both") as raised:
            define_schedule(
                cron="0 9 * * 1",
                prompt="x",
                auto_post=False,
                deliver_to={
                    "channel": "slack",
                    "to": {"type": "provider_conversation", "conversation_id": "C1"},
                },
            )
        assert str(raised.value) == (
            "define_schedule(...) takes `auto_post` or `deliver_to`, not both."
        )

    def test_schedule_thread_config_is_thread_config(self) -> None:
        assert ScheduleThreadConfig is ThreadConfig

    def test_rejects_deliver_to_current_thread(self) -> None:
        with pytest.warns(FutureWarning), pytest.raises(ValueError, match="current_thread"):
            define_schedule(
                cron="0 9 * * 1",
                prompt="Say hello",
                deliver_to={
                    "channel": "slack",
                    "to": {"type": "current_thread"},  # type: ignore[typeddict-item]
                },
            )


def test_a_schedule_file_names_its_slack_target_as_a_literal() -> None:
    schedule = define_schedule(
        cron="0 9 * * 1",
        prompt="Post the weekly summary.",
        auto_post={"provider": "slack", "conversation_id": "C1", "thread_ts": "1.2"},
    )

    assert schedule.config["deliver_to"] == {
        "channel": "slack",
        "to": {"type": "provider_thread", "conversation_id": "C1", "thread_id": "1.2"},
    }
    with pytest.raises(ValueError, match="False or a Slack address"):
        define_schedule(
            cron="0 9 * * 1",
            prompt="Post",
            auto_post={"provider": "github", "repository": "o/r", "number": 1},
        )
