"""A post that starts a new Trigger thread, and the run it starts there."""

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from managed_deepagents import _managed_thread, _thread_handoff
from managed_deepagents._channels import runtime as channel_runtime
from managed_deepagents._channels.trigger import conversation
from managed_deepagents._channels.types import GitHubChannelAddress, SlackChannelAddress

SOURCE = "slack:v1:A1:T1:C0SOURCE:1789682150.723429"
NEW = "slack:v1:A1:T1:C0SOURCE:1789700000.000100"
ORIGIN = {
    "name": "slack",
    "provider": "slack",
    "source_thread_key": SOURCE,
    "delivery_id": "delivery",
    "transport": "trigger_server",
    "target": {
        "channel_id": "managed-channel",
        "source_thread_key": SOURCE,
        "address": {"conversation_id": "C0SOURCE", "thread_id": "1789682150.723429"},
    },
}
MESSAGE = {"type": "content", "content": "Breakout"}


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    recorded = SimpleNamespace(posts=[], runs=[])

    class Client:
        async def post_action(self, channel_id: str, body: dict[str, object]) -> dict[str, object]:
            recorded.posts.append((channel_id, body))
            return {
                "id": "1789700000.000100",
                "thread": {
                    "channel_id": "managed-channel",
                    "source_thread_key": NEW,
                    "address": {"conversation_id": "C0SOURCE", "thread_id": "1789700000.000100"},
                },
            }

    async def start(**run: object) -> dict[str, str]:
        recorded.runs.append(run)
        return {"thread_id": "t", "run_id": "r"}

    config = {
        "configurable": {
            "assistant_id": "agent",
            "langgraph_auth_user": {"mda_agent_auth_principal_id": "principal"},
        }
    }
    monkeypatch.setattr(conversation, "start_ingress_agent", start)
    monkeypatch.setattr(conversation, "get_config", lambda: config)
    recorded.client = Client()
    return recorded


def start(calls: SimpleNamespace, run: object) -> dict[str, object]:
    return asyncio.run(
        conversation.start_trigger_conversation(calls.client, ORIGIN, MESSAGE, run)  # type: ignore[arg-type]
    )


def test_posts_a_followed_message_and_starts_the_run_in_its_thread(
    calls: SimpleNamespace,
) -> None:
    posted = start(calls, {"messages": [HumanMessage("Continue here.")]})

    [(channel_id, body)] = calls.posts
    assert channel_id == "managed-channel"
    assert body == {
        "type": "post",
        "action_id": body["action_id"],
        "address": {"conversation_id": "C0SOURCE"},
        "follow_thread": True,
        "message": {"text": "Breakout"},
    }
    thread_id = str(uuid.uuid5(uuid.NAMESPACE_URL, NEW))
    [run] = calls.runs
    assert run["thread_id"] == thread_id
    assert run["assistant_id"] == "agent"
    assert run["user_id"] == "principal"
    assert run["source_thread_key"] == NEW
    assert [(m["role"], m["content"]) for m in run["messages"]] == [("human", "Continue here.")]
    assert run["binding"]["source_thread_key"] == NEW
    assert run["binding"]["target"]["source_thread_key"] == NEW
    assert posted == {
        "id": "1789700000.000100",
        "thread_id": thread_id,
        "url": "https://slack.com/archives/C0SOURCE/p1789700000000100",
    }


def test_starts_no_run_without_run_input(calls: SimpleNamespace) -> None:
    posted = start(calls, None)

    assert len(calls.posts) == 1
    assert calls.runs == []
    assert posted["thread_id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, NEW))


def test_checks_the_run_input_before_it_posts(calls: SimpleNamespace) -> None:
    with pytest.raises(TypeError, match="run input must not be empty"):
        start(calls, {})
    assert calls.posts == []


def test_posts_a_new_thread_only_on_a_channel_that_can_start_one() -> None:
    posts: list[object] = []
    starts: list[object] = []

    class Transport:
        async def post(self, **kwargs: object) -> dict[str, str]:
            posts.append(kwargs)
            return {"id": "1"}

    async def start_thread(message: object, run: object, **options: object) -> dict[str, str]:
        starts.append((message, run, *options.values()))
        return {"id": "1", "thread_id": "t"}

    def channel(**options: object) -> channel_runtime.RuntimeChannel:
        return channel_runtime.create_runtime_channel(
            name="slack", provider="slack", event=None, target={}, transport=Transport(), **options
        )

    with pytest.raises(ValueError, match="cannot start a new thread"):
        asyncio.run(channel().post(MESSAGE, new_thread=True))  # type: ignore[misc]
    with pytest.raises(ValueError, match="only with new_thread=True"):
        asyncio.run(channel().post(MESSAGE, run="Go."))  # type: ignore[misc]
    posted = asyncio.run(
        channel(start_thread=start_thread).post(MESSAGE, new_thread=True, run="Go.")  # type: ignore[misc]
    )
    assert posted == {"id": "1", "thread_id": "t"}
    assert starts == [(MESSAGE, "Go.")]
    assert posts == []
    with pytest.raises(ValueError, match="hands off the thread only with new_thread=True"):
        asyncio.run(channel().post(MESSAGE, hand_off=True))  # type: ignore[misc]
    with pytest.raises(ValueError, match="hands off the thread starts no run"):
        asyncio.run(
            channel(start_thread=start_thread).post(  # type: ignore[misc]
                MESSAGE, new_thread=True, hand_off=True, run="Go."
            )
        )
    asyncio.run(channel(start_thread=start_thread).post(MESSAGE, new_thread=True, hand_off=True))  # type: ignore[misc]
    assert starts[-1] == (MESSAGE, None, True)


RUN_THREAD = "22222222-2222-4222-8222-222222222222"
CONVERSATION_RUN = {
    "identity": "alice",
    "permissions": [],
    "mda_user_id": "alice",
    "mda_agent_auth_principal_id": "principal",
    "mda_source_provider": "slack",
    "mda_source_thread_id": SOURCE,
}


def test_hands_the_runs_own_thread_to_the_new_threads_conversation(
    calls: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    handed: list[tuple[object, object]] = []

    async def hand_off(handoff: object, metadata: object) -> None:
        handed.append((handoff, metadata))

    config = {
        "configurable": {
            "thread_id": RUN_THREAD,
            "langgraph_auth_user": {**CONVERSATION_RUN, "is_authenticated": True},
        },
        "metadata": {},
    }
    monkeypatch.setattr(conversation, "get_config", lambda: config)
    monkeypatch.setattr(_managed_thread, "get_config", lambda: config)
    monkeypatch.setattr(_thread_handoff, "hand_off_scheduled_thread", hand_off)

    run = _managed_thread.build_run_thread(
        thread_id=RUN_THREAD,
        live={**ORIGIN, "event": {"type": "message", "messages": []}},  # type: ignore[typeddict-item]
        metadata={},
        configurable=config["configurable"],
    )
    token = _managed_thread._current_thread.set(run)
    try:
        posted = asyncio.run(
            conversation.start_trigger_conversation(  # type: ignore[arg-type]
                calls.client, ORIGIN, MESSAGE, None, hand_off=True
            )
        )
    finally:
        _managed_thread._current_thread.reset(token)

    # The rest of the run answers, and waits on decisions, in the new thread.
    moved = run.moved()
    assert moved.origin is not None
    assert moved.origin["source_thread_key"] == NEW
    assert moved.origin["target"]["source_thread_key"] == NEW  # type: ignore[index]
    assert "event" not in moved.origin
    assert moved.thread.id == RUN_THREAD
    assert moved.thread.origin is not None
    assert moved.thread.origin.channel.address is not None
    # The new thread's first message, then a note in the old thread with its link.
    [(_, first), (channel_id, note)] = calls.posts
    assert first["follow_thread"] is True
    assert channel_id == "managed-channel"
    assert note["address"] == {"conversation_id": "C0SOURCE", "thread_id": "1789682150.723429"}
    assert note["source_thread_key"] == SOURCE
    assert note["message"] == {
        "text": "This conversation moved to "
        "[a new thread](https://slack.com/archives/C0SOURCE/p1789700000000100)."
    }
    assert calls.runs == []
    [(handoff, metadata)] = handed
    # The source conversation owns the thread and hands it to the new one.
    assert handoff == {
        "thread": RUN_THREAD,
        "execution": CONVERSATION_RUN,
        "conversation": {"provider": "slack", "source_thread_key": NEW},
    }
    assert metadata["ls_mda_conversation"] == NEW  # type: ignore[index]
    assert posted["thread_id"] == RUN_THREAD


def test_a_hand_off_stands_when_the_old_thread_cannot_be_told(
    calls: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hand_off(handoff: object, metadata: object) -> None:
        return None

    config = {
        "configurable": {
            "thread_id": RUN_THREAD,
            "langgraph_auth_user": {**CONVERSATION_RUN, "is_authenticated": True},
        },
        "metadata": {},
    }
    monkeypatch.setattr(conversation, "get_config", lambda: config)
    monkeypatch.setattr(_managed_thread, "get_config", lambda: config)
    monkeypatch.setattr(_thread_handoff, "hand_off_scheduled_thread", hand_off)
    first_post = calls.client.post_action

    async def note_fails(channel_id: str, body: dict[str, object]) -> dict[str, object]:
        if body.get("follow_thread"):
            return await first_post(channel_id, body)
        raise RuntimeError("Slack is down")

    calls.client.post_action = note_fails
    run = _managed_thread.build_run_thread(
        thread_id=RUN_THREAD,
        live={**ORIGIN, "event": {"type": "message", "messages": []}},  # type: ignore[typeddict-item]
        metadata={},
        configurable=config["configurable"],
    )
    token = _managed_thread._current_thread.set(run)
    try:
        posted = asyncio.run(
            conversation.start_trigger_conversation(  # type: ignore[arg-type]
                calls.client, ORIGIN, MESSAGE, None, hand_off=True
            )
        )
    finally:
        _managed_thread._current_thread.reset(token)

    assert posted["thread_id"] == RUN_THREAD
    assert run.moved().origin["source_thread_key"] == NEW  # type: ignore[index]


def test_hands_off_only_a_channel_conversations_run_before_it_posts(
    calls: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        conversation, "get_config", lambda: {"configurable": {"thread_id": RUN_THREAD}}
    )

    with pytest.raises(RuntimeError, match="only a channel conversation's run"):
        asyncio.run(
            conversation.start_trigger_conversation(
                calls.client, ORIGIN, MESSAGE, None, hand_off=True
            )  # type: ignore[arg-type]
        )
    assert calls.posts == []


def test_starts_the_new_thread_in_another_conversation_of_the_channel(
    calls: SimpleNamespace,
) -> None:
    asyncio.run(
        conversation.start_trigger_conversation(  # type: ignore[arg-type]
            calls.client, ORIGIN, MESSAGE, None, to=SlackChannelAddress(conversation_id="C0OTHER")
        )
    )

    [(channel_id, body)] = calls.posts
    assert channel_id == "managed-channel"
    assert body["address"] == {"conversation_id": "C0OTHER"}


@pytest.mark.parametrize(
    ("to", "error"),
    [
        (SlackChannelAddress(conversation_id="C0OTHER", channel="orders"), "this channel's"),
        (GitHubChannelAddress(repository="a/b", number=1), "this channel's"),
        (SlackChannelAddress(conversation_id="C0OTHER", thread_ts="1.2"), "names no thread"),
        (SlackChannelAddress(conversation_id="general"), "looks like"),
    ],
)
def test_sends_a_new_thread_only_to_this_channels_conversations_before_it_posts(
    calls: SimpleNamespace, to: object, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        asyncio.run(
            conversation.start_trigger_conversation(calls.client, ORIGIN, MESSAGE, None, to=to)  # type: ignore[arg-type]
        )
    assert calls.posts == []


def test_sends_a_post_to_another_conversation_only_on_a_new_thread() -> None:
    starts: list[object] = []

    class Transport:
        async def post(self, **kwargs: object) -> dict[str, str]:
            return {"id": "1"}

    async def start_thread(message: object, run: object, **options: object) -> dict[str, str]:
        starts.append((message, run, options))
        return {"id": "1", "thread_id": "t"}

    channel = channel_runtime.create_runtime_channel(
        name="slack",
        provider="slack",
        event=None,
        target={},
        transport=Transport(),  # type: ignore[arg-type]
        start_thread=start_thread,
    )
    to = SlackChannelAddress(conversation_id="C0OTHER")

    asyncio.run(channel.post(MESSAGE, new_thread=True, hand_off=True, to=to))  # type: ignore[misc]
    assert starts == [(MESSAGE, None, {"hand_off": True, "to": to})]
    with pytest.raises(ValueError, match="another conversation only with new_thread=True"):
        asyncio.run(channel.post(MESSAGE, to=to))  # type: ignore[misc]
