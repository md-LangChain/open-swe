import json

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    convert_to_messages,
)

from managed_deepagents import GitHubChannelAddress, LinearChannelAddress, SlackChannelAddress
from managed_deepagents._channels.run_input import (
    InvalidRunInput,
    RunChannel,
    normalize_run_input,
    normalize_run_inputs,
    starts_on_conversation,
)


def _revived(value: object) -> list[object]:
    """What the Agent Server makes of the normalized messages' JSON."""
    normalized = normalize_run_input(value)
    assert normalized is not None
    return convert_to_messages(json.loads(json.dumps(normalized["messages"])))


def test_every_message_like_agent_invoke_takes_is_accepted() -> None:
    revived = _revived(
        {
            "messages": [
                "text",
                ("human", "tuple"),
                {"role": "user", "content": "role dict"},
                AIMessage(
                    content="", tool_calls=[{"name": "lookup", "args": {"q": 1}, "id": "c1"}]
                ),
                ToolMessage(content="found", tool_call_id="c1", name="lookup"),
            ]
        }
    )
    assert [message.type for message in revived] == ["human", "human", "human", "ai", "tool"]
    assert [message.content for message in revived] == ["text", "tuple", "role dict", "", "found"]
    assert revived[3].tool_calls == [
        {"name": "lookup", "args": {"q": 1}, "id": "c1", "type": "tool_call"}
    ]
    assert revived[4].tool_call_id == "c1"


def test_content_blocks_are_kept() -> None:
    blocks = [
        {"type": "text", "text": "describe"},
        {"type": "image", "mime_type": "image/png", "base64": "AA=="},
    ]
    [revived] = _revived(HumanMessage(content=blocks))
    assert revived.content == blocks


def _run(**options: object) -> list[dict[str, object]]:
    """A list of one run with options, as a handler sets them."""
    return [{"input": "prompt", **options}]


@pytest.mark.parametrize(
    "value",
    [
        {"messages": ["  "]},
        {"messages": [42]},
        {"messages": [RemoveMessage(id="m-1")]},
        _run(context={"channel": {}}),
        _run(context={"mda_channel": {}}),
        _run(configurable={}),
        _run(metadata=["x"]),
        # MDA and the Agent Server set these, in any case.
        _run(metadata={"mda_delivery_key": "d-1"}),
        _run(metadata={"MDA_x": 1}),
        _run(metadata={"langgraph_step": 1}),
        # LangSmith and the Agent Server set these, or group a thread's runs by them.
        *(
            _run(metadata={key: "x"})
            for key in (
                "thread_id",
                "session_id",
                "conversation_id",
                "run_id",
                "assistant_id",
                "graph_id",
                "user_id",
                "owner",
                "ls_provider",
                "Thread_ID",
            )
        ),
        _run(metadata={"a b": 1}),
        _run(metadata={"constructor": 1}),
        # A webhook is an http(s) URL without credentials.
        _run(webhook="ftp://backend.example/runs"),
        _run(webhook="https://user:pass@backend.example/runs"),
        _run(webhook="/runs"),
        _run(webhook=42),
        # The TypeScript runtime rejects the same ones.
        _run(webhook="https:backend.example"),
        _run(webhook="http://x:abc/"),
        _run(webhook="http://[::1/"),
        _run(webhook=" https://x/runs"),
    ],
)
def test_invalid_input_is_rejected(value: object) -> None:
    with pytest.raises(InvalidRunInput):
        normalize_run_input(value)


def test_run_metadata_comes_with_the_input() -> None:
    normalized = normalize_run_input(
        _run(context={"token": "t"}, metadata={"issue": "ENG-1", "user.id": "u"})
    )
    assert normalized is not None
    assert normalized.get("context") == {"token": "t"}
    assert normalized.get("metadata") == {"issue": "ENG-1", "user.id": "u"}


def test_a_run_webhook_comes_with_the_input() -> None:
    normalized = normalize_run_input(_run(webhook="https://backend.example/runs/done"))
    assert normalized is not None
    assert normalized.get("webhook") == "https://backend.example/runs/done"
    # Not normalized, so both runtimes pass the Agent Server the same URL.
    kept = normalize_run_input(_run(webhook="HTTPS://Backend.example:8443"))
    assert kept is not None
    assert kept.get("webhook") == "HTTPS://Backend.example:8443"


def test_none_run_options_are_not_set() -> None:
    assert normalize_run_input(_run(context=None, metadata=None, webhook=None)) == (
        normalize_run_input("prompt")
    )


def test_a_dict_returned_alone_is_state() -> None:
    normalized = normalize_run_input({"messages": ["hi"], "todos": []})
    assert normalized is not None
    assert [message["content"] for message in normalized["messages"]] == ["hi"]
    assert normalized["state"] == {"todos": []}
    # Even with keys a run has: only a run in a list has options.
    state = normalize_run_input({"input": "x", "context": {"a": 1}})
    assert state == {"messages": [], "state": {"input": "x", "context": {"a": 1}}}


def test_a_run_in_a_list_takes_state_as_its_input() -> None:
    normalized = normalize_run_input([{"input": {"messages": ["hi"], "todos": []}}])
    assert normalized is not None
    assert normalized["state"] == {"todos": []}


_NO_INPUT = 'each run in a list must be an object with input, such as { input: "..." }'


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        # A tuple inside a list is no run.
        ([("prompt", {})], _NO_INPUT),
        (("prompt", {}, {}), "run input must be (input, options)"),
        (("prompt", "options"), "run options must be a mapping"),
        (
            ("prompt", {"thread": {"mode": "ephemeral"}}),
            "unsupported run option thread; use context, metadata or webhook",
        ),
        (["prompt"], _NO_INPUT),
        ([{"messages": ["hi"]}], _NO_INPUT),
        ([{"input": None, "context": {}}], _NO_INPUT),
        ([{"input": "a"}, {"input": "b"}], "this channel starts at most one run"),
        # Each run is checked before the count.
        ([{"input": "a"}, "b"], _NO_INPUT),
        ("  ", "run input must not be blank"),
        (42, "run input must be a string, a message, or a mapping of state"),
        ([{"input": 42}], "run input must be a string, a message, or a mapping of state"),
        ({"messages": "hi"}, "run input messages must be a list"),
        ({"todos": {1}}, "run input state must be JSON"),
        ({}, "run input must not be empty"),
        ({"messages": ["  "]}, "a message must not be blank"),
        ({"messages": [42]}, "a message must be a string, a message, or JSON"),
        ({"messages": [RemoveMessage(id="m-1")]}, "unsupported message type remove"),
        (
            _run(configurable={}, tags=[]),
            "unsupported run option configurable, tags; use context, metadata or webhook",
        ),
        (_run(context=["x"]), "run context must be a JSON object"),
        (_run(context={"channel": {}}), "context.channel is reserved for managed ingress"),
        (
            _run(context={"mda_channel": {}}),
            "context.mda_channel is reserved for managed ingress",
        ),
        (_run(metadata=["x"]), "run metadata must be a JSON object"),
        (
            _run(metadata={"a b": 1}),
            (
                "run metadata key is not up to 64 letters, digits, _, . or -, "
                "starting with a letter: a b"
            ),
        ),
        (_run(metadata={"user_id": "u"}), "run metadata key is reserved: user_id"),
        (
            _run(metadata={"ls_repo_provider": "github"}),
            "run metadata key is reserved: ls_repo_provider",
        ),
        (
            _run(webhook="ftp://backend.example/runs"),
            "run webhook must be an http(s) URL, without credentials in it",
        ),
    ],
)
def test_a_refusal_says_why(value: object, reason: str) -> None:
    with pytest.raises(InvalidRunInput) as raised:
        normalize_run_input(value)
    assert raised.value.reason == reason
    assert str(raised.value) == reason
    # Raised as before, so callers that catch ``TypeError`` still do.
    assert isinstance(raised.value, TypeError)


@pytest.mark.parametrize(
    "options",
    [{"metadata": {"bad\nkey": 1}}, {"metadata": {"a" * 500: 1}}, {"bad\nkey": 1}],
)
def test_a_refusal_names_a_key_on_one_bounded_line(options: dict[str, object]) -> None:
    with pytest.raises(InvalidRunInput) as raised:
        normalize_run_input(_run(**options))
    assert "\n" not in raised.value.reason
    assert len(raised.value.reason) < 256


@pytest.mark.parametrize("value", [None, []])
def test_a_single_run_channel_starts_nothing_for_nothing(value: object) -> None:
    assert normalize_run_input(value) is None


_THREAD = "6F9619FF-8B86-D011-B42D-00C04FC964FF"
_CONVERSATION = "0A1B2C3D-4E5F-4A6B-8C7D-9E0F1A2B3C4D"
_ORIGIN = GitHubChannelAddress(repository="Owner/Repo", number=7)
_CHANNEL = RunChannel(
    name="mygithub", provider="github", conversation_thread_id=_CONVERSATION, origin=_ORIGIN
)
_BAD_THREAD = 'run thread must be {"mode": "ephemeral"} or {"mode": "persistent", "id": "<uuid>"}'
_ROUTING = "auto_post, context, conversation, metadata, multitask_strategy, thread, webhook"
_BAD_AUTO_POST = "run autoPost must be true, false, or an address on this channel for now"


@pytest.mark.parametrize("value", [None, []])
def test_nothing_or_an_empty_list_starts_no_run(value: object) -> None:
    assert normalize_run_inputs(value, _CHANNEL) == []


@pytest.mark.parametrize(
    "value", ["prompt", HumanMessage("prompt"), {"messages": ["prompt"]}, [{"input": "prompt"}]]
)
def test_a_single_result_starts_one_run_on_the_conversation(value: object) -> None:
    assert normalize_run_inputs(value, _CHANNEL) == [normalize_run_input("prompt")]


def test_a_list_starts_a_run_per_input_each_on_its_thread() -> None:
    runs = normalize_run_inputs(
        [
            {"input": "answer", "auto_post": False, "multitask_strategy": "interrupt"},
            {"input": "triage", "thread": {"mode": "ephemeral"}, "auto_post": True},
            {"input": "plan", "thread": {"mode": "persistent", "id": _THREAD}},
            {"input": "audit", "thread": {"mode": "ephemeral"}, "auto_post": False},
        ],
        _CHANNEL,
    )
    assert [run["messages"][0]["content"] for run in runs] == ["answer", "triage", "plan", "audit"]
    assert "thread" not in runs[0]
    assert runs[0].get("reply") == "none"
    assert runs[0].get("multitask_strategy") == "interrupt"
    assert runs[1].get("thread") == {"mode": "ephemeral"}
    # Off the conversation, auto_post posts the answer there.
    assert runs[1].get("deliver_to_conversation") is True
    assert "reply" not in runs[1]
    # One spelling per thread, so two events name the same thread.
    assert runs[2].get("thread") == {"mode": "persistent", "id": _THREAD.lower()}
    assert "deliver_to_conversation" not in runs[2]
    assert "deliver_to_conversation" not in runs[3]
    assert "reply" not in runs[3]


@pytest.mark.parametrize(
    ("auto_post", "reply"),
    [
        (False, "none"),
        (True, "auto"),
        # The conversation's own target is True.
        (_ORIGIN, "auto"),
        (GitHubChannelAddress(repository="owner/repo", number=7, channel="mygithub"), "auto"),
        (GitHubChannelAddress(repository="owner/repo", number=7, channel="github"), "auto"),
        (None, None),
    ],
)
def test_auto_post_on_the_conversation_is_its_reply(auto_post: object, reply: str | None) -> None:
    (run,) = normalize_run_inputs([{"input": "go", "auto_post": auto_post}], _CHANNEL)
    assert run.get("reply") == reply
    assert "deliver_to_conversation" not in run


@pytest.mark.parametrize("auto_post", [True, _ORIGIN])
def test_auto_post_on_a_chosen_thread_answers_on_the_conversation(auto_post: object) -> None:
    (run,) = normalize_run_inputs(
        [{"input": "go", "thread": {"mode": "ephemeral"}, "auto_post": auto_post}], _CHANNEL
    )
    assert run.get("deliver_to_conversation") is True
    assert "reply" not in run


def test_a_thread_without_a_mode_is_ephemeral_as_a_schedules_is() -> None:
    (run,) = normalize_run_inputs([{"input": "go", "thread": {}}], _CHANNEL)
    assert run.get("thread") == {"mode": "ephemeral"}


@pytest.mark.parametrize("thread_id", [_CONVERSATION, _CONVERSATION.lower()])
def test_a_persistent_thread_with_the_conversations_id_is_the_conversation(thread_id: str) -> None:
    (run,) = normalize_run_inputs(
        [{"input": "go", "thread": {"mode": "persistent", "id": thread_id}, "auto_post": False}],
        _CHANNEL,
    )
    assert "thread" not in run
    # Its auto_post is the conversation's reply, not a delivery to it.
    assert run.get("reply") == "none"
    assert "deliver_to_conversation" not in run


def test_a_persistent_thread_is_the_conversation_only_when_the_channel_names_it() -> None:
    channel = RunChannel(name="mygithub", provider="github")
    (run,) = normalize_run_inputs(
        [{"input": "go", "thread": {"mode": "persistent", "id": _CONVERSATION}}], channel
    )
    assert run.get("thread") == {"mode": "persistent", "id": _CONVERSATION.lower()}


def test_a_linear_target_names_its_origin_by_the_fields_it_gives() -> None:
    origin = LinearChannelAddress(
        organization_id="org", issue_id="issue", identifier="ENG-1", comment_id="c1"
    )
    channel = RunChannel(name="linear", provider="linear", origin=origin)
    for target in (
        origin,
        LinearChannelAddress(organization_id="org", issue_id="issue"),
        LinearChannelAddress(organization_id="org", issue_id="issue", comment_id="c1"),
    ):
        (run,) = normalize_run_inputs([{"input": "go", "auto_post": target}], channel)
        assert run.get("reply") == "auto"
    other = LinearChannelAddress(organization_id="org", issue_id="issue", comment_id="c2")
    with pytest.raises(InvalidRunInput, match="autoPost"):
        normalize_run_inputs([{"input": "go", "auto_post": other}], channel)


def test_a_slack_target_names_its_origin_by_its_conversation_and_thread() -> None:
    origin = SlackChannelAddress(conversation_id="C1", thread_ts="1.2")
    channel = RunChannel(name="slack", provider="slack", origin=origin)
    (run,) = normalize_run_inputs(
        [{"input": "go", "auto_post": SlackChannelAddress(conversation_id="C1", thread_ts="1.2")}],
        channel,
    )
    assert run.get("reply") == "auto"


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (
            [{"input": "a"}, {"input": "b"}],
            "at most one run may start on the event's conversation",
        ),
        # A run on the conversation's own thread is the conversation's run.
        (
            [{"input": "a"}, {"input": "b", "thread": {"mode": "persistent", "id": _CONVERSATION}}],
            "at most one run may start on the event's conversation",
        ),
        ([("a", {}), ("b", {"thread": {"mode": "ephemeral"}})], _NO_INPUT),
        ([{"input": "a"}, ("b", {})], _NO_INPUT),
        # The deprecated tuple takes only the options it took before.
        (
            ("a", {"thread": {"mode": "ephemeral"}}),
            "unsupported run option thread; use context, metadata or webhook",
        ),
        (["a", "b"], _NO_INPUT),
        ([["a"]], _NO_INPUT),
        ([{"messages": ["a"]}], _NO_INPUT),
        (
            [{"input": "a", "multitask_strategy": "queue"}],
            "run multitask_strategy must be enqueue, interrupt, rollback or reject",
        ),
        # ``auto_post`` replaced them.
        ([{"input": "a", "reply": "none"}], f"unsupported run option reply; use {_ROUTING}"),
        (
            [
                {
                    "input": "a",
                    "thread": {"mode": "ephemeral"},
                    "deliver_to": {"channel": "mygithub", "to": {"type": "current_thread"}},
                }
            ],
            f"unsupported run option deliver_to; use {_ROUTING}",
        ),
        *(
            ([{"input": "a", "thread": {"mode": "ephemeral"}, "auto_post": auto_post}], reason)
            for auto_post, reason in (
                ("auto", _BAD_AUTO_POST),
                (1, _BAD_AUTO_POST),
                ({"channel": "mygithub", "to": {"type": "current_thread"}}, _BAD_AUTO_POST),
                # Another issue: no GitHub run posts elsewhere yet.
                (GitHubChannelAddress(repository="owner/repo", number=8), _BAD_AUTO_POST),
                # Another channel, or another provider.
                (
                    GitHubChannelAddress(repository="owner/repo", number=7, channel="other"),
                    _BAD_AUTO_POST,
                ),
                (SlackChannelAddress(conversation_id="C1"), _BAD_AUTO_POST),
            )
        ),
        *(
            ([{"input": "a", "thread": thread}], _BAD_THREAD)
            for thread in (
                {"mode": "persistent", "id": "issue-42"},
                {"mode": "persistent"},
                {"mode": "ephemeral", "id": _THREAD},
                {"mode": "conversation"},
                "ephemeral",
            )
        ),
    ],
)
def test_a_list_refusal_says_why(value: object, reason: str) -> None:
    with pytest.raises(InvalidRunInput) as raised:
        normalize_run_inputs(value, _CHANNEL)
    assert raised.value.reason == reason


def test_a_target_is_refused_without_the_origin() -> None:
    channel = RunChannel(name="mygithub", provider="github")
    with pytest.raises(InvalidRunInput) as raised:
        normalize_run_inputs([{"input": "a", "auto_post": _ORIGIN}], channel)
    assert raised.value.reason == _BAD_AUTO_POST


@pytest.mark.parametrize(
    "option", ["thread", "auto_post", "multitask_strategy", "reply", "deliver_to"]
)
def test_a_channel_without_threads_refuses_their_options(option: str) -> None:
    # Slack's handler and runtime threads take one run, as before.
    with pytest.raises(InvalidRunInput) as raised:
        normalize_run_input([{"input": "prompt", option: "x"}])
    assert raised.value.reason == (
        f"unsupported run option {option}; use context, metadata or webhook"
    )


@pytest.mark.parametrize(
    ("result", "starts"),
    [
        (None, False),
        ([], False),
        ("prompt", True),
        (HumanMessage("prompt"), True),
        ({"messages": ["prompt"]}, True),
        ([{"input": "prompt", "metadata": {}}], True),
        ([{"input": "a", "thread": {"mode": "ephemeral"}}], False),
        ([{"input": "a", "thread": {"mode": "ephemeral"}}, {"input": "b"}], True),
        ([{"input": "a", "thread": {"mode": "persistent", "id": _THREAD}}], False),
        ([{"input": "a", "thread": {"mode": "persistent", "id": _CONVERSATION.lower()}}], True),
        # The deprecated tuple starts one there; input alone in a list is refused.
        (("prompt", {}), True),
        (["prompt"], False),
    ],
)
def test_a_result_starts_on_the_conversation_unless_every_run_has_another_thread(
    result: object, starts: bool
) -> None:
    assert starts_on_conversation(result, _CONVERSATION) is starts


def test_a_run_on_a_persistent_thread_is_elsewhere_without_the_conversations_id() -> None:
    result = [{"input": "a", "thread": {"mode": "persistent", "id": _CONVERSATION}}]
    assert starts_on_conversation(result) is False


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_the_deprecated_tuple_still_starts_one_run() -> None:
    expected = normalize_run_input([{"input": "prompt", "metadata": {"source": "x"}}])
    assert normalize_run_input(("prompt", {"metadata": {"source": "x"}})) == expected
    assert normalize_run_input(("prompt",)) == normalize_run_input("prompt")
    channel: RunChannel = {"name": "github", "provider": "github"}
    assert normalize_run_inputs(("prompt", {"metadata": {"source": "x"}}), channel) == [expected]
    assert starts_on_conversation(("prompt", {}))


def test_the_deprecated_tuple_warns() -> None:
    with pytest.warns(FutureWarning, match="removed in 0.12"):
        normalize_run_input(("prompt", {}))
