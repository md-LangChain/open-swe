"""A channel's ``auto_post``, and its deprecated ``reply``."""

from __future__ import annotations

from typing import Any

import pytest

from managed_deepagents import SlackChannelAddress, channels
from managed_deepagents._channels.http import http_channel


async def _verify(_request: object) -> bool:
    return True


async def _parse(_request: object) -> dict[str, str]:
    return {"type": "ignore"}


async def _post(_message: object) -> dict[str, str]:
    return {"id": "1"}


def _http(**options: Any) -> Any:
    return http_channel(provider="orders", verify=_verify, parse=_parse, post=_post, **options)


_MAKERS = [
    pytest.param(_http, TypeError, id="http"),
    pytest.param(channels.linear, TypeError, id="linear"),
    pytest.param(
        lambda **options: channels.slack(name="Support Bot", **options), ValueError, id="slack"
    ),
]


@pytest.mark.parametrize(("make", "_error"), _MAKERS)
@pytest.mark.parametrize(("auto_post", "reply"), [(None, "auto"), (True, "auto"), (False, "none")])
def test_auto_post_is_the_reply_bindings_and_deploy_read(
    make: Any, _error: type[Exception], auto_post: bool | None, reply: str
) -> None:
    channel = make() if auto_post is None else make(auto_post=auto_post)
    assert channel.reply == reply
    assert channel.requirements("ch")["autoReply"] is (reply == "auto")


@pytest.mark.parametrize(("make", "_error"), _MAKERS)
@pytest.mark.parametrize(("reply", "auto_post"), [("auto", True), ("none", False)])
def test_the_deprecated_reply_maps_to_auto_post(
    make: Any, _error: type[Exception], reply: str, auto_post: bool
) -> None:
    with pytest.warns(FutureWarning, match=r"reply is deprecated and will be removed in 0\.12"):
        channel = make(reply=reply)
    assert channel.reply == reply
    assert channel.requirements("ch")["autoReply"] is auto_post


@pytest.mark.parametrize(("make", "error"), _MAKERS)
def test_auto_post_and_reply_are_not_both_taken(make: Any, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"^channel takes auto_post or reply, not both$"):
        make(auto_post=False, reply="none")


@pytest.mark.parametrize(("make", "error"), _MAKERS)
@pytest.mark.parametrize("auto_post", ["none", SlackChannelAddress(conversation_id="C1")])
def test_a_channel_takes_no_auto_post_target_yet(
    make: Any, error: type[Exception], auto_post: object
) -> None:
    with pytest.raises(error, match=r"^channel auto_post must be true or false$"):
        make(auto_post=auto_post)
