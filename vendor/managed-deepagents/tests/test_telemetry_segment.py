"""Segment track payload, configuration, and fan-out alongside PostHog."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping

from managed_deepagents._resilience import RetryPolicy
from managed_deepagents._telemetry import (
    FanoutTransport,
    SegmentTransport,
    TelemetryEvent,
    fanout_transport,
    resolve_segment_config,
    segment_transport,
)
from managed_deepagents._telemetry.transport.segment import DEFAULT_SEGMENT_HOST

EVENT: TelemetryEvent = {
    "event_id": "22222222-2222-4222-8222-222222222222",
    "event_type": "run_completed",
    "schema_version": "2026-09-15",
    "created_at": "1970-01-01T00:00:01.234Z",
    "distinct_id": "33333333-3333-4333-8333-333333333333",
}


class _CapturingPost:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_seconds: float
    ) -> None:
        self.calls.append((url, dict(headers), json.loads(body)))


NO_RETRY = RetryPolicy(
    max_attempts=1, base_delay_seconds=0, max_delay_seconds=0, retry_on=lambda _e: False
)


def _transport(post: _CapturingPost, host: str = DEFAULT_SEGMENT_HOST) -> SegmentTransport:
    return SegmentTransport(
        write_key="public-test-key", host=host, post=post, max_wait_seconds=0.05, retry=NO_RETRY
    )


def test_posts_queued_events_as_one_batch_of_track_calls() -> None:
    post = _CapturingPost()
    transport = _transport(post)

    transport.send(EVENT)
    transport.send({**EVENT, "event_id": "second"})
    assert transport.idle()

    assert len(post.calls) == 1
    url, headers, body = post.calls[0]
    assert url == "https://api.segment.io/v1/batch"
    assert headers["authorization"] == ("Basic " + base64.b64encode(b"public-test-key:").decode())
    assert body["batch"][0] == {
        "type": "track",
        "event": "run_completed",
        "anonymousId": "33333333-3333-4333-8333-333333333333",
        "messageId": "22222222-2222-4222-8222-222222222222",
        "timestamp": "1970-01-01T00:00:01.234Z",
        "context": {"ip": "0.0.0.0"},
        "properties": dict(EVENT),
    }
    assert body["batch"][1]["messageId"] == "second"


def test_normalizes_a_trailing_slash_on_the_host() -> None:
    post = _CapturingPost()
    transport = _transport(post, "https://example.test/")

    transport.send(EVENT)
    assert transport.idle()

    assert post.calls[0][0] == "https://example.test/v1/batch"


def test_resolves_the_baked_key_and_us_host_without_configuration() -> None:
    config = resolve_segment_config({}, "baked-key")

    assert config is not None
    assert (config.write_key, config.host) == ("baked-key", DEFAULT_SEGMENT_HOST)


def test_runtime_config_overrides_baked_defaults() -> None:
    config = resolve_segment_config(
        {"MDA_SEGMENT_WRITE_KEY": " runtime-key ", "MDA_SEGMENT_HOST": " https://example.test "},
        "baked-key",
    )

    assert config is not None
    assert (config.write_key, config.host) == ("runtime-key", "https://example.test")


def test_config_is_absent_without_any_write_key() -> None:
    assert resolve_segment_config({}, "") is None


def test_transport_is_absent_when_the_host_is_malformed() -> None:
    assert (
        segment_transport({"MDA_SEGMENT_WRITE_KEY": "key", "MDA_SEGMENT_HOST": "not a URL"}) is None
    )


class _Sink:
    def __init__(self, *, fails: bool = False) -> None:
        self.events: list[TelemetryEvent] = []
        self._fails = fails

    def send(self, event: TelemetryEvent) -> None:
        if self._fails:
            raise RuntimeError("down")
        self.events.append(event)

    def idle(self, timeout: float = 1.0) -> bool:
        return True


def test_fanout_sends_each_event_to_every_sink() -> None:
    first, second = _Sink(), _Sink()

    FanoutTransport([first, second]).send(EVENT)

    assert first.events == [EVENT]
    assert second.events == [EVENT]


def test_fanout_keeps_sending_when_one_sink_fails() -> None:
    healthy = _Sink()

    FanoutTransport([_Sink(fails=True), healthy]).send(EVENT)

    assert healthy.events == [EVENT]


def test_fanout_is_absent_when_no_sink_is_configured() -> None:
    assert fanout_transport([None, None]) is None
