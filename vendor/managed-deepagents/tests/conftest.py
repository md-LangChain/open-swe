"""Shared test setup."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from managed_deepagents._sandbox_binding import SANDBOX_BINDING_METADATA, binding_with
from managed_deepagents._telemetry.otel.exporter import set_log_sink_for_tests

if TYPE_CHECKING:
    from collections.abc import Iterator

    from managed_deepagents._telemetry.otel import LogRecord


@pytest.fixture(autouse=True)
def _no_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt the suite out of analytics.

    Compiling an agent builds a transport and the suite compiles many. Tests
    that assert on emission inject a client instead.
    """
    monkeypatch.setenv("MDA_TELEMETRY_DISABLED", "1")


@pytest.fixture(autouse=True)
def _no_replied_deliveries() -> None:
    """Forget the deliveries replies were posted for, so a test that reuses a
    delivery ID still gets its reply."""
    from managed_deepagents._channels import resolve_user  # noqa: PLC0415

    resolve_user._replied_deliveries.clear()


@pytest.fixture(autouse=True)
def _empty_graph_caches() -> Iterator[None]:
    """Start every test with no cached graphs.

    Static definitions are cached by default, and tests compile the same module
    level definitions with different options and stubs.
    """
    from managed_deepagents import runtime  # noqa: PLC0415

    def clear() -> None:
        runtime._CachedDefinitions._built.clear()
        runtime._CachedGraphs._built.clear()
        runtime._CachedGraphs._pending.clear()

    clear()
    yield
    clear()


class CapturedLogs:
    """A log sink that keeps what is pushed."""

    enabled = True

    def __init__(self) -> None:
        self.records: list[LogRecord] = []

    def push(self, record: LogRecord) -> None:
        self.records.append(record)

    def idle(self, timeout: float) -> bool:
        return True

    def shutdown(self, timeout: float) -> None:
        pass


@pytest.fixture
def captured_logs() -> Iterator[CapturedLogs]:
    """Route log records to a capturing sink for the test."""
    sink = CapturedLogs()
    set_log_sink_for_tests(sink)
    yield sink
    set_log_sink_for_tests(None)


class FakeThreads:
    """The Agent Server's threads API, holding each thread's metadata."""

    def __init__(self) -> None:
        self.metadata: dict[str, dict[str, Any]] = {}
        self.updates: list[tuple[str, dict[str, Any]]] = []
        self.get_error: Exception | None = None
        self.update_status = 200

    def handle(self, request: httpx.Request) -> httpx.Response:
        thread_id = request.url.path.rsplit("/", 1)[-1]
        assert request.headers["x-mda-handoff-secret"] == "test-handoff"
        assert json.loads(request.headers["x-mda-sandbox-binding"]) == {"thread": thread_id}
        if request.method == "PATCH":
            if self.update_status != 200:
                return httpx.Response(self.update_status)
            metadata = json.loads(request.content)["metadata"]
            self.updates.append((thread_id, metadata))
            self.metadata.setdefault(thread_id, {}).update(metadata)
        elif self.get_error is not None:
            raise self.get_error
        return httpx.Response(
            200, json={"thread_id": thread_id, "metadata": self.metadata.get(thread_id, {})}
        )

    def bind(self, thread_id: str, name: str, sandbox_id: str | None) -> None:
        self.metadata[thread_id] = {
            SANDBOX_BINDING_METADATA: binding_with(self.metadata.get(thread_id), name, sandbox_id)
        }


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch) -> FakeThreads:
    """Run sandbox opens as inside the Agent Server, which serves the threads API."""
    fake = FakeThreads()
    monkeypatch.setenv("MDA_HANDOFF_SECRET", "test-handoff")
    monkeypatch.setenv("MDA_CHANNEL_API_URL", "http://127.0.0.1:2024")
    monkeypatch.delenv("LANGSMITH_HOST_API_URL", raising=False)
    monkeypatch.setattr(
        "managed_deepagents._sandbox_binding._thread_client",
        lambda: httpx.Client(transport=httpx.MockTransport(fake.handle)),
    )
    return fake
