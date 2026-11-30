"""Unit tests for per-thread LangSmith sandbox resolution."""

from __future__ import annotations

import asyncio
import gc
import logging
import re
import threading
import time
import types
import weakref
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_core.tracers import LangChainTracer
from langgraph.store.memory import InMemoryStore
from langgraph_sdk.runtime import _ExecutionRuntime
from langsmith import Client, RunTree, tracing_context
from langsmith.run_helpers import get_tracing_context
from langsmith.sandbox import (
    ResourceCreationError,
    ResourceNotFoundError,
    SandboxConnectionError,
)
from pydantic import Field

from managed_deepagents import (
    DeepAgentDefinition,
    _sandbox_proxy,
    connections,
    define_deep_agent,
    define_sandbox,
    runtime,
)
from managed_deepagents._sandbox_binding import bound_sandboxes
from managed_deepagents._sandbox_run import CURRENT_SANDBOX_RUN, SandboxRun
from managed_deepagents.sandbox import SandboxDefinition, SandboxMissingError

if TYPE_CHECKING:
    from tests.conftest import FakeThreads

RECIPE = "test-recipe-snapshot"

# Sandbox opens run as inside the Agent Server, which records each thread's sandbox.
pytestmark = pytest.mark.usefixtures("threads")


def _langsmith(**options: Any) -> Any:
    return define_sandbox(**options)


class LangSmithSandbox:
    """Stand-in for DeepAgents' LangSmithSandbox backend."""

    instances: ClassVar[list[LangSmithSandbox]] = []

    def __init__(self, *, sandbox: Any) -> None:
        self.sandbox = sandbox
        self._default_timeout = 30 * 60
        self.execute_calls: list[str] = []
        self.upload_calls: list[list[tuple[str, bytes]]] = []
        LangSmithSandbox.instances.append(self)

    @property
    def id(self) -> str:
        return str(runtime._sandbox_handle_name(self.sandbox))

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[Any]:
        self.upload_calls.append(files)
        return [types.SimpleNamespace(path=path) for path, _ in files]

    def execute(self, command: str) -> Any:
        self.execute_calls.append(command)
        return types.SimpleNamespace(exit_code=0, output="", truncated=False)

    async def aexecute(self, command: str) -> Any:
        return self.execute(command)


class _FakeSandboxClient:
    """Stand-in for ``langsmith.sandbox.SandboxClient``.

    Driven by the dict the ``fake_sandbox_client`` fixture installs: each method
    records its calls and pops any scripted error/result the test queued.
    """

    state: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        api_endpoint: str | None = None,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.state["client_api_endpoints"].append(api_endpoint)
        self.state["client_api_keys"].append(api_key)
        self.state["client_headers"].append(headers)

    def create_sandbox(self, **kwargs: Any) -> Any:
        # Every create carries the default; only its own test asserts it.
        self.state["delete_after_stop"].append(kwargs.pop("delete_after_stop_seconds", None))
        self.state["create_calls"].append(kwargs)
        _raise_scripted(self.state["errors"])
        results = self.state["results"]
        if results:
            return results.pop(0)
        return {"name": f"sandbox-{len(self.state['create_calls'])}"}

    def get_sandbox(self, name: str) -> Any:
        self.state["get_calls"].append(name)
        _raise_scripted(self.state["get_errors"])
        by_name = self.state["get_by_name"]
        if name in by_name:
            return by_name[name]
        results = self.state["get_results"]
        if results:
            return results.pop(0)
        raise ResourceNotFoundError(f"sandbox {name} not found", "sandbox")

    def start_sandbox(self, name: str) -> Any:
        self.state["start_calls"].append(name)
        _raise_scripted(self.state["start_errors"])
        results = self.state["start_results"]
        return results.pop(0) if results else None

    def wait_for_sandbox(self, name: str) -> Any:
        self.state["wait_calls"].append(name)
        _raise_scripted(self.state["wait_errors"])
        return types.SimpleNamespace(name=name, status="ready")

    def delete_sandbox(self, name: str) -> None:
        self.state["delete_calls"].append(name)
        _raise_scripted(self.state["delete_errors"])
        self.state["get_by_name"].pop(name, None)


def _raise_scripted(errors: list[Exception | None]) -> None:
    """Raise the next queued error, if the test queued one for this call."""
    if not errors:
        return
    error = errors.pop(0)
    if error is not None:
        raise error


@pytest.fixture
def fake_sandbox_client(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(_sandbox_proxy, "patch_sandbox_proxy_config", lambda *_args: None)
    for name in (
        "LANGSMITH_API_KEY",
        runtime.WORKSPACE_ID_ENV,
        "MDA_SANDBOX_API_ENDPOINT",
        "MDA_DEPLOYMENT_NAME",
        "LANGSMITH_DEPLOYMENT_NAME",
        "MDA_LOCAL_DEV",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(runtime.RECIPE_SNAPSHOT_ENV, RECIPE)
    state: dict[str, Any] = {
        "client_api_endpoints": [],
        "client_api_keys": [],
        "client_headers": [],
        "create_calls": [],
        "delete_after_stop": [],
        "results": [],
        "errors": [],
        "get_calls": [],
        "get_results": [],
        "get_by_name": {},
        "get_errors": [],
        "start_calls": [],
        "start_results": [],
        "start_errors": [],
        "wait_calls": [],
        "wait_errors": [],
        "delete_calls": [],
        "delete_errors": [],
    }
    monkeypatch.setattr(_FakeSandboxClient, "state", state)
    monkeypatch.setattr(runtime, "SandboxClient", _FakeSandboxClient)
    monkeypatch.setattr(runtime, "LangSmithSandbox", LangSmithSandbox)
    return state


@pytest.fixture(autouse=True)
def _clean_runtime() -> Iterator[None]:
    runtime._managed_sandboxes.clear()
    runtime._claimed_sandboxes.clear()
    runtime._managed_sandbox_key_locks.clear()
    LangSmithSandbox.instances.clear()
    yield
    runtime._managed_sandboxes.clear()
    runtime._claimed_sandboxes.clear()
    runtime._managed_sandbox_key_locks.clear()


def _resolve(
    sandbox: Any,
    thread_id: str = "t-1",
    *,
    selection: runtime._SandboxSelection | None = None,
) -> Any:
    return runtime._resolve_managed_sandbox(
        sandbox,
        {"configurable": {"thread_id": thread_id, "assistant_id": "assistant-1"}},
        selection=selection,
    )


def test_creates_langsmith_sandbox_once_per_thread_scope(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith(
        idle_ttl_seconds=600,
        default_timeout=30,
    )

    first = _resolve(sandbox)
    second = _resolve(sandbox)

    assert first is second
    assert fake_sandbox_client["create_calls"] == [
        {"idle_ttl_seconds": 600, "snapshot_name": RECIPE}
    ]
    assert fake_sandbox_client["client_api_keys"] == [None]
    assert isinstance(first, LangSmithSandbox)
    assert first._default_timeout == 30


def test_reuses_equivalent_dynamic_sandbox_selections(
    fake_sandbox_client: dict[str, Any],
) -> None:
    first = _langsmith(default_timeout=100, idle_ttl_seconds=60)
    equivalent = _langsmith(idle_ttl_seconds=60, default_timeout=100)

    first_backend = _resolve(
        first,
        selection=runtime._sandbox_selection(first),
    )
    second_backend = _resolve(
        equivalent,
        selection=runtime._sandbox_selection(equivalent),
    )

    assert first_backend is second_backend
    assert len(fake_sandbox_client["create_calls"]) == 1


def test_changed_dynamic_sandbox_selection_keeps_the_live_box(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    first = _langsmith(snapshot_name="snapshot-a", idle_ttl_seconds=60)
    second = _langsmith(snapshot_name="snapshot-b", idle_ttl_seconds=120)

    first_backend = _resolve(first, selection=runtime._sandbox_selection(first))
    with caplog.at_level(logging.WARNING, logger="mda"):
        second_backend = _resolve(second, selection=runtime._sandbox_selection(second))

    assert first_backend is second_backend
    assert fake_sandbox_client["create_calls"] == [
        {
            "idle_ttl_seconds": 60,
            "name": runtime._managed_sandbox_name("my-agent", "thread:t-1"),
            "snapshot_name": "snapshot-a",
        }
    ]
    assert caplog.messages == [
        "[mda] sandbox options changed on thread t-1; they apply only when a new sandbox is created"
    ]


def test_selection_mounts_key_the_box() -> None:
    config = {"configurable": {"thread_id": "t-1"}}

    def key(**options: object) -> str:
        selection = runtime._sandbox_selection(SandboxDefinition(options))
        return runtime._thread_scope_key(config, selection)

    alice = key(snapshot_name="a", mount_config={"mounts": [{"bucket": "alice"}]})
    assert key(snapshot_name="a") == key(snapshot_name="b") == "thread:t-1"
    assert alice == key(snapshot_name="b", mount_config={"mounts": [{"bucket": "alice"}]})
    assert alice != key(snapshot_name="a", mount_config={"mounts": [{"bucket": "bob"}]})
    assert alice.startswith("thread:t-1:mounts:")


def _proxied(value: str) -> dict[str, object]:
    return {
        "proxy_config": {"rules": [{"name": "static", "headers": [{"name": "X", "value": value}]}]}
    }


@pytest.mark.parametrize(
    ("same", "first", "second"),
    [
        (False, {"snapshot_id": "a"}, {"snapshot_id": "b"}),
        (False, {"snapshot_name": "a"}, {"snapshot_name": "b"}),
        (False, {"docker_image": "a"}, {"docker_image": "b"}),
        (False, {"registry": {"url": "a"}}, {"registry": {"url": "b"}}),
        (False, {"vcpus": 1}, {"vcpus": 2}),
        (False, {"mem_bytes": 1}, {"mem_bytes": 2}),
        (False, {"fs_capacity_bytes": 1}, {"fs_capacity_bytes": 2}),
        (False, {"mount_config": {"mounts": []}}, {"mount_config": {"mounts": [{}]}}),
        (
            True,
            {"default_timeout": 1, "idle_ttl_seconds": 1},
            {"default_timeout": 2, "idle_ttl_seconds": 2},
        ),
        (True, _proxied("a"), _proxied("b")),
        (True, {"registry": {"username": "a"}}, {"registry": {"username": "b"}}),
        (True, {"mount_config": {"auth": "a"}}, {"mount_config": {"auth": "b"}}),
        (True, {"vcpus": None}, {}),
    ],
)
def test_selection_fingerprint_hashes_only_identity_options(
    same: bool, first: dict[str, object], second: dict[str, object]
) -> None:
    fingerprint = runtime._sandbox_selection_fingerprint
    assert (fingerprint(SandboxDefinition(first)) == fingerprint(SandboxDefinition(second))) is same


@pytest.mark.parametrize("live", [True, False])
def test_looks_up_new_then_options_keyed_names(
    fake_sandbox_client: dict[str, Any], monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    sandbox = _langsmith(snapshot_name="a", default_timeout=100)
    selection = runtime._sandbox_selection(sandbox)
    options_key = f"thread:t-1:sandbox:{selection.fingerprint}"
    names = [
        runtime._managed_sandbox_name("my-agent", "thread:t-1"),
        runtime._managed_sandbox_name("my-agent", options_key),
        runtime._legacy_managed_sandbox_name("my-agent", "thread:t-1", {"snapshot_name": "a"}),
    ]
    box = {"name": names[1], "status": "ready"}
    if live:
        fake_sandbox_client["get_by_name"][names[1]] = box

    backend = _resolve(sandbox, selection=selection)

    assert fake_sandbox_client["get_calls"] == (names[:2] if live else names)
    if live:
        assert fake_sandbox_client["create_calls"] == []
        assert backend.sandbox == box
    else:
        assert fake_sandbox_client["create_calls"] == [{"name": names[0], "snapshot_name": "a"}]


def test_discovered_sandbox_reuse_remains_thread_scoped(
    fake_sandbox_client: dict[str, Any],
) -> None:
    first = _resolve(_langsmith(default_timeout=100))
    second = _resolve(_langsmith(default_timeout=200))

    assert first is second
    assert len(fake_sandbox_client["create_calls"]) == 1
    assert LangSmithSandbox.instances[0]._default_timeout == 100


def test_cold_create_does_not_hold_process_wide_sandbox_lock(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold create/provision must not serialize other Host workers.

    Integration failures showed PII/echo invokes wedging while a sibling
    sandbox provision held ``_managed_sandbox_lock`` for tens of seconds.
    Same-key work is serialized via ``_managed_sandbox_key_locks`` instead.
    """
    del fake_sandbox_client  # fixture still installs the stub client
    sandbox = _langsmith()
    real_create = runtime._create_langsmith_sandbox
    unlocked = threading.Event()

    def create_outside_global_lock(*args: Any, **kwargs: Any) -> Any:
        acquired = runtime._managed_sandbox_lock.acquire(blocking=False)
        assert acquired, "cold create held _managed_sandbox_lock"
        runtime._managed_sandbox_lock.release()
        unlocked.set()
        return real_create(*args, **kwargs)

    monkeypatch.setattr(runtime, "_create_langsmith_sandbox", create_outside_global_lock)
    _resolve(sandbox)
    assert unlocked.is_set()


def test_concurrent_same_key_resolves_share_one_cold_create(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two workers for one scope must not double-create / adopt mid-setup."""
    sandbox = _langsmith()
    real_create = runtime._create_langsmith_sandbox
    entered_create = threading.Event()
    release_create = threading.Event()
    create_calls = 0
    create_lock = threading.Lock()

    def gated_create(*args: Any, **kwargs: Any) -> Any:
        nonlocal create_calls
        with create_lock:
            create_calls += 1
        entered_create.set()
        assert release_create.wait(timeout=5), "create was not released"
        return real_create(*args, **kwargs)

    monkeypatch.setattr(runtime, "_create_langsmith_sandbox", gated_create)

    results: list[Any] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(_resolve(sandbox, thread_id="shared"))
        except BaseException as err:  # noqa: BLE001 - surface in parent
            errors.append(err)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    # Owner enters create; waiter blocks on the per-key lock (not in create).
    assert entered_create.wait(timeout=5)
    time.sleep(0.2)
    assert create_calls == 1
    release_create.set()
    for thread in threads:
        thread.join(timeout=5)

    assert errors == []
    assert len(results) == 2
    assert results[0] is results[1]
    assert create_calls == 1
    assert len(fake_sandbox_client["create_calls"]) == 1


def test_concurrent_different_keys_create_in_parallel(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrelated scope keys must not wait on each other's cold create."""
    sandbox = _langsmith()
    real_create = runtime._create_langsmith_sandbox
    both_inside = threading.Barrier(2)
    release_create = threading.Event()

    def parallel_create(*args: Any, **kwargs: Any) -> Any:
        both_inside.wait(timeout=5)
        assert release_create.wait(timeout=5)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(runtime, "_create_langsmith_sandbox", parallel_create)

    errors: list[BaseException] = []

    def worker(thread_id: str) -> None:
        try:
            _resolve(sandbox, thread_id=thread_id)
        except BaseException as err:  # noqa: BLE001 - surface in parent
            errors.append(err)

    threads = [
        threading.Thread(target=worker, args=("t-a",)),
        threading.Thread(target=worker, args=("t-b",)),
    ]
    for thread in threads:
        thread.start()
    # Barrier trips only if both creates run concurrently.
    release_create.set()
    for thread in threads:
        thread.join(timeout=5)

    assert errors == []
    assert len(fake_sandbox_client["create_calls"]) == 2


def test_creates_distinct_sandboxes_for_distinct_threads(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith()

    first = _resolve(sandbox, thread_id="t-1")
    second = _resolve(sandbox, thread_id="t-2")

    assert first is not second
    assert [backend.id for backend in LangSmithSandbox.instances] == [
        "sandbox-1",
        "sandbox-2",
    ]
    assert len(fake_sandbox_client["create_calls"]) == 2


@pytest.mark.parametrize("snapshot_key", ["snapshot_id", "snapshot_name"])
@pytest.mark.parametrize("recipe", [RECIPE, None])
def test_dynamic_snapshot_reaches_sandbox_creation(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    snapshot_key: str,
    recipe: str | None,
) -> None:
    if recipe is None:
        monkeypatch.delenv(runtime.RECIPE_SNAPSHOT_ENV, raising=False)
    sandbox = _langsmith(**{snapshot_key: "workspace-snapshot"}, idle_ttl_seconds=600)

    runtime._resolve_managed_sandbox(
        sandbox,
        {"configurable": {"thread_id": "t-1"}},
        selection=runtime._sandbox_selection(sandbox),
    )

    assert fake_sandbox_client["create_calls"] == [
        {snapshot_key: "workspace-snapshot", "idle_ttl_seconds": 600}
    ]


def test_clones_recipe_snapshot_from_env(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith(snapshot_name="author-bake-base")

    _resolve(sandbox)

    assert fake_sandbox_client["create_calls"] == [{"snapshot_name": RECIPE}]


def test_scopes_sandbox_client_to_workspace_id(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setenv(runtime.WORKSPACE_ID_ENV, "ws-1")

    _resolve(_langsmith())

    assert fake_sandbox_client["client_api_keys"] == ["test-key"]
    assert fake_sandbox_client["client_headers"] == [{"X-Tenant-Id": "ws-1"}]


def test_uses_deploy_owned_sandbox_api_endpoint(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_SANDBOX_API_ENDPOINT", "https://self-hosted.example/v2/sandboxes")

    _resolve(_langsmith())

    assert fake_sandbox_client["client_api_endpoints"] == [
        "https://self-hosted.example/v2/sandboxes"
    ]


def test_rejects_unsafe_deploy_owned_sandbox_api_endpoint(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        runtime.SANDBOX_API_ENDPOINT_ENV,
        "https://user:password@self-hosted.example/v2/sandboxes",
    )

    with pytest.raises(RuntimeError, match="must be an HTTP\\(S\\) URL without credentials"):
        _resolve(_langsmith())


def test_strips_author_bake_bases_from_create_options(
    fake_sandbox_client: dict[str, Any],
) -> None:
    # Bypass authoring mutual-exclusion to assert runtime stripping.
    sandbox = types.SimpleNamespace(
        kind="sandbox",
        options={
            "snapshot_name": "base",
            "snapshot_id": "snap-1",
            "docker_image": "python:3.12-slim",
            "idle_ttl_seconds": 600,
        },
    )

    _resolve(sandbox)

    assert fake_sandbox_client["create_calls"] == [
        {"idle_ttl_seconds": 600, "snapshot_name": RECIPE}
    ]


def test_creates_from_platform_default_without_recipe_snapshot_env(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(runtime.RECIPE_SNAPSHOT_ENV, raising=False)
    sandbox = _langsmith()

    _resolve(sandbox)

    assert fake_sandbox_client["create_calls"] == [{}]


def test_failed_provisioning_is_not_cached(fake_sandbox_client: dict[str, Any]) -> None:
    fake_sandbox_client["errors"].append(RuntimeError("provider down"))
    sandbox = _langsmith()

    with pytest.raises(RuntimeError, match="provider down"):
        _resolve(sandbox)
    assert _resolve(sandbox).id == "sandbox-2"
    assert len(fake_sandbox_client["create_calls"]) == 2


def test_thread_scope_requires_thread_id(fake_sandbox_client: dict[str, Any]) -> None:
    sandbox = _langsmith()

    with pytest.raises(
        RuntimeError,
        match=r"managed sandboxes require configurable\.thread_id",
    ):
        runtime._resolve_managed_sandbox(sandbox, {"configurable": {}})


def test_managed_sandbox_name_is_stable_and_prefixed_by_deployment() -> None:
    first = runtime._managed_sandbox_name("my-agent", "thread:t-1")

    assert first == runtime._managed_sandbox_name("my-agent", "thread:t-1")
    assert first.startswith("my-agent--")


def test_managed_sandbox_name_differs_per_scope() -> None:
    assert runtime._managed_sandbox_name("my-agent", "thread:t-1") != runtime._managed_sandbox_name(
        "my-agent", "thread:t-2"
    )
    assert runtime._managed_sandbox_name("my-agent", "agent:a-1") != runtime._managed_sandbox_name(
        "my-agent", "thread:a-1"
    )


def test_sandbox_name_cannot_be_confused_with_a_longer_deployment_name() -> None:
    # The doubled separator is what keeps ``my-agent--`` from matching a
    # ``my-agent-staging`` sandbox during teardown.
    assert not runtime._managed_sandbox_name("my-agent-staging", "thread:t-1").startswith(
        "my-agent--"
    )


def test_managed_sandbox_name_preserves_existing_primary_name_when_it_fits() -> None:
    deployment = "mda-integ-sandbox-recipe-ts-pr-339-4d66e3"
    name = runtime._managed_sandbox_name(
        deployment,
        "thread:t-1",
    )

    assert len(name) <= 63
    assert re.fullmatch(rf"{deployment}--[0-9a-f]{{12}}", name)


def test_names_sandboxes_after_the_deployment(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    sandbox = _langsmith()

    _resolve(sandbox)

    assert fake_sandbox_client["create_calls"] == [
        {
            "name": runtime._managed_sandbox_name("my-agent", "thread:t-1"),
            "snapshot_name": RECIPE,
        }
    ]


def test_prefers_the_platform_deployment_name(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "injected")
    monkeypatch.setenv("LANGSMITH_DEPLOYMENT_NAME", "platform")
    sandbox = _langsmith()

    _resolve(sandbox)

    assert fake_sandbox_client["create_calls"] == [
        {
            "name": runtime._managed_sandbox_name("platform", "thread:t-1"),
            "snapshot_name": RECIPE,
        }
    ]


def test_leaves_sandbox_unnamed_without_a_deployment(
    fake_sandbox_client: dict[str, Any],
) -> None:
    _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == [{"snapshot_name": RECIPE}]
    assert fake_sandbox_client["get_calls"] == []


def test_names_mda_dev_sandboxes_after_the_machine_and_project(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MDA_LOCAL_DEV", "1")
    monkeypatch.setattr(runtime, "_PROJECT_DIRECTORY", tmp_path)

    _resolve(_langsmith())
    deployment = runtime._managed_deployment_name()
    monkeypatch.setattr(runtime, "_PROJECT_DIRECTORY", tmp_path.parent)

    assert deployment is not None
    assert re.fullmatch(r"mda-dev-[0-9a-f]{8}", deployment)
    assert runtime._managed_deployment_name() != deployment
    assert runtime._managed_deployment_name({"MDA_LOCAL_DEV": "1"}) is None
    assert fake_sandbox_client["create_calls"][0]["name"] == runtime._managed_sandbox_name(
        deployment, "thread:t-1"
    )


def test_adopts_the_deployments_existing_sandbox(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="ready")
    )
    sandbox = _langsmith()

    backend = _resolve(sandbox)

    assert fake_sandbox_client["get_calls"] == [
        runtime._managed_sandbox_name("my-agent", "thread:t-1")
    ]
    assert fake_sandbox_client["create_calls"] == []
    assert backend.sandbox.name == "sandbox-existing"


def test_restarts_a_stopped_sandbox_instead_of_replacing_it(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="stopped")
    )
    fake_sandbox_client["start_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="ready")
    )

    backend = _resolve(_langsmith())

    assert fake_sandbox_client["start_calls"] == [
        runtime._managed_sandbox_name("my-agent", "thread:t-1")
    ]
    assert fake_sandbox_client["create_calls"] == []
    assert backend.sandbox.name == "sandbox-existing"


def test_creates_a_fresh_sandbox_when_the_existing_one_is_unusable(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="failed")
    )

    _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == [
        {
            "name": runtime._managed_sandbox_name("my-agent", "thread:t-1"),
            "snapshot_name": RECIPE,
        }
    ]


def test_adopts_the_winner_when_a_concurrent_container_wins_the_create_race(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    # First lookup finds nothing, the create loses the race, the retry adopts.
    fake_sandbox_client["get_errors"].append(ResourceNotFoundError("missing", "sandbox"))
    fake_sandbox_client["get_errors"].append(ResourceNotFoundError("missing", "sandbox"))
    fake_sandbox_client["errors"].append(RuntimeError("HTTP 409: sandbox already exists"))
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-winner", status="ready")
    )

    backend = _resolve(_langsmith())

    assert backend.sandbox.name == "sandbox-winner"
    assert len(fake_sandbox_client["create_calls"]) == 1


def test_never_creates_under_another_name_when_the_holder_is_unusable(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    # The name is taken but its holder is never adoptable.
    fake_sandbox_client["get_results"].extend(
        [
            types.SimpleNamespace(name="sandbox-existing", status="deleting"),
            types.SimpleNamespace(name="sandbox-existing", status="deleting"),
        ]
    )
    fake_sandbox_client["errors"].append(RuntimeError("HTTP 409: sandbox already exists"))

    with pytest.raises(RuntimeError, match="cannot be used; retry the run"):
        _resolve(_langsmith())

    name = runtime._managed_sandbox_name("my-agent", "thread:t-1")
    assert [call["name"] for call in fake_sandbox_client["create_calls"]] == [name]
    assert runtime._managed_sandboxes == {}


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HTTP 503: service unavailable"),
        TimeoutError("timed out"),
        SandboxConnectionError("connection reset"),
    ],
    ids=["5xx", "timeout", "connection"],
)
def test_a_failed_lookup_fails_the_open_instead_of_creating(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_errors"].append(error)

    with pytest.raises(RuntimeError, match="Could not look up sandbox") as raised:
        _resolve(_langsmith())

    assert raised.value.__cause__ is error
    assert fake_sandbox_client["create_calls"] == []
    assert runtime._managed_sandboxes == {}


def test_a_failed_restart_fails_the_open_instead_of_creating(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="stopped")
    )
    fake_sandbox_client["start_errors"].append(RuntimeError("HTTP 500"))

    with pytest.raises(RuntimeError, match="Could not start stopped sandbox"):
        _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == []
    assert runtime._managed_sandboxes == {}


def test_adopts_a_provisioning_sandbox_and_waits_for_it(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    name = runtime._managed_sandbox_name("my-agent", "thread:t-1")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name=name, status="provisioning")
    )

    backend = _resolve(_langsmith())

    assert fake_sandbox_client["wait_calls"] == [name]
    assert fake_sandbox_client["create_calls"] == []
    assert backend.sandbox.status == "ready"


def test_adopts_a_provisioning_winner_of_the_create_race(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    name = runtime._managed_sandbox_name("my-agent", "thread:t-1")
    # Nothing under either lookup name; the create conflicts with another
    # container's box, still booting.
    fake_sandbox_client["get_errors"].extend(
        [ResourceNotFoundError("missing", "sandbox"), ResourceNotFoundError("missing", "sandbox")]
    )
    fake_sandbox_client["errors"].append(RuntimeError("HTTP 409: sandbox already exists"))
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name=name, status="provisioning")
    )

    backend = _resolve(_langsmith())

    assert [call["name"] for call in fake_sandbox_client["create_calls"]] == [name]
    assert fake_sandbox_client["wait_calls"] == [name]
    assert backend.sandbox.name == name


def test_a_provisioning_sandbox_that_fails_to_boot_fails_the_open(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="provisioning")
    )
    fake_sandbox_client["wait_errors"].append(ResourceCreationError("boot failed"))

    with pytest.raises(ResourceCreationError):
        _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == []
    assert runtime._managed_sandboxes == {}


def test_binds_the_thread_to_the_sandbox_it_creates(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append({"name": name, "id": "sb-1"})

    _resolve(_langsmith())

    assert bound_sandboxes(threads.metadata["t-1"]) == {name: "sb-1"}
    _resolve(_langsmith())
    assert len(threads.updates) == 1


def test_a_bound_sandbox_that_is_gone_fails_instead_of_being_recreated(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    threads.bind("t-1", name, "sb-1")

    with pytest.raises(SandboxMissingError) as raised:
        _resolve(_langsmith())

    assert raised.value.name == name
    assert not raised.value.replaced
    assert fake_sandbox_client["create_calls"] == []
    assert runtime._managed_sandboxes == {}


def test_a_bound_sandbox_whose_name_holds_another_sandbox_fails(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    threads.bind("t-1", name, "sb-1")
    fake_sandbox_client["get_by_name"][name] = types.SimpleNamespace(
        name=name, status="ready", id="sb-2"
    )

    with pytest.raises(SandboxMissingError) as raised:
        _resolve(_langsmith())

    assert raised.value.replaced
    assert fake_sandbox_client["create_calls"] == []


def test_a_bound_sandbox_that_cannot_be_used_is_unusable_not_missing(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    threads.bind("t-1", name, "sb-1")
    fake_sandbox_client["get_by_name"][name] = types.SimpleNamespace(name=name, status="failed")

    with pytest.raises(RuntimeError, match="exists but cannot be used") as raised:
        _resolve(_langsmith())

    assert not isinstance(raised.value, SandboxMissingError)
    assert fake_sandbox_client["create_calls"] == []


def test_a_bound_thread_never_falls_back_to_an_older_alias(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    alias = runtime._legacy_managed_sandbox_name(
        deployed, "thread:t-1", runtime._legacy_sandbox_create_kwargs(_langsmith())
    )
    threads.bind("t-1", name, "sb-1")
    fake_sandbox_client["get_by_name"][alias] = types.SimpleNamespace(
        name=alias, status="ready", id="sb-old"
    )

    with pytest.raises(SandboxMissingError):
        _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == []


def test_a_deployed_open_without_the_agent_server_fails(
    fake_sandbox_client: dict[str, Any], monkeypatch: pytest.MonkeyPatch, deployed: str
) -> None:
    monkeypatch.delenv("MDA_HANDOFF_SECRET")

    with pytest.raises(RuntimeError, match="sandbox binding; retry the run"):
        _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == []


def test_a_named_existing_sandbox_is_adopted_and_bound_never_created(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    for name, sandbox_id in (("eval-box", "sb-1"), ("eval-box-2", "sb-2")):
        fake_sandbox_client["get_by_name"][name] = types.SimpleNamespace(
            name=name, status="ready", id=sandbox_id
        )
    first = _langsmith(existing_sandbox="eval-box")
    second = _langsmith(existing_sandbox="eval-box-2")

    opened = _resolve(first, selection=runtime._sandbox_selection(first))
    # A later run of the thread naming another sandbox opens that one, not the cached one.
    reopened = _resolve(second, selection=runtime._sandbox_selection(second))

    assert opened.sandbox.name == "eval-box"
    assert reopened.sandbox.name == "eval-box-2"
    assert bound_sandboxes(threads.metadata["t-1"]) == {"eval-box": "sb-1", "eval-box-2": "sb-2"}
    assert fake_sandbox_client["create_calls"] == []


def test_a_named_existing_sandbox_that_is_gone_fails_instead_of_being_created(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    with pytest.raises(SandboxMissingError) as raised:
        _resolve(_langsmith(existing_sandbox="eval-box"))

    assert raised.value.name == "eval-box"
    assert fake_sandbox_client["create_calls"] == []
    assert "t-1" not in threads.metadata


def test_an_unreadable_binding_fails_the_open(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    threads.get_error = RuntimeError("HTTP 503")

    with pytest.raises(RuntimeError, match="sandbox binding; retry the run"):
        _resolve(_langsmith())

    assert fake_sandbox_client["create_calls"] == []


def test_a_failed_binding_write_fails_the_open(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append({"name": name, "id": "sb-1"})
    threads.update_status = 503

    with pytest.raises(RuntimeError, match="retry the run"):
        _resolve(_langsmith())

    assert runtime._managed_sandboxes == {}


def test_a_sandbox_that_never_boots_is_not_bound(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    fake_sandbox_client["get_results"].append(
        types.SimpleNamespace(name="sandbox-existing", status="provisioning")
    )
    fake_sandbox_client["wait_errors"].append(ResourceCreationError("boot failed"))

    with pytest.raises(ResourceCreationError):
        _resolve(_langsmith())

    assert threads.updates == []


def test_sandboxes_are_kept_30_days_after_they_stop_unless_the_agent_says_otherwise(
    fake_sandbox_client: dict[str, Any],
) -> None:
    _resolve(_langsmith(), "t-1")
    _resolve(_langsmith(delete_after_stop_seconds=600), "t-2")

    assert fake_sandbox_client["delete_after_stop"] == [30 * 24 * 60 * 60, 600]
    assert runtime._legacy_sandbox_create_kwargs(_langsmith()) == {}


def test_a_non_conflict_create_failure_is_not_retried(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDA_DEPLOYMENT_NAME", "my-agent")
    fake_sandbox_client["errors"].append(RuntimeError("quota exceeded"))

    with pytest.raises(RuntimeError, match="quota exceeded"):
        _resolve(_langsmith())
    assert len(fake_sandbox_client["create_calls"]) == 1


def _run_config(thread_id: str = "t-1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, "assistant_id": "assistant-1"}}


def test_managed_backend_defers_langsmith_creation_until_operation(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith()

    backend = runtime._managed_sandbox_backend(sandbox, _run_config())

    assert backend.id == "pending:thread:t-1"
    assert fake_sandbox_client["create_calls"] == []

    backend.execute("pwd")

    assert fake_sandbox_client["create_calls"] == [{"snapshot_name": RECIPE}]
    assert LangSmithSandbox.instances[0].execute_calls == ["pwd"]
    assert backend.id == "sandbox-1"


def test_selected_sandbox_is_snapshotted_before_lazy_provisioning(
    fake_sandbox_client: dict[str, Any],
) -> None:
    selected = _langsmith(default_timeout=60, idle_ttl_seconds=100)
    snapshot = runtime._select_run_sandbox({"sandbox": selected}, None)
    assert snapshot is not None
    backend = runtime._managed_sandbox_backend(
        snapshot,
        _run_config(),
        selection=runtime._sandbox_selection(snapshot),
    )

    selected.options["default_timeout"] = 120
    selected.options["idle_ttl_seconds"] = 200
    backend.execute("pwd")

    equivalent = _langsmith(default_timeout=60, idle_ttl_seconds=100)
    equivalent_snapshot = runtime._select_run_sandbox({"sandbox": equivalent}, None)
    assert equivalent_snapshot is not None
    equivalent_backend = runtime._managed_sandbox_backend(
        equivalent_snapshot,
        _run_config(),
        selection=runtime._sandbox_selection(equivalent_snapshot),
    )
    equivalent_backend.execute("pwd")

    assert fake_sandbox_client["create_calls"] == [
        {"idle_ttl_seconds": 100, "snapshot_name": RECIPE}
    ]
    assert [instance._default_timeout for instance in LangSmithSandbox.instances] == [60]


def test_managed_backend_async_operation_offloads_first_creation(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith()
    backend = runtime._managed_sandbox_backend(sandbox, _run_config())

    asyncio.run(backend.aexecute("pwd"))

    assert fake_sandbox_client["create_calls"] == [{"snapshot_name": RECIPE}]
    assert LangSmithSandbox.instances[0].execute_calls == ["pwd"]


def test_a_sandbox_gone_mid_thread_fails_every_later_open(
    fake_sandbox_client: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    threads: FakeThreads,
    deployed: str,
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append({"name": name, "id": "sb-1"})
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())
    backend.execute("first")
    original = backend.opened()
    failure = ResourceNotFoundError("missing", "sandbox")
    monkeypatch.setattr(original, "execute", MagicMock(side_effect=failure))
    create_calls = list(fake_sandbox_client["create_calls"])

    with pytest.raises(ResourceNotFoundError) as caught:
        backend.execute("second")
    assert caught.value is failure
    assert backend.opened() is None
    with pytest.raises(SandboxMissingError):
        backend.execute("third")
    assert fake_sandbox_client["create_calls"] == create_calls
    assert fake_sandbox_client["delete_calls"] == []


def test_aopen_adopts_or_creates_the_runs_sandbox_and_returns_its_name(
    fake_sandbox_client: dict[str, Any], deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append({"name": name})
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())

    assert asyncio.run(backend.aopen()) == name
    assert fake_sandbox_client["create_calls"] == [{"name": name, "snapshot_name": RECIPE}]
    assert _resolve(_langsmith()) is backend.opened()


@pytest.fixture
def hook_modes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Modes the connectors' sandbox hooks ran in."""
    modes: list[str] = []
    monkeypatch.setattr(runtime, "has_sandbox_connectors", lambda _: True)
    monkeypatch.setattr(
        runtime, "run_connector_sandbox_hooks", lambda *_, mode, **__: modes.append(mode)
    )
    return modes


def test_aopen_without_wait_returns_before_the_sandbox_is_ready(
    fake_sandbox_client: dict[str, Any], deployed: str, hook_modes: list[str]
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append(types.SimpleNamespace(name=name, status="provisioning"))
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())

    assert asyncio.run(backend.aopen(wait=False)) == name
    assert asyncio.run(backend.aopen(wait=False)) == name
    assert fake_sandbox_client["create_calls"] == [
        {"name": name, "snapshot_name": RECIPE, "wait_for_ready": False}
    ]
    assert fake_sandbox_client["wait_calls"] == []
    assert hook_modes == []
    assert backend.opened() is None


def test_first_use_after_open_without_wait_waits_then_runs_the_hooks_once(
    fake_sandbox_client: dict[str, Any], deployed: str, hook_modes: list[str]
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append(types.SimpleNamespace(name=name, status="provisioning"))
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())
    asyncio.run(backend.aopen(wait=False))

    backend.execute("pwd")
    backend.execute("ls")

    assert fake_sandbox_client["wait_calls"] == [name]
    assert hook_modes == ["create"]
    assert len(fake_sandbox_client["create_calls"]) == 1
    assert backend.opened().sandbox.status == "ready"
    assert runtime._claimed_sandboxes == {}


def test_a_claimed_sandbox_that_fails_to_boot_is_claimed_afresh(
    fake_sandbox_client: dict[str, Any], deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["results"].append(types.SimpleNamespace(name=name, status="provisioning"))
    fake_sandbox_client["wait_errors"].append(ResourceCreationError("boot failed"))
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())
    asyncio.run(backend.aopen(wait=False))

    with pytest.raises(ResourceCreationError):
        backend.execute("pwd")
    assert runtime._claimed_sandboxes == {}
    assert runtime._managed_sandboxes == {}

    backend.execute("pwd")
    assert len(fake_sandbox_client["create_calls"]) == 2


@pytest.mark.parametrize("wait", [True, False])
def test_aopen_adopts_a_provisioning_sandbox(
    fake_sandbox_client: dict[str, Any], deployed: str, hook_modes: list[str], wait: bool
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-1")
    fake_sandbox_client["get_by_name"][name] = types.SimpleNamespace(
        name=name, status="provisioning"
    )
    backend = runtime._managed_sandbox_backend(_langsmith(), _run_config())

    assert asyncio.run(backend.aopen(wait=wait)) == name
    # The default waits for the sandbox to boot before it returns, as before.
    assert fake_sandbox_client["wait_calls"] == ([name] if wait else [])
    backend.execute("pwd")

    assert fake_sandbox_client["create_calls"] == []
    assert fake_sandbox_client["wait_calls"] == [name]
    assert hook_modes == ["reuse"]


def _helper_config(lead: str = "t-lead") -> dict[str, Any]:
    """Run config of an async subagent that deepagents launched from thread ``lead``."""
    return {"configurable": {"thread_id": "t-helper", "deepagents_parent": {"thread_id": lead}}}


@pytest.fixture
def lead_verified() -> Iterator[None]:
    """``parent_run`` confirmed the helper's caller may access thread ``t-lead``."""
    token = runtime._VERIFIED_LEAD_THREAD.set("t-lead")
    yield
    runtime._VERIFIED_LEAD_THREAD.reset(token)


@pytest.fixture
def deployed(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("LANGSMITH_DEPLOYMENT_NAME", "studio")
    return "studio"


@pytest.mark.usefixtures("lead_verified")
def test_async_subagent_shares_its_leads_sandbox(fake_sandbox_client: dict[str, Any]) -> None:
    sandbox = _langsmith()

    lead = _resolve(sandbox, "t-lead")
    helper = runtime._resolve_managed_sandbox(sandbox, _helper_config())

    assert helper is lead
    assert len(fake_sandbox_client["create_calls"]) == 1


@pytest.mark.usefixtures("lead_verified")
def test_async_subagent_adopts_its_leads_sandbox_from_another_process(
    fake_sandbox_client: dict[str, Any], deployed: str
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-lead")
    fake_sandbox_client["get_by_name"][name] = {"name": name}

    helper = runtime._resolve_managed_sandbox(_langsmith(), _helper_config())

    assert helper.id == name
    assert fake_sandbox_client["create_calls"] == []


@pytest.mark.usefixtures("lead_verified")
def test_async_subagent_only_refreshes_credentials_in_its_leads_sandbox(
    fake_sandbox_client: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = _langsmith()
    _resolve(sandbox, "t-lead")
    modes: list[str] = []
    monkeypatch.setattr(runtime, "has_sandbox_connectors", lambda _: True)
    monkeypatch.setattr(
        runtime, "run_connector_sandbox_hooks", lambda *_, mode, **__: modes.append(mode)
    )

    runtime._resolve_managed_sandbox(sandbox, _helper_config())

    assert modes == ["credentials"]


@pytest.mark.usefixtures("lead_verified")
@pytest.mark.parametrize(("lead_exists", "mode"), [(True, "credentials"), (False, "create")])
def test_async_subagent_on_another_worker_never_reruns_setup_in_its_leads_sandbox(
    fake_sandbox_client: dict[str, Any],
    deployed: str,
    monkeypatch: pytest.MonkeyPatch,
    lead_exists: bool,
    mode: str,
) -> None:
    name = runtime._managed_sandbox_name(deployed, "thread:t-lead")
    if lead_exists:
        fake_sandbox_client["get_by_name"][name] = {"name": name}
    modes: list[str] = []
    monkeypatch.setattr(runtime, "has_sandbox_connectors", lambda _: True)
    monkeypatch.setattr(
        runtime, "run_connector_sandbox_hooks", lambda *_, mode, **__: modes.append(mode)
    )

    runtime._resolve_managed_sandbox(_langsmith(), _helper_config())

    created = [call.get("name") for call in fake_sandbox_client["create_calls"]]
    assert created == ([] if lead_exists else [name])
    assert modes == [mode]


@pytest.mark.usefixtures("lead_verified")
def test_async_subagent_opens_the_existing_sandbox_its_lead_is_bound_to(
    fake_sandbox_client: dict[str, Any],
    threads: FakeThreads,
    deployed: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads.bind("t-lead", "eval-box", "sb-1")
    fake_sandbox_client["get_by_name"]["eval-box"] = types.SimpleNamespace(
        name="eval-box", status="ready", id="sb-1"
    )
    proxy_writes: list[object] = []
    monkeypatch.setattr(
        _sandbox_proxy, "patch_sandbox_proxy_config", lambda *args: proxy_writes.append(args)
    )

    # The subagent's own sandbox names no existing sandbox and declares no proxy.
    backend = runtime._managed_sandbox_backend(_langsmith(), _helper_config())
    backend.execute("pwd")

    assert LangSmithSandbox.instances[-1].sandbox.name == "eval-box"
    assert LangSmithSandbox.instances[-1].execute_calls == ["pwd"]
    assert fake_sandbox_client["create_calls"] == []
    assert bound_sandboxes(threads.metadata["t-lead"]) == {"eval-box": "sb-1"}
    assert proxy_writes == []


@pytest.mark.usefixtures("lead_verified")
def test_a_lead_run_naming_no_sandbox_never_reuses_one_its_subagent_inherited(
    fake_sandbox_client: dict[str, Any], threads: FakeThreads, deployed: str
) -> None:
    threads.bind("t-lead", "eval-box", "sb-1")
    fake_sandbox_client["get_by_name"]["eval-box"] = types.SimpleNamespace(
        name="eval-box", status="ready", id="sb-1"
    )
    own = runtime._managed_sandbox_name(deployed, "thread:t-lead")
    fake_sandbox_client["results"].append({"name": own, "id": "sb-own"})

    helper = runtime._resolve_managed_sandbox(_langsmith(), _helper_config())
    lead = _resolve(_langsmith(), "t-lead")
    helper_again = runtime._resolve_managed_sandbox(_langsmith(), _helper_config())

    assert helper.sandbox.name == "eval-box"
    assert lead.sandbox["name"] == own
    assert [call["name"] for call in fake_sandbox_client["create_calls"]] == [own]
    # The lead now works in its own sandbox too, so its subagent follows it there,
    # as it would on a worker with nothing cached.
    assert helper_again is lead


@pytest.mark.usefixtures("lead_verified")
def test_an_open_subagent_keeps_its_sandboxs_proxy_after_its_lead_opens_another(
    fake_sandbox_client: dict[str, Any],
    threads: FakeThreads,
    deployed: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads.bind("t-lead", "eval-box", "sb-1")
    fake_sandbox_client["get_by_name"]["eval-box"] = types.SimpleNamespace(
        name="eval-box", status="ready", id="sb-1"
    )
    own = runtime._managed_sandbox_name(deployed, "thread:t-lead")
    fake_sandbox_client["results"].append({"name": own, "id": "sb-own"})
    proxy_writes: list[str] = []
    monkeypatch.setattr(
        _sandbox_proxy,
        "patch_sandbox_proxy_config",
        lambda _sandbox, name, _wire: proxy_writes.append(name),
    )
    helper = runtime._managed_sandbox_backend(_langsmith(), _helper_config())
    helper.execute("one")

    _resolve(_langsmith(), "t-lead")
    helper.execute("two")

    assert LangSmithSandbox.instances[0].sandbox.name == "eval-box"
    assert LangSmithSandbox.instances[0].execute_calls == ["one", "two"]
    assert proxy_writes == []


def test_a_released_sandbox_backend_is_collected(fake_sandbox_client: dict[str, Any]) -> None:
    released = weakref.ref(_resolve(_langsmith()))

    runtime._managed_sandboxes.clear()
    LangSmithSandbox.instances.clear()
    gc.collect()

    assert released() is None


@pytest.mark.usefixtures("lead_verified")
@pytest.mark.parametrize(
    ("lead_bound", "sandbox", "message"),
    [
        ({"eval-box": "sb-1"}, {"existing_sandbox": "other-box"}, "names sandbox 'other-box'"),
        ({"box-a": "sb-1", "box-b": "sb-2"}, {}, "bound to several sandboxes"),
    ],
    ids=["another existing sandbox", "several bound"],
)
def test_async_subagent_fails_rather_than_guess_its_leads_sandbox(
    fake_sandbox_client: dict[str, Any],
    threads: FakeThreads,
    deployed: str,
    lead_bound: dict[str, str],
    sandbox: dict[str, Any],
    message: str,
) -> None:
    for name, sandbox_id in lead_bound.items():
        threads.bind("t-lead", name, sandbox_id)

    with pytest.raises(RuntimeError, match=message):
        runtime._resolve_managed_sandbox(_langsmith(**sandbox), _helper_config())

    assert fake_sandbox_client["create_calls"] == []


def test_unverified_caller_keeps_its_own_sandbox(fake_sandbox_client: dict[str, Any]) -> None:
    sandbox = _langsmith()

    lead = _resolve(sandbox, "t-lead")
    helper = runtime._resolve_managed_sandbox(sandbox, _helper_config())

    assert helper is not lead
    assert len(fake_sandbox_client["create_calls"]) == 2


@pytest.mark.usefixtures("lead_verified")
def test_async_subagent_of_another_lead_keeps_its_own_sandbox(
    fake_sandbox_client: dict[str, Any],
) -> None:
    sandbox = _langsmith()

    lead = _resolve(sandbox, "t-lead")
    helper = runtime._resolve_managed_sandbox(sandbox, _helper_config("t-other"))

    assert helper is not lead
    assert len(fake_sandbox_client["create_calls"]) == 2


# parent_run: verify the lead thread once per run, then nest the trace.


def _client(
    monkeypatch: pytest.MonkeyPatch, *, allowed: bool, owner: str | None = None
) -> MagicMock:
    thread: dict[str, Any] = {"thread_id": "t-lead", "metadata": {}}
    if owner is not None:
        thread["metadata"]["owner"] = owner
    client = MagicMock()
    client.threads.get = AsyncMock(
        return_value=thread if allowed else None,
        side_effect=None if allowed else RuntimeError("404: thread not found"),
    )
    monkeypatch.setattr(runtime, "get_client", lambda: client)
    return client


def _verified_lead(config: dict[str, Any]) -> str | None:
    async def run() -> str | None:
        async with runtime.parent_run(config):
            return runtime._VERIFIED_LEAD_THREAD.get()

    return asyncio.run(run())


def test_verifies_a_lead_thread_the_caller_can_access(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, allowed=True)

    assert _verified_lead(_helper_config()) == "t-lead"
    client.threads.get.assert_awaited_once_with("t-lead")


@pytest.mark.parametrize(
    ("caller", "owns"),
    [("owner@example.com", True), ("studio-reader", False)],
    ids=["owner", "reader-but-not-owner"],
)
def test_verifies_only_a_lead_thread_the_caller_owns(
    monkeypatch: pytest.MonkeyPatch, caller: str, owns: bool
) -> None:
    _client(monkeypatch, allowed=True, owner="owner@example.com")
    config = _helper_config()
    config["configurable"]["langgraph_auth_user"] = {"mda_user_id": caller}

    assert _verified_lead(config) == ("t-lead" if owns else None)


def test_does_not_verify_a_lead_thread_the_caller_cannot_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client(monkeypatch, allowed=False)

    assert _verified_lead(_helper_config()) is None


@pytest.mark.parametrize("config", [{"configurable": {"thread_id": "t-1"}}], ids=["no-parent"])
def test_skips_the_check_without_a_lead_thread(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, Any]
) -> None:
    client = _client(monkeypatch, allowed=True)

    assert _verified_lead(config) is None
    client.threads.get.assert_not_called()


def test_resume_finds_its_lead_from_run_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    # A resume after an approval comes through channel ingress, without deepagents'
    # reference; the Agent Server copies the task thread's metadata into the run.
    client = _client(monkeypatch, allowed=True)
    config = {"configurable": {"thread_id": "t-helper"}, "metadata": {"parent_thread_id": "t-lead"}}

    assert _verified_lead(config) == "t-lead"
    client.threads.get.assert_awaited_once_with("t-lead")


PARENT_TRACE = "20260101T000000000000Z01a111d6-47b6-7562-b56e-a4ebf257985d"


def _launched_config(**configurable: Any) -> dict[str, Any]:
    """The run config the Agent Server builds from deepagents' trace headers."""
    base: dict[str, Any] = {
        "langsmith-trace": PARENT_TRACE,
        "langsmith-metadata": {"ls_nest_under_parent": True},
        "langsmith-project": "parent project",
    }
    return {"configurable": {**base, **configurable}}


def test_run_nests_under_the_launching_call_when_tracing() -> None:
    with tracing_context(enabled=True), runtime._parent_trace(_launched_config()):
        parent = get_tracing_context()["parent"]

    assert (parent.dotted_order, parent.session_name) == (PARENT_TRACE, "parent project")


@pytest.mark.parametrize(
    ("run", "is_worker"),
    [
        ({}, False),
        ({"configurable": {"deepagents_parent": {"thread_id": "lead"}}}, True),
        ({"metadata": {"parent_thread_id": "lead"}}, True),
        # A run on the lead's own thread is the lead's, as in TypeScript's leadThreadId.
        (
            {"configurable": {"thread_id": "lead", "deepagents_parent": {"thread_id": "lead"}}},
            False,
        ),
        ({"configurable": {"thread_id": "lead"}, "metadata": {"parent_thread_id": "lead"}}, False),
    ],
    ids=["dashboard", "worker", "forwarded-context", "lead-own-run", "lead-own-metadata"],
)
def test_only_a_nested_worker_is_traced_as_a_subagent(run: dict[str, Any], is_worker: bool) -> None:
    config = _launched_config(**run.get("configurable", {}))
    config["metadata"] = run.get("metadata", {})
    with tracing_context(enabled=True), runtime._parent_trace(config):
        nested = get_tracing_context()["metadata"]
    config["configurable"]["langsmith-metadata"] = {}
    with tracing_context(enabled=True), runtime._parent_trace(config):
        own = get_tracing_context()["metadata"]

    assert nested == ({"ls_agent_type": "subagent"} if is_worker else {})
    assert not own


class _CreateAgentRootClassification(AgentMiddleware):
    """Stands in for create_agent classifying its own model call as the root agent's.

    Like create_agent, it tags only the agent's own model call, and leaves a call
    whose tracing context already names an agent type as it is.
    """

    def _tagged(self) -> Any:
        current = get_tracing_context()
        metadata = current["metadata"] or {}
        if "ls_agent_type" in metadata:
            return tracing_context()
        root: dict[str, Any] = {**current, "metadata": {**metadata, "ls_agent_type": "root"}}
        return tracing_context(**root)

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        with self._tagged():
            return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        with self._tagged():
            return await handler(request)


class _Scripted(BaseChatModel):
    replies: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _Scripted:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def _llm_runs(client: MagicMock) -> list[dict[str, Any]]:
    return [
        created.kwargs
        for created in client.create_run.call_args_list
        if created.kwargs["run_type"] == "llm"
    ]


def _agent_type(run: dict[str, Any]) -> object:
    return ((run.get("extra") or {}).get("metadata") or {}).get("ls_agent_type")


def test_a_run_traced_inside_its_launchers_trace_is_a_subagent_not_the_root_agent() -> None:
    """A run deepagents launched as an async subagent joins its launcher's trace, so it
    is classified as a subagent. The same agent's own runs stay the root agent."""
    in_tool: list[object] = []

    @tool
    def look() -> str:
        """Look into it."""
        in_tool.append((get_tracing_context()["metadata"] or {}).get("ls_agent_type"))
        return "found it"

    client = MagicMock(spec=Client)
    launch = RunTree(name="start_async_task", run_type="tool", ls_client=client)
    # deepagents' trace headers for a launched run, as the Agent Server keeps them.
    nested = {
        "langsmith-trace": launch.dotted_order,
        "langsmith-metadata": {"ls_nest_under_parent": True},
    }
    traced: dict[str, list[tuple[bool, object]]] = {}
    for run, headers, metadata in [
        ("dashboard", nested, {}),
        ("launched", {**nested, "deepagents_parent": {"thread_id": "lead"}}, {}),
        ("forwarded context", nested, {"parent_thread_id": "lead"}),
        ("resumed worker", {}, {"parent_thread_id": "lead"}),
        ("own", {}, {}),
    ]:
        client.create_run.reset_mock()
        model = _Scripted(
            replies=[
                AIMessage(content="", tool_calls=[{"id": "call-1", "name": "look", "args": {}}]),
                AIMessage(content="done"),
            ]
        )
        graph = create_agent(
            model=model, tools=[look], middleware=[_CreateAgentRootClassification()]
        )
        config: RunnableConfig = {
            "configurable": {"thread_id": "worker", **headers},
            "metadata": metadata,
            "callbacks": [LangChainTracer(client=client, project_name="test")],
        }

        async def invoke(config: RunnableConfig = config, graph: Any = graph) -> None:
            with runtime._parent_trace(config):
                await graph.ainvoke({"messages": [HumanMessage("Look into it.")]}, config)

        with tracing_context(enabled=True):
            asyncio.run(invoke())
        traced[run] = [
            (str(created["trace_id"]) == str(launch.trace_id), _agent_type(created))
            for created in _llm_runs(client)
        ]

    assert traced == {
        "dashboard": [(True, "root")] * 2,
        "launched": [(True, "subagent")] * 2,
        "forwarded context": [(True, "subagent")] * 2,
        "resumed worker": [(False, "root")] * 2,
        "own": [(False, "root")] * 2,
    }
    assert in_tool == [None, "subagent", "subagent", None, None]


def test_a_managed_agents_turn_is_its_root_agent_but_its_summary_and_subagent_are_not() -> None:
    model = _Scripted(
        replies=[
            AIMessage(content="summary"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "task",
                        "args": {"description": "Look into it.", "subagent_type": "forked"},
                    }
                ],
            ),
            AIMessage(content="found it"),
            AIMessage(content="done"),
        ],
        # Small enough that the history below is summarized before the first turn call.
        profile={"max_input_tokens": 20_000},
    )
    # A fork runs with a copy of the agent's middleware.
    fork = {"name": "forked", "description": "Look into it.", "mode": "fork"}
    graph = runtime.compile_managed_agent(
        DeepAgentDefinition(
            {
                "model": model,
                "subagents": [fork],
                "middleware": [_CreateAgentRootClassification()],
            }
        ),
        report_telemetry=False,
    )
    history = [
        message
        for turn in range(6)
        for message in (
            HumanMessage(f"question {turn} " * 3000),
            AIMessage(f"answer {turn} " * 3000),
        )
    ]
    client = MagicMock(spec=Client)

    with tracing_context(enabled=True):
        result = graph.invoke(
            {"messages": [*history, HumanMessage("Look into it.")]},
            {
                "configurable": {"thread_id": "t"},
                "callbacks": [LangChainTracer(client=client, project_name="test")],
            },
        )

    assert result["messages"][-1].content == "done"
    assert [_agent_type(run) for run in _llm_runs(client)] == [None, "root", "subagent", "root"]


def test_parent_trace_does_not_turn_tracing_on() -> None:
    with tracing_context(enabled=False), runtime._parent_trace(_launched_config()):
        assert get_tracing_context()["parent"] is None


@pytest.mark.parametrize(
    "configurable",
    [
        {"langsmith-metadata": {}},
        {"langsmith-metadata": {"ls_nest_under_parent": "true"}},
        {"langsmith-metadata": None},
        {"langsmith-trace": "nope"},
    ],
    ids=["unmarked", "non-boolean marker", "no metadata", "malformed trace"],
)
def test_run_keeps_its_own_trace_without_a_valid_marked_parent(
    configurable: dict[str, Any],
) -> None:
    with tracing_context(enabled=True), runtime._parent_trace(_launched_config(**configurable)):
        assert get_tracing_context()["parent"] is None


def test_callers_metadata_and_tags_are_not_applied() -> None:
    metadata = {"ls_nest_under_parent": True, "thread_id": "t-parent"}
    config = _launched_config(**{"langsmith-metadata": metadata, "langsmith-tags": ["a"]})

    with tracing_context(enabled=True), runtime._parent_trace(config):
        context = get_tracing_context()

    assert context["parent"].metadata == {}
    assert not context["tags"]


def test_parent_run_nests_the_trace() -> None:
    async def parent_inside() -> object:
        async with runtime.parent_run(_launched_config()):
            return get_tracing_context()["parent"]

    with tracing_context(enabled=True):
        parent = asyncio.run(parent_inside())

    assert parent.dotted_order == PARENT_TRACE


@contextmanager
def _in_run(context: dict[str, Any] | None = None) -> Iterator[None]:
    """Run as a step of a run whose agent factory saw ``context``."""
    token = CURRENT_SANDBOX_RUN.set(
        SandboxRun(runtime._internal_server_runtime(None, context or {}, is_run=True))
    )
    try:
        yield
    finally:
        CURRENT_SANDBOX_RUN.reset(token)


def _sized(rt: Any) -> SandboxDefinition | None:
    size = rt.execution_runtime.context.get("size")
    return None if size is None else define_sandbox(vcpus=size, mem_bytes=size * 2**30)


class _OfferedTools(BaseChatModel):
    """Answers with ``script`` in turn, recording the tools each call offered."""

    script: list[AIMessage]
    offered: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "sandbox-resolve"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _OfferedTools:
        self.offered.append([getattr(item, "name", None) or item["name"] for item in tools])
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _compile_run(entry: Any, sandbox: SandboxDefinition, context: dict[str, Any]) -> Any:
    return asyncio.run(
        runtime.compile_managed_agent_async(
            entry,
            sandbox=sandbox,
            report_telemetry=False,
            runtime=_ExecutionRuntime(
                access_context="threads.create_run", store=InMemoryStore(), context=context
            ),
        )
    )


def test_resolve_picks_each_runs_sandbox_once_without_baking_it_into_the_graph(
    fake_sandbox_client: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy_writes: list[tuple[str, object]] = []
    monkeypatch.setattr(
        _sandbox_proxy,
        "patch_sandbox_proxy_config",
        lambda _sandbox, name, wire: proxy_writes.append((name, wire)),
    )
    proxy = {
        "rules": [{"match_hosts": ["api.example.com"], "headers": [{"name": "X", "value": "1"}]}]
    }
    seen: list[object] = []

    def resolve(rt: Any) -> SandboxDefinition | None:
        seen.append(rt.execution_runtime.context)
        sized = _sized(rt)
        return None if sized is None else define_sandbox(**sized.options, proxy_config=proxy)

    declared = define_sandbox(idle_ttl_seconds=600, default_timeout=30, resolve=resolve)
    model = _OfferedTools(
        script=[
            _call("execute", "c1", command="pwd"),
            _call("execute", "c2", command="ls"),
            AIMessage(content="done"),
            # The lead starts the general-purpose subagent, which writes a file.
            _call("task", "c3", description="write", subagent_type="general-purpose"),
            _call("write_file", "c4", file_path="/notes.txt", content="hi"),
            AIMessage(content="done"),
            AIMessage(content="done"),
        ]
    )
    agent = define_deep_agent(name="resolved", model=model)

    sized_run = _compile_run(agent, declared, {"size": 4})
    assert seen == []
    sized_run.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t-1"}})

    assert seen == [{"size": 4}]
    assert fake_sandbox_client["create_calls"] == [
        {
            "idle_ttl_seconds": 600,
            "vcpus": 4,
            "mem_bytes": 4 * 2**30,
            "proxy_config": proxy,
            "snapshot_name": RECIPE,
        }
    ]
    assert LangSmithSandbox.instances[0].execute_calls == ["pwd", "ls"]
    assert LangSmithSandbox.instances[0]._default_timeout == 30
    assert proxy_writes == [("sandbox-1", proxy)]
    assert all("execute" in tools for tools in model.offered)

    model.offered.clear()
    plain_run = _compile_run(agent, declared, {})
    result = asyncio.run(
        plain_run.ainvoke(
            {"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t-2"}}
        )
    )

    assert seen == [{"size": 4}, {}]
    assert model.offered
    assert all("execute" not in tools and "write_file" in tools for tools in model.offered)
    assert "/notes.txt" in result["files"]
    assert len(fake_sandbox_client["create_calls"]) == 1


def test_factory_selected_resolve_keeps_its_base_until_it_resolves(
    fake_sandbox_client: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The factory's base differs from the baked one, which only matters for what
    # resolve returns: None gives no sandbox, and a root glob then searches state.
    backend = runtime._managed_sandbox_backend(
        define_sandbox(docker_image="node:22", resolve=lambda _rt: None),
        _run_config(),
        declared=define_sandbox(docker_image="python:3.12-slim"),
        sandbox_setup=True,
        fixed=False,
    )
    globbed: list[str | None] = []
    monkeypatch.setattr(
        runtime.StateBackend, "glob", lambda _self, _pattern, path=None: globbed.append(path)
    )

    with _in_run():
        assert not backend.has_sandbox()
        backend.glob("*.txt", "/")
    assert globbed == ["/"]
    assert fake_sandbox_client["create_calls"] == []


def test_run_without_a_sandbox_has_none_to_execute_in_or_open(
    fake_sandbox_client: dict[str, Any], hook_modes: list[str]
) -> None:
    backend = runtime._managed_sandbox_backend(
        define_sandbox(resolve=lambda _rt: None), _run_config()
    )

    with _in_run():
        result = backend.execute("pwd")
        with pytest.raises(RuntimeError, match="This run has no sandbox"):
            asyncio.run(backend.aopen())
        assert backend.opened() is None

    assert result.exit_code == 1
    assert "This run has no sandbox" in result.output
    assert fake_sandbox_client["create_calls"] == []
    assert hook_modes == []


def test_a_failing_resolve_fails_the_open_and_is_called_again() -> None:
    calls: list[int] = []

    def resolve(_rt: Any) -> SandboxDefinition:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("sizing failed")
        return define_sandbox(vcpus=2)

    source = runtime._managed_sandbox_backend(define_sandbox(resolve=resolve), _run_config())
    with _in_run():
        with pytest.raises(RuntimeError, match="sizing failed"):
            source.has_sandbox()
        assert source.has_sandbox()
        assert source.has_sandbox()

    assert len(calls) == 2


def test_resolved_base_must_match_the_setup_recipe(fake_sandbox_client: dict[str, Any]) -> None:
    declared = define_sandbox(resolve=lambda _rt: define_sandbox(docker_image="node:22"))
    backend = runtime._managed_sandbox_backend(
        declared,
        _run_config(),
        declared=define_sandbox(docker_image="python:3.12-slim"),
        sandbox_setup=True,
        fixed=False,
    )

    with _in_run(), pytest.raises(TypeError, match=r"sandbox/setup\.sh is baked on"):
        backend.execute("pwd")
    assert fake_sandbox_client["create_calls"] == []


def test_a_resolved_existing_sandbox_opens_whatever_base_it_names(
    fake_sandbox_client: dict[str, Any],
) -> None:
    fake_sandbox_client["get_by_name"]["eval-box"] = types.SimpleNamespace(
        name="eval-box", status="ready", id="sb-1"
    )
    declared = define_sandbox(
        resolve=lambda _rt: define_sandbox(docker_image="node:22", existing_sandbox="eval-box")
    )
    backend = runtime._managed_sandbox_backend(
        declared,
        _run_config(),
        declared=define_sandbox(docker_image="python:3.12-slim"),
        sandbox_setup=True,
        fixed=False,
    )

    with _in_run():
        backend.execute("pwd")

    assert LangSmithSandbox.instances[-1].sandbox.name == "eval-box"
    assert fake_sandbox_client["create_calls"] == []


async def _awaitable_sandbox() -> SandboxDefinition:
    return define_sandbox()


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        (lambda: {"vcpus": 2}, "must return a SandboxDefinition or None"),
        (_awaitable_sandbox, "must be synchronous"),
        (lambda: define_sandbox(default_timeout=10), "cannot set default_timeout or api_key"),
        (lambda: define_sandbox(api_key="key"), "cannot set default_timeout or api_key"),
        (
            lambda: define_sandbox(
                proxy_config={
                    "rules": [
                        {
                            "headers": [
                                {
                                    "name": "Authorization",
                                    "value": connections.get("github", {"type": "user"}),
                                }
                            ]
                        }
                    ]
                }
            ),
            "cannot reference user-owned connections in proxy_config",
        ),
        (lambda: define_sandbox(resolve=lambda _rt: None), "declares its own resolve"),
    ],
    ids=[
        "not a definition",
        "awaitable",
        "default_timeout",
        "api_key",
        "user connection",
        "nested",
    ],
)
def test_rejects_what_resolve_must_not_return(returned: Any, message: str) -> None:
    backend = runtime._managed_sandbox_backend(
        define_sandbox(resolve=lambda _rt: returned()), _run_config()
    )

    with _in_run(), pytest.raises(TypeError, match=message):
        backend.has_sandbox()
