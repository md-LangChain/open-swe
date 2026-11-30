"""Per-run state on cached graphs: RunLocal and the stores that use it."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.runnables.config import var_child_runnable_config

from managed_deepagents import _credential_gate, _run_local, _sandbox_proxy
from managed_deepagents._credential_gate import _CredentialGateMiddleware
from managed_deepagents._run_local import RunLocal
from managed_deepagents._sandbox_proxy import SandboxProxyConfigSync
from managed_deepagents.runtime import _RunScopedBackend


@contextmanager
def approved_as(user_id: str) -> Iterator[None]:
    from managed_deepagents._memory.user_memory import APPROVED_USER  # noqa: PLC0415

    token = APPROVED_USER.set(user_id)
    try:
        yield
    finally:
        APPROVED_USER.reset(token)


@contextmanager
def in_run(run_id: str) -> Iterator[None]:
    token = var_child_runnable_config.set({"metadata": {"run_id": run_id}})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def test_each_run_gets_its_own_value_and_calls_outside_a_run_share_one() -> None:
    local: RunLocal[list[str]] = RunLocal(list)

    with in_run("a"):
        local.get().append("a")
        assert local.get() == ["a"]
    with in_run("b"):
        assert local.get() == []
    assert local.get() is local.get()
    with in_run("a"):
        assert local.get() == ["a"]


def test_the_first_run_adopts_the_given_value() -> None:
    made: list[object] = []
    compiled = object()
    local: RunLocal[object] = RunLocal(lambda: made.append(1) or object(), first=compiled)

    with in_run("a"):
        assert local.get() is compiled
    with in_run("b"):
        assert local.get() is not compiled

    assert len(made) == 1


def test_old_runs_are_dropped_past_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_run_local, "RUNS_KEPT", 2)
    local: RunLocal[list[str]] = RunLocal(list)
    for run_id in ("a", "b", "c"):
        with in_run(run_id):
            local.get().append(run_id)

    with in_run("a"):
        assert local.get() == []  # dropped, so a fresh value
    with in_run("c"):
        assert local.get() == ["c"]


def test_clear_forgets_only_the_current_run() -> None:
    local: RunLocal[list[str]] = RunLocal(list)
    with in_run("a"):
        local.get().append("a")
    with in_run("b"):
        local.get().append("b")
        local.clear()
        assert local.get() == []
    with in_run("a"):
        assert local.get() == ["a"]


class _Snapshot:
    """A stand-in Context Hub backend: copies the remote repo when opened."""

    def __init__(self, remote: dict[str, str]) -> None:
        self.files = dict(remote)

    def read(self, path: str) -> str:
        return self.files.get(path, "")


def test_each_run_sees_hub_writes_made_since_the_graph_was_compiled() -> None:
    """Setup: the remote repo holds v1 when the graph compiles.
    Action: another writer changes the file to v2, then a second run reads it.
    Expected: the first run keeps the compile-time backend (one open in total for
    an uncached graph), and the second run opens its own and sees v2.
    """
    remote = {"/memories/agent/AGENTS.md": "v1"}
    opened: list[_Snapshot] = []

    def open_backend() -> _Snapshot:
        backend = _Snapshot(remote)
        opened.append(backend)
        return backend

    compiled = _Snapshot(remote)
    live = _RunScopedBackend(compiled, open_backend)  # type: ignore[arg-type]

    assert live.read("/memories/agent/AGENTS.md") == "v1"  # the compile itself
    with in_run("a"):
        assert live.read("/memories/agent/AGENTS.md") == "v1"
    assert opened == []  # run a adopted the compile-time backend

    remote["/memories/agent/AGENTS.md"] = "v2"
    with in_run("b"):
        assert live.read("/memories/agent/AGENTS.md") == "v2"
        assert live.read("/memories/agent/AGENTS.md") == "v2"
    assert len(opened) == 1


def test_each_run_applies_its_own_proxy_config_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup: one memo shared by every run on a cached graph.
    Action: run a syncs twice; run b syncs the same config to the same box.
    Expected: a applies once; b applies again, since another writer may have
    changed the box since a did.
    """
    patched: list[str] = []
    monkeypatch.setattr(
        _sandbox_proxy,
        "patch_sandbox_proxy_config",
        lambda _sandbox, name, _wire: patched.append(name),
    )
    sync = SandboxProxyConfigSync()
    sandbox = SimpleNamespace(options={})

    with in_run("a"):
        asyncio.run(sync.sync(sandbox, "box", None))  # type: ignore[arg-type]
        asyncio.run(sync.sync(sandbox, "box", None))  # type: ignore[arg-type]
    with in_run("b"):
        asyncio.run(sync.sync(sandbox, "box", None))  # type: ignore[arg-type]

    assert patched == ["box", "box"]


def test_concurrent_runs_keep_their_own_loaded_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup: one credential gate instance serving two runs, as on a cached graph.
    Action: interleave tool loads and a new turn's reset between runs a and b.
    Expected: each run loads once; b's reset does not drop a's tools.
    """
    loads: list[str] = []
    caller = SimpleNamespace(context=SimpleNamespace(principal_id="p-1"))
    monkeypatch.setattr(_credential_gate, "_auth_context", lambda _runtime: caller)
    monkeypatch.setattr(_credential_gate, "_consumer_credentials", lambda *_args: [])
    monkeypatch.setattr(_credential_gate, "resolve_user_connection_grants", lambda *_a, **_k: None)
    monkeypatch.setattr(_credential_gate, "AgentAuth", lambda _context: None)

    def load_all(_consumers: Any, _context: Any) -> list[Any]:
        loads.append("load")
        return []

    monkeypatch.setattr(_credential_gate, "_load_all", load_all)
    gate = _CredentialGateMiddleware([])

    def tools(run_id: str) -> None:
        with in_run(run_id):
            gate._tools(SimpleNamespace(execution_info=SimpleNamespace(run_id=run_id)))

    tools("a")
    with in_run("b"):
        gate._runs.clear()
    tools("b")
    tools("a")
    tools("b")

    assert loads == ["load", "load"]


def test_user_memory_reaches_only_the_user_each_call_was_approved_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Setup: one user-memory backend shared by every run, as on a cached graph.
    Action: calls approved for alice, then bob, read as their own caller; then a
    caller other than the approved one reads, and a call with no approved user.
    Expected: each call opens its own user's repo; the others are refused.
    """
    from managed_deepagents._memory import user_memory  # noqa: PLC0415

    caller = {"id": "alice"}
    monkeypatch.setattr(
        user_memory,
        "resolve_user_memory_principal",
        lambda _configurable: SimpleNamespace(id=caller["id"]),
    )
    backend = user_memory.UserMemoryBackend(
        deploy_handle="agent", filesystem_root=str(tmp_path), run_config=None
    )

    with approved_as("alice"):
        alice_repo = backend._repo_handle()
    caller["id"] = "bob"
    with approved_as("bob"):
        bob_repo = backend._repo_handle()
    assert alice_repo != bob_repo

    with approved_as("alice"), pytest.raises(ValueError, match="allowed caller"):
        backend._repo_handle()  # bob calling in alice's run
    with pytest.raises(ValueError, match="allowed caller"):
        backend._repo_handle()
