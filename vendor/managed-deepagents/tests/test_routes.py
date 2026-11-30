from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.context_hub import ContextHubBackend
from langsmith.schemas import FileEntry

from managed_deepagents import define_deep_agent, runtime
from managed_deepagents._memory.mounts import ManagedCompositeBackend, managed_context_backend
from managed_deepagents._routes import mount_routes


def test_define_deep_agent_keeps_routes_on_config(tmp_path: Path) -> None:
    documents = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    agent = define_deep_agent(name="a", routes={"/documents/": documents})

    assert agent.config["routes"] == {"/documents/": documents}


@pytest.mark.parametrize(
    "prefix",
    ["/", "/memories/", "/memories/agent/", "/skills/", "/skills/x/", "/instructions.md/"],
)
def test_define_deep_agent_rejects_routes_over_managed_mounts(prefix: str) -> None:
    with pytest.raises(ValueError, match=r"MDA mounts itself|absolute directory prefix"):
        define_deep_agent(name="a", routes={prefix: StateBackend()})


@pytest.mark.parametrize("prefix", ["documents/", "/documents", "/a/../b/", "/./", "/a//b/"])
def test_define_deep_agent_rejects_invalid_route_prefixes(prefix: str) -> None:
    with pytest.raises(ValueError, match="absolute directory prefix"):
        define_deep_agent(name="a", routes={prefix: StateBackend()})


def test_define_deep_agent_rejects_non_backend_routes() -> None:
    with pytest.raises(TypeError, match="Deep Agents backend"):
        define_deep_agent(name="a", routes={"/documents/": object()})  # type: ignore[dict-item]


def test_routes_join_the_managed_composite(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("hello")
    snapshot = SimpleNamespace(
        files={"instructions.md": FileEntry(type="file", content="# Agent\n")},
        commit_hash="abc123",
    )
    hub = ContextHubBackend("-/my-agent", client=SimpleNamespace(pull_agent=lambda _: snapshot))
    sandbox = FilesystemBackend(root_dir=tmp_path / "sandbox", virtual_mode=True)
    managed = managed_context_backend(hub, sandbox, ManagedCompositeBackend, StateBackend)

    backend = mount_routes(
        managed,
        {"/documents/": FilesystemBackend(root_dir=tmp_path / "docs", virtual_mode=True)},
    )

    assert isinstance(backend, ManagedCompositeBackend)
    assert backend.default is sandbox
    assert backend.read("/documents/a.md").file_data["content"] == "hello"
    assert set(backend.routes) == {
        "/documents/",
        "/instructions.md/",
        "/skills/",
        "/memories/agent/",
        "/memories/assistant/",
        "/memories/user/",
    }


def test_routes_wrap_a_plain_backend(tmp_path: Path) -> None:
    default = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    documents = StateBackend()

    backend = mount_routes(default, {"/documents/": documents})

    assert isinstance(backend, CompositeBackend)
    assert backend.default is default
    assert backend.routes == {"/documents/": documents}


def test_compiled_agent_mounts_authored_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    class FakeAgent:
        def with_config(self, config: dict[str, object]) -> FakeAgent:
            return self

    monkeypatch.setattr(
        runtime, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or FakeAgent()
    )
    documents = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    runtime.compile_managed_agent(define_deep_agent(name="a", routes={"/documents/": documents}))

    backend = captured["backend"]
    assert "routes" not in captured
    assert isinstance(backend, CompositeBackend)
    assert backend.routes["/documents/"] is documents
