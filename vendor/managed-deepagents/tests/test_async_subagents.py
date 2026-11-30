"""Async subagents: specs marked `"async": True` that MDA builds as their own graph."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

from managed_deepagents import connections, define_deep_agent, runtime
from managed_deepagents._async_subagents import (
    GENERAL_PURPOSE,
    SUBAGENT_SKILLS_KEY,
    async_subagent_definition,
    with_async_general_purpose,
)
from managed_deepagents._connector import Connector
from managed_deepagents._connectors.mcp import McpServersDefinition
from managed_deepagents._credential_gate import CREDENTIAL_GATE_MIDDLEWARE_NAME
from managed_deepagents.define_deep_agent import DeepAgentDefinition

if TYPE_CHECKING:
    from managed_deepagents.define_deep_agent import ManagedAsyncSubAgent

RESEARCHER = {
    "name": "researcher",
    "description": "Researches a topic.",
    "system_prompt": "Research the request.",
    "async": True,
}
HELPER = {"name": "helper", "description": "Helps.", "system_prompt": "Help."}
GRAPHS = {"researcher": "lead--researcher"}


def _compile(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, object], **kwargs: Any
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class FakeAgent:
        def with_config(self, _config: dict[str, Any]) -> FakeAgent:
            return self

    monkeypatch.setattr(
        runtime, "create_deep_agent", lambda **kw: captured.update(kw) or FakeAgent()
    )
    asyncio.run(
        runtime.compile_managed_agent_async(
            DeepAgentDefinition({"name": "lead", **config}),
            run_context={},
            report_telemetry=False,
            **kwargs,
        )
    )
    return captured


def test_lead_launches_async_subagent_on_its_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _compile(
        monkeypatch, {"subagents": [RESEARCHER, HELPER]}, async_subagent_graphs=GRAPHS
    )

    researcher, helper = captured["subagents"]
    assert researcher == {
        "name": "researcher",
        "description": "Researches a topic.",
        "graph_id": "lead--researcher",
    }
    assert helper["name"] == "helper"


@pytest.mark.parametrize("strategy", ["interrupt", "enqueue"])
def test_async_subagent_keeps_its_update_strategy(
    monkeypatch: pytest.MonkeyPatch, strategy: Literal["interrupt", "enqueue"]
) -> None:
    worker: ManagedAsyncSubAgent = {
        "name": "researcher",
        "description": "Researches a topic.",
        "system_prompt": "Research the request.",
        "async": True,
        "update_strategy": strategy,
    }
    agent = define_deep_agent(name="lead", subagents=[worker])

    captured = _compile(monkeypatch, agent.config, async_subagent_graphs=GRAPHS)

    (researcher,) = captured["subagents"]
    assert researcher["update_strategy"] == strategy


def test_async_subagent_keeps_its_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    hook = "https://app.example.com/webhooks/subagent-finished"
    captured = _compile(
        monkeypatch,
        {"subagents": [{**RESEARCHER, "webhook": hook}]},
        async_subagent_graphs=GRAPHS,
    )

    (researcher,) = captured["subagents"]
    assert researcher["webhook"] == hook


def test_async_subagent_keeps_its_notify_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _compile(
        monkeypatch,
        {"subagents": [{**RESEARCHER, "notify_parent": False}]},
        async_subagent_graphs=GRAPHS,
    )

    (researcher,) = captured["subagents"]
    assert researcher["notify_parent"] is False


@pytest.mark.parametrize("mode", ["isolated", "fork"])
def test_async_subagent_keeps_its_mode(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    captured = _compile(
        monkeypatch, {"subagents": [{**RESEARCHER, "mode": mode}]}, async_subagent_graphs=GRAPHS
    )

    (researcher,) = captured["subagents"]
    assert researcher["mode"] == mode


def test_async_subagent_without_a_graph_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="has no graph"):
        _compile(monkeypatch, {"subagents": [RESEARCHER]}, async_subagent_graphs={})


def _compile_for_eval(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, object], **kwargs: Any
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class FakeAgent:
        def with_config(self, _config: dict[str, Any]) -> FakeAgent:
            return self

    monkeypatch.setattr(
        runtime, "create_deep_agent", lambda **kw: captured.update(kw) or FakeAgent()
    )
    asyncio.run(
        runtime.compile_agent_factory_for_eval_async(
            DeepAgentDefinition({"name": "lead", **config}), **kwargs
        )
    )
    return captured


def test_eval_lead_launches_async_subagent_on_its_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _compile_for_eval(
        monkeypatch, {"subagents": [RESEARCHER]}, async_subagent_graphs=GRAPHS
    )

    (researcher,) = captured["subagents"]
    assert researcher["graph_id"] == "lead--researcher"


def test_eval_builds_an_async_subagent_on_the_trial_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _compile_for_eval(
        monkeypatch,
        {"model": "lead-model", "subagents": [RESEARCHER]},
        async_subagent="researcher",
        model_override="openai:trial-model",
        app_dir=str(tmp_path),
    )

    assert captured["model"] == "openai:trial-model"
    assert "subagents" not in captured
    captured["backend"].write("/answer.txt", "done")
    assert (tmp_path / "answer.txt").read_text() == "done"


def test_eval_without_async_subagent_graphs_refuses_async_subagents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="has no graph"):
        _compile_for_eval(monkeypatch, {"subagents": [RESEARCHER]})
    with pytest.raises(ValueError, match="has no graph"):
        runtime.compile_managed_agent_for_eval(
            DeepAgentDefinition({"name": "lead", "subagents": [RESEARCHER]})
        )


def test_async_subagent_inherits_unset_fields_from_the_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lead_tool = SimpleNamespace(name="lead_tool")
    captured = _compile(
        monkeypatch,
        {
            "model": "lead-model",
            "tools": [lead_tool],
            "middleware": [object()],
            "interrupt_on": {"lead_tool": True},
            "subagents": [RESEARCHER, HELPER],
        },
        async_subagent="researcher",
    )

    assert captured["model"] == "lead-model"
    assert [tool.name for tool in captured["tools"]] == ["lead_tool"]
    assert captured["interrupt_on"] == {"lead_tool": True}
    assert "subagents" not in captured
    assert captured["system_prompt"].endswith("Research the request.")
    assert not any(type(entry) is object for entry in captured["middleware"])


def test_async_subagent_does_not_get_the_leads_memory() -> None:
    lead = DeepAgentDefinition({"name": "lead", "memory": object(), "subagents": [RESEARCHER]})

    assert async_subagent_definition(lead, "researcher").config["memory"] is None


def test_async_subagent_loads_only_the_skill_sources_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    named = _compile(
        monkeypatch,
        {"subagents": [{**RESEARCHER, "skills": ["/skills/"]}]},
        async_subagent="researcher",
        has_skills=True,
    )
    unnamed = _compile(
        monkeypatch, {"subagents": [RESEARCHER]}, async_subagent="researcher", has_skills=True
    )

    assert named["skills"] == ["/skills/"]
    assert "skills" not in unnamed


def test_async_subagent_names_no_skills_mount_that_isnt_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _compile(
        monkeypatch,
        {"subagents": [{**RESEARCHER, "skills": ["/skills/"]}]},
        async_subagent="researcher",
    )

    assert "skills" not in captured


def test_async_subagent_keeps_the_leads_skills_selection() -> None:
    lead = DeepAgentDefinition({"name": "lead", "skills": ["brief"], "subagents": [RESEARCHER]})

    assert async_subagent_definition(lead, "researcher").config["skills"] == ["brief"]


def test_async_subagent_fields_override_the_lead(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _compile(
        monkeypatch,
        {
            "model": "lead-model",
            "tools": [SimpleNamespace(name="lead_tool")],
            "subagents": [{**RESEARCHER, "model": "own-model", "tools": []}],
        },
        async_subagent="researcher",
    )

    assert captured["model"] == "own-model"
    assert captured["tools"] == []


def test_unknown_async_subagent_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="is not declared"):
        _compile(monkeypatch, {"subagents": [HELPER]}, async_subagent="helper")


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({**RESEARCHER, "async": "yes"}, "must be True or False"),
        ({**RESEARCHER, "graph_id": "other"}, "cannot set `graph_id`: MDA builds"),
        ({**RESEARCHER, "skills": "/skills/"}, "list of skill source paths"),
        ({"name": "r", "system_prompt": "p", "async": True}, "requires a `description`"),
        ({**RESEARCHER, "update_strategy": "invalid"}, 'must be "interrupt" or "enqueue"'),
        ({**RESEARCHER, "update_strategy": None}, 'must be "interrupt" or "enqueue"'),
        ({**RESEARCHER, "update_strategy": []}, 'must be "interrupt" or "enqueue"'),
        ({**RESEARCHER, "webhook": 1}, "must be a URL string"),
        ({**RESEARCHER, "notify_parent": "no"}, "must be True or False"),
        ({**RESEARCHER, "mode": "copy"}, 'must be "isolated" or "fork"'),
    ],
)
def test_define_deep_agent_validates_async_subagents(spec: dict[str, object], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        define_deep_agent(name="lead", subagents=[spec])  # ty: ignore[invalid-argument-type]


# Per-subagent MCP selection.


class _RecordingMcp(McpServersDefinition):
    def __init__(self, tool: str, calls: list[str]) -> None:
        super().__init__(
            servers={
                tool: {
                    "transport": "http",
                    "url": "https://example.com/mcp",
                    "connection": connections.get(tool, {"type": "user"}),
                }
            }
        )
        self._tool = tool
        self._calls = calls

    def tools(self, _context: object = None) -> list[str]:
        self._calls.append(self._tool)
        return [self._tool]


class _OtherConnector(Connector):
    kind = "test"

    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def tools(self, _context: object = None) -> list[str]:
        self._calls.append("other")
        return ["other"]


@pytest.mark.parametrize(
    ("lead_mcp", "subagent_mcp", "expected"),
    [
        pytest.param(None, "omit", ["discovered"], id="inherits-discovered"),
        pytest.param(["lead"], "omit", ["lead"], id="inherits-lead-selection"),
        pytest.param(["lead"], ["own"], ["own"], id="replaces"),
        pytest.param(["lead"], [], [], id="empty-disables"),
        pytest.param(None, None, [], id="none-disables"),
    ],
)
def test_async_subagent_selects_its_mcp_servers(
    monkeypatch: pytest.MonkeyPatch,
    lead_mcp: list[str] | None,
    subagent_mcp: list[str] | str | None,
    expected: list[str],
) -> None:
    calls: list[str] = []
    gated: list[list[str]] = []
    servers = {name: _RecordingMcp(name, calls) for name in ("discovered", "lead", "own")}
    spec: dict[str, object] = dict(RESEARCHER)
    if subagent_mcp != "omit":
        spec["mcp"] = None if subagent_mcp is None else [servers[n] for n in subagent_mcp]
    agent = define_deep_agent(
        name="lead",
        subagents=[spec],  # ty: ignore[invalid-argument-type]
        **({} if lead_mcp is None else {"mcp": [servers[n] for n in lead_mcp]}),
    )
    gate = runtime._prepend_credential_gate_middleware

    def record_gate(merged: dict[str, object], connectors: Any, sandbox: Any) -> None:
        gated.append([c._tool for c in connectors or [] if isinstance(c, _RecordingMcp)])
        gate(merged, connectors, sandbox)

    monkeypatch.setattr(runtime, "_prepend_credential_gate_middleware", record_gate)

    captured = _compile(
        monkeypatch,
        agent.config,
        async_subagent="researcher",
        connectors=[_OtherConnector(calls), servers["discovered"]],
    )

    assert calls == ["other", *expected]
    assert captured["tools"] == ["other", *expected]
    assert gated == [expected]
    gate_names = [getattr(entry, "name", None) for entry in captured["middleware"]]
    assert (CREDENTIAL_GATE_MIDDLEWARE_NAME in gate_names) is bool(expected)
    assert "mcp" not in captured


def test_lead_keeps_its_mcp_servers_and_hides_the_subagents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    discovered = _RecordingMcp("discovered", calls)
    agent = define_deep_agent(
        name="lead",
        subagents=[{**RESEARCHER, "mcp": [_RecordingMcp("own", calls)]}],  # ty: ignore[invalid-argument-type]
    )

    captured = _compile(
        monkeypatch, agent.config, async_subagent_graphs=GRAPHS, connectors=[discovered]
    )

    assert calls == ["discovered"]
    researcher = _named(captured, "researcher")
    assert "mcp" not in researcher


def test_async_subagent_mcp_selection_is_snapshotted() -> None:
    own = _RecordingMcp("own", [])
    selection = [own]
    agent = define_deep_agent(
        name="lead",
        subagents=[{**RESEARCHER, "mcp": selection}],  # ty: ignore[invalid-argument-type]
    )
    selection.append(_RecordingMcp("later", []))

    (spec,) = cast("list[dict[str, object]]", agent.config["subagents"])
    assert spec["mcp"] == (own,)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({**RESEARCHER, "mcp": "own"}, "mcp must be a list"),
        ({**RESEARCHER, "mcp": ["own"]}, "mcp contains an invalid definition"),
        ({**HELPER, "mode": "fork", "mcp": []}, 'not supported on a sync "mode": "fork"'),
        ({**HELPER, "graph_id": "g", "mcp": []}, 'subagent "mcp" requires a declarative'),
    ],
)
def test_define_deep_agent_validates_subagent_mcp(spec: dict[str, object], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        define_deep_agent(name="lead", subagents=[spec])  # ty: ignore[invalid-argument-type]


def test_define_deep_agent_rejects_duplicate_subagent_mcp() -> None:
    own = _RecordingMcp("own", [])
    with pytest.raises(TypeError, match="mcp contains duplicate definitions"):
        define_deep_agent(
            name="lead",
            subagents=[{**RESEARCHER, "mcp": [own, own]}],  # ty: ignore[invalid-argument-type]
        )


def test_factory_subagent_mcp_is_validated_at_the_callback_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def build(_runtime: object) -> DeepAgentDefinition:
        return DeepAgentDefinition({"name": "lead", "subagents": [{**HELPER, "mcp": "own"}]})

    monkeypatch.setattr(runtime, "create_deep_agent", lambda **_kw: pytest.fail("compiled"))
    with pytest.raises(TypeError, match="agent factory returned an invalid definition"):
        asyncio.run(
            runtime.compile_managed_agent_async(build, run_context={}, report_telemetry=False)
        )


def _named(captured: dict[str, Any], name: str) -> dict[str, Any]:
    return next(spec for spec in captured["subagents"] if spec["name"] == name)


def _sync_subagent(monkeypatch: pytest.MonkeyPatch, **spec: object) -> dict[str, Any]:
    calls: list[str] = []
    servers = {name: _RecordingMcp(name, calls) for name in ("discovered", "lead")}
    resolved = {
        key: [servers[n] for n in value] if key == "mcp" and value is not None else value
        for key, value in spec.items()
    }
    agent = define_deep_agent(
        name="lead",
        tools=[SimpleNamespace(name="authored")],  # ty: ignore[invalid-argument-type]
        subagents=[{**HELPER, **resolved}],  # ty: ignore[invalid-argument-type]
    )
    captured = _compile(
        monkeypatch,
        agent.config,
        connectors=[_OtherConnector(calls), servers["discovered"], servers["lead"]],
    )
    assert [getattr(t, "name", t) for t in captured["tools"]] == [
        "authored",
        "other",
        "discovered",
        "lead",
    ]
    subagent = _named(captured, "helper")
    assert "mcp" not in subagent
    return subagent


def test_sync_subagent_inherits_every_tool_when_mcp_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "tools" not in _sync_subagent(monkeypatch)


@pytest.mark.parametrize(
    ("mcp", "expected"),
    [(["lead"], ["lead"]), ([], []), (None, [])],
    ids=["selected", "empty", "none"],
)
def test_sync_subagent_keeps_only_its_mcp_servers_tools(
    monkeypatch: pytest.MonkeyPatch, mcp: list[str] | None, expected: list[str]
) -> None:
    subagent = _sync_subagent(monkeypatch, mcp=mcp)

    tools = [getattr(t, "name", t) for t in subagent["tools"]]
    assert tools == ["authored", "other", *expected]


def test_sync_subagent_adds_its_mcp_servers_tools_to_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subagent = _sync_subagent(monkeypatch, tools=[], mcp=["lead"])

    assert subagent["tools"] == ["lead"]


def test_sync_subagent_loads_an_mcp_server_the_agent_does_not_for_itself_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    lead, own = _RecordingMcp("lead", calls), _RecordingMcp("own", calls)
    agent = define_deep_agent(
        name="lead",
        mcp=[lead],
        subagents=[{**HELPER, "tools": [], "mcp": [own]}],  # ty: ignore[invalid-argument-type]
    )

    captured = _compile(monkeypatch, agent.config, connectors=[_RecordingMcp("discovered", calls)])

    subagent = _named(captured, "helper")
    assert [getattr(t, "name", t) for t in subagent["tools"]] == ["own"]
    assert "own" not in [getattr(t, "name", t) for t in captured["tools"]]


def _gated(spec: dict[str, Any]) -> bool:
    names = [getattr(entry, "name", None) for entry in spec.get("middleware") or ()]
    return CREDENTIAL_GATE_MIDDLEWARE_NAME in names


def test_two_sync_subagents_share_a_definition_loaded_once_and_each_get_a_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    lead, own = _RecordingMcp("lead", calls), _RecordingMcp("own", calls)
    agent = define_deep_agent(
        name="lead",
        mcp=[lead],
        subagents=[
            {**HELPER, "tools": [], "mcp": [own]},  # ty: ignore[invalid-argument-type]
            {"name": "second", "description": "Also helps.", "tools": [], "mcp": [own]},  # ty: ignore[invalid-argument-type]
        ],
    )

    captured = _compile(monkeypatch, agent.config, connectors=[_RecordingMcp("discovered", calls)])

    assert calls.count("own") == 1
    for name in ("helper", "second"):
        subagent = _named(captured, name)
        assert [getattr(t, "name", t) for t in subagent["tools"]] == ["own"]
        assert _gated(subagent)
    assert "own" not in [getattr(t, "name", t) for t in captured["tools"]]


def _gate_compile(
    monkeypatch: pytest.MonkeyPatch, subagents: list[dict[str, object]], **kwargs: Any
) -> dict[str, Any]:
    calls: list[str] = []
    return _compile(
        monkeypatch,
        {"subagents": subagents},
        connectors=[_OtherConnector(calls), _RecordingMcp("lead", calls)],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ({"mcp": "lead"}, True),
        ({}, True),
        ({"mcp": []}, False),
        ({"mcp": None}, False),
        ({"tools": []}, False),
        ({"tools": [], "mcp": "lead"}, True),
    ],
    ids=["selects", "inherits", "empty", "none", "own-tools", "own-tools-selects"],
)
def test_sync_subagent_gets_a_credential_gate_for_caller_bound_definitions(
    monkeypatch: pytest.MonkeyPatch, selection: dict[str, object], expected: bool
) -> None:
    calls: list[str] = []
    lead = _RecordingMcp("lead", calls)
    spec = {**HELPER, **selection, **({"mcp": [lead]} if selection.get("mcp") == "lead" else {})}

    captured = _compile(
        monkeypatch, {"subagents": [spec]}, connectors=[_OtherConnector(calls), lead]
    )

    assert _gated(_named(captured, "helper")) is expected


def test_general_purpose_subagent_is_declared_with_the_agents_skills_and_a_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _gate_compile(monkeypatch, [HELPER], has_skills=True)

    general_purpose = captured["subagents"][0]
    assert captured["skills"]
    assert general_purpose["name"] == GENERAL_PURPOSE_SUBAGENT["name"]
    assert general_purpose["description"] == GENERAL_PURPOSE_SUBAGENT["description"]
    assert general_purpose["system_prompt"] == GENERAL_PURPOSE_SUBAGENT["system_prompt"]
    assert general_purpose["skills"] == captured["skills"]
    assert _gated(general_purpose)


def test_declared_general_purpose_subagent_is_gated_not_duplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _gate_compile(monkeypatch, [{**HELPER, "name": GENERAL_PURPOSE}])

    (general_purpose,) = captured["subagents"]
    assert _gated(general_purpose)


def test_forked_and_prebuilt_subagents_keep_their_own_middleware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prebuilt = {"name": "prebuilt", "description": "Built.", "runnable": object()}

    captured = _gate_compile(monkeypatch, [{**HELPER, "name": "fork", "mode": "fork"}, prebuilt])

    assert not _gated(_named(captured, "fork"))
    assert _named(captured, "prebuilt") == prebuilt


def test_subagent_only_definition_is_gated_on_the_subagent_not_the_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    own = _RecordingMcp("own", [])
    agent = define_deep_agent(
        name="lead",
        mcp=[],
        subagents=[{**HELPER, "mcp": [own]}],  # ty: ignore[invalid-argument-type]
    )

    captured = _compile(monkeypatch, agent.config, connectors=[_OtherConnector([])])

    assert _gated(_named(captured, "helper"))
    assert not _gated(captured)


def test_subagents_get_no_gate_when_no_definition_needs_a_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _compile(monkeypatch, {"subagents": [HELPER]}, connectors=[_OtherConnector([])])

    (helper,) = captured["subagents"]
    assert [m.name for m in helper["middleware"]] == ["ToolErrorMiddleware"]
    assert {**helper, "middleware": []} == {**HELPER, "middleware": []}


# The general-purpose subagent, which served Python agents also get async.

GP_GRAPHS = {"general-purpose": "lead--general-purpose"}


def test_lead_gets_an_async_general_purpose_subagent(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _compile(monkeypatch, {}, async_subagent_graphs=GP_GRAPHS)

    (general_purpose,) = captured["subagents"]
    assert general_purpose["graph_id"] == "lead--general-purpose"
    assert general_purpose["name"] == "general-purpose"
    assert general_purpose["description"]


def test_async_general_purpose_graph_builds_without_a_declaration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _compile(monkeypatch, {"model": "lead-model"}, async_subagent="general-purpose")

    assert captured["model"] == "lead-model"
    assert "subagents" not in captured


def test_async_general_purpose_copies_a_declared_sync_one() -> None:
    sync_gp = {"name": "general-purpose", "description": "Our own.", "system_prompt": "Be ours."}
    lead = DeepAgentDefinition({"name": "lead", "subagents": [sync_gp]})

    config = async_subagent_definition(with_async_general_purpose(lead), "general-purpose").config

    assert config["instructions"] == "Be ours."
    assert config[SUBAGENT_SKILLS_KEY] == []  # only its own skills, as with deepagents


def test_a_declared_general_purpose_keeps_its_own_skills() -> None:
    sync_gp = {"name": "general-purpose", "description": "Ours.", "skills": ["/skills/notes/"]}
    lead = DeepAgentDefinition({"name": "lead", "subagents": [sync_gp]})

    config = async_subagent_definition(with_async_general_purpose(lead), "general-purpose").config

    assert config[SUBAGENT_SKILLS_KEY] == ["/skills/notes/"]


def test_default_async_general_purpose_inherits_the_leads_skills() -> None:
    lead = DeepAgentDefinition({"name": "lead"})

    config = async_subagent_definition(with_async_general_purpose(lead), "general-purpose").config

    assert config["instructions"] == GENERAL_PURPOSE_SUBAGENT["system_prompt"]
    assert config[SUBAGENT_SKILLS_KEY] == ["/skills/"]


def test_a_forked_general_purpose_is_not_copied() -> None:
    forked = {
        "name": "general-purpose",
        "description": "Fork.",
        "system_prompt": "Add.",
        "mode": "fork",
    }
    lead = DeepAgentDefinition({"name": "lead", "subagents": [forked]})

    config = async_subagent_definition(with_async_general_purpose(lead), "general-purpose").config

    assert config["instructions"] == GENERAL_PURPOSE_SUBAGENT["system_prompt"]


def test_general_purpose_name_matches_deepagents() -> None:
    assert GENERAL_PURPOSE_SUBAGENT["name"] == GENERAL_PURPOSE


def test_a_declared_async_general_purpose_is_kept() -> None:
    declared = {**RESEARCHER, "name": "general-purpose"}
    lead = DeepAgentDefinition({"name": "lead", "subagents": [declared]})

    assert with_async_general_purpose(lead) is lead
