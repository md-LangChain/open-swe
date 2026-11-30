from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, TypedDict

import httpx
import httpx2
import pytest
from langgraph.graph import START, StateGraph

from managed_deepagents import DeepAgentDefinition, runtime
from managed_deepagents import _agent_access_token as agent_access_token
from managed_deepagents._agent_access_token import (
    AGENT_ACCESS_TOKEN_HEADER,
    AgentAccessTokens,
    AgentAccessTokenSettings,
)
from managed_deepagents._connectors.mcp.load import ManagedAuth

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path

AGENT_AUTH = "https://api.langsmith.test"
GATEWAY = "https://gateway.langsmith.test"
MANAGED_TOOLS = f"{AGENT_AUTH}/v1/managed-tools"
MANAGED_TOOLS_SERVER = f"{MANAGED_TOOLS}/servers/exa/mcp"
SHARED_ORIGIN_GATEWAY = f"{AGENT_AUTH}/gateway"
DEPLOYMENT_KEY = "lsv2_sk_deployment"


class RunState(TypedDict, total=False):
    called: bool


@dataclass
class SlowMint:
    arrived: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeAgentAuth:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.mints: list[dict[str, str]] = []
        self.refusal: httpx.Response | None = None
        self.error: Exception | None = None
        self.expires_in = 300
        self.takes = 0.0
        self.slow: dict[str, SlowMint] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agent-auth/token":
            form = dict(httpx.QueryParams(request.content.decode()))
            self.mints.append({**form, "x-api-key": request.headers.get("x-api-key", "")})
            self.clock.now += self.takes
            slow = self.slow.get(form["resource"])
            if slow is not None:
                slow.arrived.set()
                slow.release.wait(timeout=5)
            if self.error is not None:
                raise self.error
            if self.refusal is not None:
                return self.refusal
            return httpx.Response(
                200,
                json={
                    "access_token": f"access-token-{len(self.mints)}-{form['resource']}",
                    "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
                    "token_type": "Bearer",
                    "expires_in": self.expires_in,
                },
            )
        return httpx.Response(404)


@pytest.fixture
def pod_token(tmp_path: Path) -> Path:
    path = tmp_path / "token"
    path.write_text("pod-token-1\n")
    return path


@pytest.fixture
def agent_auth(clock: Clock) -> FakeAgentAuth:
    return FakeAgentAuth(clock)


@pytest.fixture
def clock() -> Clock:
    return Clock()


def environment(pod_token: Path, **overrides: str) -> dict[str, str]:
    return {
        "LANGSMITH_AGENT_AUTH_POD_TOKEN_PATH": str(pod_token),
        "LANGSMITH_ENDPOINT": AGENT_AUTH,
        "LANGCHAIN_API_KEY": DEPLOYMENT_KEY,
        "LANGSMITH_AGENT_ACCESS_TOKEN_GATEWAY_AUDIENCE": GATEWAY,
        **overrides,
    }


@pytest.fixture
def tokens(pod_token: Path, agent_auth: FakeAgentAuth, clock: Clock) -> AgentAccessTokens:
    settings = AgentAccessTokenSettings.from_env(environment(pod_token))
    assert settings is not None
    return AgentAccessTokens(settings, transport=httpx.MockTransport(agent_auth), clock=clock)


@pytest.fixture
def unwrapped_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    for client in (httpx.Client, httpx.AsyncClient, httpx2.Client, httpx2.AsyncClient):
        monkeypatch.setattr(client, "send", client.send)


@pytest.fixture
def active_tokens(tokens: AgentAccessTokens, unwrapped_sends: None) -> Iterator[AgentAccessTokens]:
    agent_access_token.set_agent_access_tokens_for_tests(tokens)
    agent_access_token.sign_gateway_calls()
    yield tokens
    agent_access_token.set_agent_access_tokens_for_tests(None)


@pytest.fixture
def agent_auth_endpoint() -> str:
    return AGENT_AUTH


@pytest.fixture
def shared_origin_tokens(
    pod_token: Path,
    agent_auth: FakeAgentAuth,
    clock: Clock,
    agent_auth_endpoint: str,
    unwrapped_sends: None,
) -> Iterator[AgentAccessTokens]:
    settings = AgentAccessTokenSettings.from_env(
        environment(
            pod_token,
            LANGSMITH_ENDPOINT=agent_auth_endpoint,
            LANGSMITH_AGENT_ACCESS_TOKEN_GATEWAY_AUDIENCE=SHARED_ORIGIN_GATEWAY,
        )
    )
    assert settings is not None
    tokens = AgentAccessTokens(settings, transport=httpx.MockTransport(agent_auth), clock=clock)
    agent_access_token.set_agent_access_tokens_for_tests(tokens)
    agent_access_token.sign_gateway_calls()
    yield tokens
    agent_access_token.set_agent_access_tokens_for_tests(None)


@pytest.fixture
def pod(
    pod_token: Path,
    agent_auth: FakeAgentAuth,
    unwrapped_sends: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in environment(pod_token).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(agent_access_token, "_process_tokens", agent_access_token._ProcessTokens())
    monkeypatch.setattr(
        agent_access_token,
        "agent_auth_client",
        lambda _transport=None: httpx.Client(transport=httpx.MockTransport(agent_auth)),
    )


@pytest.fixture
def stub_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runtime,
        "create_deep_agent",
        lambda **_options: (
            StateGraph(RunState)
            .add_node("model", lambda _state: {})
            .add_edge(START, "model")
            .compile()
        ),
    )


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def within_a_second(call: Callable[[], str | None]) -> str | None:
    result: list[str | None] = []
    worker = threading.Thread(target=lambda: result.append(call()), daemon=True)
    worker.start()
    worker.join(timeout=1)
    assert result, "the call waited for another call's mint"
    return result[0]


def managed_tools_headers(api_key: str, url: str = MANAGED_TOOLS_SERVER) -> dict[str, str]:
    return asyncio.run(agent_access_token.amanaged_tools_token_headers(api_key, url))


def eventually(check: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 1
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


class Recorder:
    def __init__(self) -> None:
        self.headers: list[httpx.Headers] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.headers.append(request.headers)
        return httpx.Response(200)


class PersonLogin(httpx.Auth):
    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers["Authorization"] = "Bearer person-session"
        yield request


def gateway_headers(url: str, headers: dict[str, str]) -> httpx.Headers:
    recorder = Recorder()
    with httpx.Client(transport=httpx.MockTransport(recorder)) as client:
        client.post(url, headers=headers)
    return recorder.headers[0]


async def mcp_call_headers(url: str, api_key: str) -> httpx2.Headers:
    recorded: list[httpx2.Headers] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        recorded.append(request.headers)
        return httpx2.Response(200)

    auth = ManagedAuth(
        url,
        headers={"X-Api-Key": api_key},
        agent_access_token_headers=partial(
            agent_access_token.amanaged_tools_token_headers, api_key
        ),
    )
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(record), headers={"X-Api-Key": api_key}
    ) as client:
        await client.post(url, auth=auth)
    return recorded[0]


def streamed_gateway_headers(url: str, headers: dict[str, str]) -> httpx.Headers:
    recorder = Recorder()
    with (
        httpx.Client(transport=httpx.MockTransport(recorder)) as client,
        client.stream("POST", url, headers=headers),
    ):
        pass
    return recorder.headers[0]


async def async_gateway_headers(url: str, headers: dict[str, str]) -> httpx.Headers:
    recorder = Recorder()
    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        await client.post(url, headers=headers)
    return recorder.headers[0]


async def async_streamed_gateway_headers(url: str, headers: dict[str, str]) -> httpx.Headers:
    recorder = Recorder()
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client,
        client.stream("POST", url, headers=headers),
    ):
        pass
    return recorder.headers[0]


class TestSettings:
    def test_tokens_are_off_without_a_pod_token(self, pod_token: Path) -> None:
        env = environment(pod_token)
        del env["LANGSMITH_AGENT_AUTH_POD_TOKEN_PATH"]

        assert AgentAccessTokenSettings.from_env(env) is None

    def test_tokens_are_off_when_agent_auth_is_not_https(self, pod_token: Path) -> None:
        env = environment(pod_token, LANGSMITH_ENDPOINT="http://api.langsmith.test")

        assert AgentAccessTokenSettings.from_env(env) is None

    def test_an_endpoint_with_a_path_gets_its_own_warning(
        self, pod_token: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = environment(pod_token, LANGSMITH_ENDPOINT="https://api.langsmith.test/api/v1")

        assert AgentAccessTokenSettings.from_env(env) is None
        assert "not HTTPS" not in caplog.text
        assert "no path" in caplog.text

    def test_reads_its_key_and_audiences(self, pod_token: Path) -> None:
        settings = AgentAccessTokenSettings.from_env(environment(pod_token))

        assert settings is not None
        assert settings.agent_auth_url == AGENT_AUTH
        assert settings.deployment_key == DEPLOYMENT_KEY
        assert settings.gateway_audience == GATEWAY
        assert settings.managed_tools_audience == MANAGED_TOOLS


class TestToken:
    def test_trades_the_pod_token_without_an_api_key(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        token = tokens.token(GATEWAY)

        assert token is not None
        assert agent_auth.mints == [
            {
                "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                "subject_token": "pod-token-1",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "resource": GATEWAY,
                "x-api-key": "",
            }
        ]

    def test_reuses_a_token_until_80_percent_of_its_lifetime(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        first = tokens.token(GATEWAY)
        clock.now += 239
        reused = tokens.token(GATEWAY)
        asked_before_renewal = len(agent_auth.mints)
        clock.now += 2
        tokens.token(GATEWAY)

        assert reused == first
        assert asked_before_renewal == 1
        assert eventually(lambda: tokens.token(GATEWAY) != first)
        assert len(agent_auth.mints) == 2

    def test_keeps_one_token_per_audience(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        gateway = tokens.token(GATEWAY)
        managed_tools = tokens.token(MANAGED_TOOLS)

        assert gateway != managed_tools
        assert [mint["resource"] for mint in agent_auth.mints] == [GATEWAY, MANAGED_TOOLS]

    def test_reads_the_pod_token_file_again_at_each_mint(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock, pod_token: Path
    ) -> None:
        tokens.token(GATEWAY)
        pod_token.write_text("pod-token-2")
        clock.now += 241
        tokens.token(GATEWAY)

        assert eventually(lambda: len(agent_auth.mints) == 2)
        assert [mint["subject_token"] for mint in agent_auth.mints] == [
            "pod-token-1",
            "pod-token-2",
        ]

    def test_a_refused_mint_sends_nothing_and_waits_before_asking_again(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(503, json={"ls_error": "dependency_down"})

        refused = tokens.token(GATEWAY)
        clock.now += 4
        waiting = tokens.token(GATEWAY)
        clock.now += 2
        retried = tokens.token(GATEWAY)

        assert (refused, waiting, retried) == (None, None, None)
        assert len(agent_auth.mints) == 2

    def test_a_rate_limit_waits_as_long_as_agent_auth_asks(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(
            429, headers={"Retry-After": "30"}, json={"ls_error": "rate_limited"}
        )

        tokens.token(GATEWAY)
        clock.now += 29
        tokens.token(GATEWAY)
        asked_while_waiting = len(agent_auth.mints)
        clock.now += 2
        tokens.token(GATEWAY)

        assert asked_while_waiting == 1
        assert len(agent_auth.mints) == 2

    def test_a_lasting_refusal_waits_one_token_lifetime(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(400, json={"ls_error": "binding_not_found"})

        tokens.token(GATEWAY)
        clock.now += 299
        tokens.token(GATEWAY)
        asked_while_waiting = len(agent_auth.mints)
        clock.now += 2
        tokens.token(GATEWAY)

        assert asked_while_waiting == 1
        assert len(agent_auth.mints) == 2

    def test_a_redirect_is_an_outage_and_is_not_followed(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(
            307, headers={"Location": f"{AGENT_AUTH}/v1/agent-auth/token"}
        )

        tokens.token(GATEWAY)
        clock.now += 6
        tokens.token(GATEWAY)

        assert len(agent_auth.mints) == 2

    def test_a_reply_without_a_lifetime_sends_nothing_and_waits(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(200, json={"access_token": "no-lifetime"})

        first = tokens.token(GATEWAY)
        clock.now += 6
        second = tokens.token(GATEWAY)

        assert (first, second) == (None, None)
        assert len(agent_auth.mints) == 2

    def test_a_reply_without_a_token_sends_nothing_and_waits(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(200, json={"expires_in": 300})

        first = tokens.token(GATEWAY)
        clock.now += 6
        second = tokens.token(GATEWAY)

        assert (first, second) == (None, None)
        assert len(agent_auth.mints) == 2

    def test_a_lifetime_over_five_minutes_still_renews_at_four(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.expires_in = 3600

        first = tokens.token(GATEWAY)
        clock.now += 241
        tokens.token(GATEWAY)

        assert eventually(lambda: tokens.token(GATEWAY) != first)
        assert len(agent_auth.mints) == 2

    def test_the_wait_starts_when_a_slow_refusal_ends(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(503)
        agent_auth.takes = 5

        tokens.token(GATEWAY)
        clock.now += 1
        tokens.token(GATEWAY)

        assert len(agent_auth.mints) == 1

    def test_repeated_refusals_wait_longer_each_time(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(503, json={"ls_error": "dependency_down"})

        tokens.token(GATEWAY)
        clock.now += 5
        tokens.token(GATEWAY)
        clock.now += 9
        tokens.token(GATEWAY)

        assert len(agent_auth.mints) == 2

    def test_a_successful_mint_resets_the_wait(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        agent_auth.refusal = httpx.Response(503)
        tokens.token(GATEWAY)
        clock.now += 5
        agent_auth.refusal = None
        tokens.token(GATEWAY)
        agent_auth.refusal = httpx.Response(503)
        clock.now += 301
        tokens.token(GATEWAY)
        clock.now += 5
        tokens.token(GATEWAY)

        assert len(agent_auth.mints) == 4

    def test_keeps_an_unexpired_token_when_its_renewal_fails(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        first = tokens.token(GATEWAY)
        agent_auth.refusal = httpx.Response(503)
        clock.now += 241
        during_outage = tokens.token(GATEWAY)
        clock.now += 60
        expired = tokens.token(GATEWAY)

        assert during_outage == first
        assert expired is None

    def test_a_missing_pod_token_file_sends_nothing(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, pod_token: Path
    ) -> None:
        pod_token.unlink()

        assert tokens.token(GATEWAY) is None
        assert agent_auth.mints == []

    def test_works_from_async_code(self, tokens: AgentAccessTokens) -> None:
        assert asyncio.run(tokens.atoken(GATEWAY)) is not None


class TestConcurrentCalls:
    def test_a_slow_mint_does_not_hold_up_another_audiences_token(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        managed_tools = tokens.token(MANAGED_TOOLS)
        slow = agent_auth.slow[GATEWAY] = SlowMint()
        mint = threading.Thread(target=tokens.token, args=(GATEWAY,))
        mint.start()
        slow.arrived.wait(timeout=5)
        try:
            assert within_a_second(lambda: tokens.token(MANAGED_TOOLS)) == managed_tools
        finally:
            slow.release.set()
            mint.join()

    def test_a_renewal_in_flight_keeps_serving_the_still_valid_token(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        first = tokens.token(GATEWAY)
        clock.now += 241
        slow = agent_auth.slow[GATEWAY] = SlowMint()
        renewal = threading.Thread(target=tokens.token, args=(GATEWAY,))
        renewal.start()
        slow.arrived.wait(timeout=5)
        try:
            assert within_a_second(lambda: tokens.token(GATEWAY)) == first
        finally:
            slow.release.set()
            renewal.join()

    def test_a_caller_that_joins_a_failing_renewal_after_its_token_expired_gets_nothing(
        self,
        tokens: AgentAccessTokens,
        agent_auth: FakeAgentAuth,
        clock: Clock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first = tokens.token(GATEWAY)
        agent_auth.refusal = httpx.Response(503)
        refused, resume = threading.Event(), threading.Event()

        def hold_after_the_refusal(_logger: object, *_args: object, **_kwargs: object) -> None:
            refused.set()
            resume.wait(timeout=5)

        monkeypatch.setattr(type(agent_access_token.logger), "warning", hold_after_the_refusal)
        clock.now += 241
        assert tokens.token(GATEWAY) == first
        assert refused.wait(timeout=1)

        async def join_after_expiry() -> str | None:
            clock.now += 60
            late = asyncio.create_task(tokens.atoken(GATEWAY))
            await asyncio.sleep(0)
            resume.set()
            return await late

        assert asyncio.run(join_after_expiry()) is None

    @pytest.mark.parametrize("caller", ["sync", "async"])
    def test_the_call_that_starts_a_renewal_gets_the_still_valid_token_at_once(
        self, caller: str, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth, clock: Clock
    ) -> None:
        first = tokens.token(GATEWAY)
        clock.now += 241
        slow = agent_auth.slow[GATEWAY] = SlowMint()

        def renew() -> str | None:
            if caller == "sync":
                return tokens.token(GATEWAY)
            return asyncio.run(tokens.atoken(GATEWAY))

        try:
            assert within_a_second(renew) == first
            assert slow.arrived.wait(timeout=1)
        finally:
            slow.release.set()
        assert eventually(lambda: tokens.token(GATEWAY) != first)

    def test_a_cached_token_needs_no_worker_thread_in_async_code(
        self, tokens: AgentAccessTokens
    ) -> None:
        cached = tokens.token(GATEWAY)

        async def with_a_busy_executor() -> str | None:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
            busy = threading.Event()
            blocker = loop.run_in_executor(None, busy.wait, 5)
            try:
                return await asyncio.wait_for(tokens.atoken(GATEWAY), timeout=1)
            finally:
                busy.set()
                await blocker

        assert asyncio.run(with_a_busy_executor()) == cached

    def test_callers_without_a_token_share_one_mint(
        self, tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        async def five_calls() -> list[str | None]:
            return await asyncio.gather(*(tokens.atoken(GATEWAY) for _ in range(5)))

        results = asyncio.run(five_calls())

        assert results[0] is not None
        assert set(results) == {results[0]}
        assert len(agent_auth.mints) == 1

    def test_a_mint_thread_that_cannot_start_strands_no_one(
        self, tokens: AgentAccessTokens, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(_thread: threading.Thread) -> None:
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", refuse)
        first = asyncio.run(tokens.atoken(GATEWAY))
        monkeypatch.undo()

        assert first is None
        assert within_a_second(lambda: tokens.token(GATEWAY)) is not None

    def test_a_caller_cancelled_before_its_mint_starts_does_not_strand_later_callers(
        self, tokens: AgentAccessTokens
    ) -> None:
        async def cancel_then_ask_again() -> str | None:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
            busy = threading.Event()
            blocker = loop.run_in_executor(None, busy.wait, 5)
            cancelled = asyncio.create_task(tokens.atoken(GATEWAY))
            await asyncio.sleep(0)
            cancelled.cancel()
            busy.set()
            await blocker
            return await asyncio.wait_for(tokens.atoken(GATEWAY), timeout=1)

        assert asyncio.run(cancel_then_ask_again()) is not None


class TestGatewayCalls:
    def test_a_call_with_the_deployment_key_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = asyncio.run(
            async_gateway_headers(f"{GATEWAY}/v1/chat/completions", bearer(DEPLOYMENT_KEY))
        )

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_sync_call_with_the_deployment_key_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = gateway_headers(f"{GATEWAY}/v1/chat/completions", bearer(DEPLOYMENT_KEY))

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_streamed_call_with_the_deployment_key_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = streamed_gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_an_async_streamed_call_with_the_deployment_key_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = asyncio.run(
            async_streamed_gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))
        )

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_calls_through_httpx2_carry_the_token(self, active_tokens: AgentAccessTokens) -> None:
        seen: list[httpx2.Headers] = []

        def gateway(request: httpx2.Request) -> httpx2.Response:
            seen.append(request.headers)
            return httpx2.Response(200)

        async def async_call() -> None:
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway)) as client:
                await client.post(f"{GATEWAY}/v1/messages", headers={"x-api-key": DEPLOYMENT_KEY})

        with httpx2.Client(transport=httpx2.MockTransport(gateway)) as client:
            client.post(f"{GATEWAY}/v1/responses", headers=bearer(DEPLOYMENT_KEY))
        asyncio.run(async_call())

        token = active_tokens.token(GATEWAY)
        assert [headers.get(AGENT_ACCESS_TOKEN_HEADER) for headers in seen] == [token, token]

    def test_an_unexpected_mint_failure_sends_the_call_without_a_token_and_waits(
        self, active_tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        agent_auth.error = RuntimeError("unexpected")

        first = gateway_headers(f"{GATEWAY}/v1/chat/completions", bearer(DEPLOYMENT_KEY))
        second = asyncio.run(
            async_gateway_headers(f"{GATEWAY}/v1/chat/completions", bearer(DEPLOYMENT_KEY))
        )

        assert AGENT_ACCESS_TOKEN_HEADER not in first
        assert AGENT_ACCESS_TOKEN_HEADER not in second
        assert len(agent_auth.mints) == 1

    def test_a_call_with_a_persons_login_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = gateway_headers(f"{GATEWAY}/v1/chat/completions", bearer("lsv2_pt_user"))

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_call_whose_login_comes_from_an_auth_flow_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        recorder = Recorder()
        with httpx.Client(transport=httpx.MockTransport(recorder), auth=PersonLogin()) as client:
            client.post(f"{GATEWAY}/v1/messages")

        assert recorder.headers[0][AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_call_to_another_host_carries_no_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = gateway_headers(
            "https://api.openai.com/v1/chat/completions", bearer(DEPLOYMENT_KEY)
        )

        assert AGENT_ACCESS_TOKEN_HEADER not in headers

    def test_a_call_from_a_subagent_step_carries_the_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        seen: list[httpx.Headers] = []

        def call_the_gateway(state: RunState) -> RunState:
            seen.append(gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY)))
            return {}

        subagent = StateGraph(RunState).add_node("model", call_the_gateway)
        lead = StateGraph(RunState).add_node("task", subagent.add_edge(START, "model").compile())
        lead.add_edge(START, "task").compile().invoke({})

        assert seen[0][AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_call_over_plain_http_carries_no_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = gateway_headers(
            "http://gateway.langsmith.test/v1/chat/completions", bearer(DEPLOYMENT_KEY)
        )

        assert AGENT_ACCESS_TOKEN_HEADER not in headers

    @pytest.mark.usefixtures("pod")
    def test_a_gateway_configured_over_plain_http_gets_no_token(
        self, agent_auth: FakeAgentAuth, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plain = "http://gateway.langsmith.test"
        monkeypatch.setenv("LANGSMITH_AGENT_ACCESS_TOKEN_GATEWAY_AUDIENCE", plain)
        agent_access_token.sign_gateway_calls()

        headers = gateway_headers(f"{plain}/v1/chat/completions", bearer(DEPLOYMENT_KEY))

        assert AGENT_ACCESS_TOKEN_HEADER not in headers
        assert agent_auth.mints == []

    def test_a_token_the_caller_set_is_replaced(self, active_tokens: AgentAccessTokens) -> None:
        headers = gateway_headers(
            f"{GATEWAY}/v1/chat/completions",
            {**bearer(DEPLOYMENT_KEY), AGENT_ACCESS_TOKEN_HEADER: "forged"},
        )

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    def test_a_token_the_caller_set_is_replaced_on_a_call_with_a_persons_login(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = gateway_headers(
            f"{GATEWAY}/v1/chat/completions",
            {**bearer("lsv2_pt_user"), AGENT_ACCESS_TOKEN_HEADER: "forged"},
        )

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == active_tokens.token(GATEWAY)

    @pytest.mark.parametrize(
        "agent_auth_endpoint",
        [AGENT_AUTH, "https://API.langsmith.test:443"],
        ids=["plain", "unnormalized"],
    )
    def test_a_call_to_a_gateway_on_agent_auths_origin_carries_the_token(
        self, shared_origin_tokens: AgentAccessTokens
    ) -> None:
        token = within_a_second(
            lambda: gateway_headers(
                f"{SHARED_ORIGIN_GATEWAY}/v1/messages", bearer("lsv2_pt_user")
            ).get(AGENT_ACCESS_TOKEN_HEADER)
        )

        assert token == shared_origin_tokens.token(SHARED_ORIGIN_GATEWAY)

    @pytest.mark.usefixtures("shared_origin_tokens")
    @pytest.mark.parametrize(
        "url",
        [f"{AGENT_AUTH}/v1/agent-auth/credentials", MANAGED_TOOLS_SERVER],
        ids=["agent_auth", "managed_tools"],
    )
    def test_a_call_to_agent_auth_on_the_gateways_origin_carries_no_token(
        self, agent_auth: FakeAgentAuth, url: str
    ) -> None:
        headers = gateway_headers(url, {"x-api-key": "lsv2_pt_user"})

        assert AGENT_ACCESS_TOKEN_HEADER not in headers
        assert agent_auth.mints == []


@pytest.mark.usefixtures("pod", "stub_agent")
class TestRuns:
    def test_a_run_signs_gateway_calls_without_any_managed_tools_call(self) -> None:
        runtime.compile_managed_agent(DeepAgentDefinition({"model": "test"}))
        headers = gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))

        assert headers[AGENT_ACCESS_TOKEN_HEADER] == f"access-token-1-{GATEWAY}"

    def test_a_factorys_own_gateway_call_on_the_first_run_carries_the_token(self) -> None:
        seen: list[httpx.Headers] = []

        def agent(_runtime: object) -> DeepAgentDefinition:
            seen.append(gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY)))
            return DeepAgentDefinition({"name": "agent", "model": "test"})

        runtime.compile_managed_agent(agent)

        assert seen[0].get(AGENT_ACCESS_TOKEN_HEADER) == f"access-token-1-{GATEWAY}"

    def test_a_graph_read_leaves_gateway_calls_unsigned(self, agent_auth: FakeAgentAuth) -> None:
        runtime.compile_managed_agent(DeepAgentDefinition({"model": "test"}), is_run=False)
        headers = gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))

        assert AGENT_ACCESS_TOKEN_HEADER not in headers
        assert agent_auth.mints == []

    def test_a_malformed_gateway_audience_turns_off_only_gateway_signing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "LANGSMITH_AGENT_ACCESS_TOKEN_GATEWAY_AUDIENCE", "https://gateway.langsmith.test:abc"
        )

        runtime.compile_managed_agent(DeepAgentDefinition({"model": "test"}))

        assert managed_tools_headers(DEPLOYMENT_KEY)

    def test_a_run_without_a_pod_token_leaves_gateway_calls_unsigned(
        self, agent_auth: FakeAgentAuth, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LANGSMITH_AGENT_AUTH_POD_TOKEN_PATH")

        runtime.compile_managed_agent(DeepAgentDefinition({"model": "test"}))
        headers = gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))

        assert AGENT_ACCESS_TOKEN_HEADER not in headers
        assert agent_auth.mints == []


class TestManagedToolsCalls:
    def test_a_call_with_the_deployment_key_carries_the_managed_tools_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        headers = managed_tools_headers(DEPLOYMENT_KEY)

        assert headers == {AGENT_ACCESS_TOKEN_HEADER: active_tokens.token(MANAGED_TOOLS)}

    def test_a_call_with_another_key_carries_no_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        assert managed_tools_headers("lsv2_pt_user") == {}

    def test_an_mcp_call_keeps_its_managed_tools_token_when_the_gateway_shares_its_origin(
        self, shared_origin_tokens: AgentAccessTokens, agent_auth: FakeAgentAuth
    ) -> None:
        sent = asyncio.run(mcp_call_headers(MANAGED_TOOLS_SERVER, DEPLOYMENT_KEY))

        assert [mint["resource"] for mint in agent_auth.mints] == [MANAGED_TOOLS]
        assert sent[AGENT_ACCESS_TOKEN_HEADER] == shared_origin_tokens.token(MANAGED_TOOLS)

    def test_a_langsmith_url_outside_managed_tools_carries_no_token(
        self, active_tokens: AgentAccessTokens
    ) -> None:
        assert managed_tools_headers(DEPLOYMENT_KEY, f"{AGENT_AUTH}/v1/mcp") == {}

    def test_no_header_without_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            agent_access_token, "_process_tokens", agent_access_token._ProcessTokens()
        )
        agent_access_token.set_agent_access_tokens_for_tests(None)

        assert managed_tools_headers(DEPLOYMENT_KEY) == {}

    @pytest.mark.usefixtures("pod")
    def test_a_lookup_before_any_run_leaves_gateway_calls_unsigned(self) -> None:
        assert managed_tools_headers(DEPLOYMENT_KEY)

        headers = gateway_headers(f"{GATEWAY}/v1/responses", bearer(DEPLOYMENT_KEY))

        assert AGENT_ACCESS_TOKEN_HEADER not in headers
