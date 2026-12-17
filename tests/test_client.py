"""Use real SDK request hooks and an in-memory HTTP transport."""

import asyncio
import json
from contextvars import ContextVar

import httpx
import pytest
from aion.api.model_service_client import AionModelClientConfig
from aion.core.runtime.context import AionRuntimeContext, ForwardedAttribution

from agent_attention import _client

REQUEST = {
    "model": "example/test",
    "state": {"current": "private"},
    "questions": {"work": {"type": "noul", "instructions": "Work?"}},
}
ANSWER = {"answers": {"work": {"type": "noul", "noul": 0.875}}}


@pytest.fixture
def clients(monkeypatch):
    opened = []
    config = AionModelClientConfig("https://model.test/v1", "example")
    monkeypatch.setattr(_client, "aion_openai_config", lambda: config)
    constructor = _client.AsyncOpenAI

    def create(**kwargs):
        assert kwargs["max_retries"] == 0
        opened.append(constructor(**kwargs))
        return opened[-1]

    monkeypatch.setattr(_client, "AsyncOpenAI", create)
    yield opened
    assert opened and all(client.is_closed() for client in opened)


async def test_isolation(monkeypatch, clients):
    current = ContextVar("invocation")
    monkeypatch.setattr(
        "aion.api.callback_attribution.get_aion_runtime_context", current.get
    )
    seen = []

    async def send(_, request):
        await asyncio.sleep(0)
        assert request.url.path == "/alpha/decisions"
        seen.append(
            (
                request.headers["Aion-Usage-Attribution"],
                json.loads(request.content)["state"],
            )
        )
        return httpx.Response(200, json=ANSWER)

    async def run(tag):
        current.set(AionRuntimeContext(callback_attribution=ForwardedAttribution(tag)))
        result, _, _ = await _client.evaluate({**REQUEST, "state": tag}, None)
        assert result == {"work": 0.875}

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    await asyncio.gather(run("one"), run("two"))
    assert sorted(seen) == [("one", "one"), ("two", "two")]
    assert len(clients) == 2


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"answers": {}},
        {"answers": {"other": {}}},
        {"answers": {"work": {"type": "choice", "noul": 0.7}}},
        *[
            {"answers": {"work": {"type": "noul", "noul": x}}}
            for x in ("1", True, None, 1.2, -0.1, float("nan"), float("inf"))
        ],
    ],
)
async def test_invalid_answers(monkeypatch, clients, body):
    async def invalid(*_):
        return body

    monkeypatch.setattr(_client, "create_decision_async", invalid)
    assert (await _client.evaluate(REQUEST, "direct"))[0] is None


@pytest.mark.parametrize("status", [429, 503, 200])
async def test_no_retries_or_content_in_diagnostic(
    monkeypatch, clients, caplog, status
):
    calls = []

    async def send(_, request):
        calls.append(request)
        return httpx.Response(
            status, content=b"private", headers={"content-type": "application/json"}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    assert (await _client.evaluate(REQUEST, "mention"))[0] is None
    assert len(calls) == 1
    assert "private" not in caplog.text
    assert "shortcut=mention" in caplog.text
    if status != 200:
        assert f"status={status}" in caplog.text


async def test_timeout_and_cancellation(monkeypatch, clients):
    started = asyncio.Event()

    async def stall(*_):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_client, "create_decision_async", stall)
    assert _client._TIMEOUT_SECONDS == 8
    task = asyncio.create_task(_client.evaluate(REQUEST, None))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    monkeypatch.setattr(_client, "_TIMEOUT_SECONDS", 0.01)
    assert (await _client.evaluate(REQUEST, None))[0] is None


@pytest.mark.parametrize(
    "cost,expected",
    [
        (0, 0),
        (0.125, 0.125),
        (True, None),
        (-1, None),
        (float("inf"), None),
        (None, None),
    ],
)
async def test_quote_is_optional_and_never_coerced(
    clients, monkeypatch, cost, expected
):
    async def respond(client, request):
        return {
            "answers": {k: {"type": "noul", "noul": 0.7} for k in request["questions"]},
            "usage": {"cost": cost},
        }

    monkeypatch.setattr(_client, "create_decision_async", respond)
    scores, _, credits = await _client.evaluate(REQUEST, None)
    assert scores and credits == expected
