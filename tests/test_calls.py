import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx
import pytest

from llmkit import (
    AnthropicProvider,
    CompletionRequest,
    LLMClient,
    Message,
    ProviderError,
    Settings,
    request_id,
)
from llmkit.logging import JsonFormatter

STREAM = (Path(__file__).parent / "fixtures" / "anthropic_stream.sse").read_bytes()
REPLY = {
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 25, "output_tokens": 15},
}
EXPECTED = {
    "provider": "AnthropicProvider",
    "model": "claude-haiku-5-5",
    "provider_request_id": "req_1",
    "finish_reason": "stop",
    "input_tokens": 25,
    "output_tokens": 15,
    "cost_usd": pytest.approx(0.00001),
    "attempts": 2,
    "error": None,
}


def _request(model: str = "claude-haiku-5-5") -> CompletionRequest:
    return CompletionRequest(model=model, messages=[Message(role="user", content="hi")])


def _client(settings: Settings, *replies: httpx.Response) -> LLMClient:
    remaining = list(replies)
    transport = httpx.MockTransport(lambda _: remaining.pop(0))
    return LLMClient(settings, transport=transport, provider=AnthropicProvider())


def _call_line(caplog: pytest.LogCaptureFixture) -> dict[str, Any]:
    """The only "llm call" line, as written by configure()'s formatter."""
    [record] = [r for r in caplog.records if r.getMessage() == "llm call"]
    return json.loads(JsonFormatter().format(record))


@pytest.fixture(autouse=True)
def capture_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_logs_one_line_per_call_with_all_fields(
    settings: Settings, caplog: pytest.LogCaptureFixture, streamed: bool
) -> None:
    headers = {"request-id": "req_1"}
    reply = httpx.Response(200, json=REPLY, headers=headers)
    if streamed:
        reply = httpx.Response(200, content=STREAM, headers=headers)
    request_id.set("app-1")

    async with _client(settings, httpx.Response(429), reply) as client:
        if streamed:
            async for _ in client.stream(_request()):
                pass
        else:
            await client.complete(_request())

    line = _call_line(caplog)
    assert line["ts"]
    assert line["level"] == "INFO"
    assert line["request_id"] == "app-1"
    assert line["latency_ms"] >= 0
    assert {key: line[key] for key in EXPECTED} == EXPECTED


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_logs_failed_call(
    settings: Settings, caplog: pytest.LogCaptureFixture, streamed: bool
) -> None:
    async with _client(settings, httpx.Response(400, text="private detail")) as client:
        with pytest.raises(ProviderError):
            if streamed:
                await anext(client.stream(_request()))
            else:
                await client.complete(_request())

    line = _call_line(caplog)
    assert line["level"] == "ERROR"
    assert line["error"] == "provider returned status 400"
    assert line["attempts"] == 1
    assert line["cost_usd"] is None
    assert "private detail" not in str(line)


async def test_unknown_model_is_logged_without_cost(
    settings: Settings, caplog: pytest.LogCaptureFixture, recwarn: pytest.WarningsRecorder
) -> None:
    async with _client(settings, httpx.Response(200, json=REPLY)) as client:
        await client.complete(_request("unknown-model"))

    line = _call_line(caplog)
    assert (line["input_tokens"], line["cost_usd"]) == (25, None)
    assert not recwarn.list


async def test_logs_stream_stopped_early(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    async with _client(settings, httpx.Response(200, content=STREAM)) as client:
        async with aclosing(client.stream(_request())) as events:
            await anext(events)

    line = _call_line(caplog)
    assert line["error"] == "stopped by the caller"
    assert line["level"] == "INFO"


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_cancelled_call_is_not_an_error(
    settings: Settings, caplog: pytest.LogCaptureFixture, streamed: bool
) -> None:
    """Web servers cancel the task when their client disconnects."""
    waiting = asyncio.Event()

    async def hang() -> AsyncIterator[bytes]:
        waiting.set()
        await asyncio.Event().wait()
        yield b""

    async def call() -> None:
        async with _client(settings, httpx.Response(200, content=hang())) as client:
            if streamed:
                await anext(client.stream(_request()))
            else:
                await client.complete(_request())

    task = asyncio.create_task(call())
    async with asyncio.timeout(2):
        await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    line = _call_line(caplog)
    assert line["error"] == "stopped by the caller"
    assert line["level"] == "INFO"


async def test_stopping_at_the_last_event_is_not_an_error(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    async with _client(settings, httpx.Response(200, content=STREAM)) as client:
        async with aclosing(client.stream(_request())) as events:
            async for event in events:
                if event.finish_reason is not None:
                    break

    line = _call_line(caplog)
    assert line["error"] is None
    assert line["output_tokens"] == 15


async def test_request_id_from_an_earlier_attempt_is_not_kept(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    replies = [httpx.Response(503, headers={"request-id": "old"}), httpx.Response(200, json=REPLY)]
    async with _client(settings, *replies) as client:
        await client.complete(_request())

    assert _call_line(caplog)["provider_request_id"] is None
