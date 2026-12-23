import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from llmkit import (
    AnthropicProvider,
    CompletionRequest,
    LLMClient,
    Message,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    Settings,
    StreamEvent,
    Usage,
)

FIXTURES = Path(__file__).parent / "fixtures"
OPENAI_STREAM = (FIXTURES / "openai_stream.sse").read_bytes()
ANTHROPIC_STREAM = (FIXTURES / "anthropic_stream.sse").read_bytes()

REQUEST = CompletionRequest(model="test-model", messages=[Message(role="user", content="hi")])
EXPECTED = [
    StreamEvent(text="Hello"),
    StreamEvent(text="!"),
    StreamEvent(
        finish_reason="stop",
        usage=Usage(input_tokens=25, output_tokens=15),
        message=Message(role="assistant", content="Hello!"),
    ),
]
OVERLOADED = (
    b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error",'
    b' "message": "Overloaded"}}\n\n'
)

both_providers = pytest.mark.parametrize(
    ("provider", "recording"),
    [(OpenAICompatibleProvider(), OPENAI_STREAM), (AnthropicProvider(), ANTHROPIC_STREAM)],
    ids=["openai", "anthropic"],
)


class FakeServer:
    """Answers each request with the next reply. An exception is raised instead of sent."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def _run(
    settings: Settings, provider: Provider, server: FakeServer
) -> tuple[list[StreamEvent], ProviderError | None]:
    """Return the events yielded and the error that ended the stream, if any."""
    events: list[StreamEvent] = []
    transport = httpx.MockTransport(server)
    async with LLMClient(settings, transport=transport, provider=provider) as client:
        try:
            async for event in client.stream(REQUEST):
                events.append(event)
        except ProviderError as e:
            return events, e
    return events, None


async def _body_then_drop(body: bytes) -> AsyncIterator[bytes]:
    yield body
    raise httpx.ReadError("simulated")


@both_providers
async def test_both_providers_yield_the_same_events(
    settings: Settings, provider: Provider, recording: bytes
) -> None:
    server = FakeServer(httpx.Response(200, content=recording))

    assert await _run(settings, provider, server) == (EXPECTED, None)
    assert json.loads(server.requests[0].content)["stream"] is True


@pytest.mark.parametrize(
    ("provider", "filename", "usage"),
    [
        (
            OpenAICompatibleProvider(),
            "openai_recorded.sse",
            Usage(input_tokens=25, output_tokens=35),
        ),
        (AnthropicProvider(), "anthropic_recorded.sse", Usage(input_tokens=37, output_tokens=16)),
    ],
    ids=["openai", "anthropic"],
)
async def test_live_recordings_yield_the_same_reply(
    settings: Settings, provider: Provider, filename: str, usage: Usage
) -> None:
    """Real replies to one prompt. Providers split the text and count tokens differently."""
    server = FakeServer(httpx.Response(200, content=(FIXTURES / filename).read_bytes()))

    events, error = await _run(settings, provider, server)

    assert error is None
    *text_events, last = events
    text = "".join(event.text for event in text_events)
    assert text == "one two three four five six seven eight nine ten"
    assert text_events == [StreamEvent(text=event.text) for event in text_events]
    message = Message(role="assistant", content=text)
    assert last == StreamEvent(finish_reason="stop", usage=usage, message=message)


async def test_openai_stream_requests_usage(settings: Settings) -> None:
    server = FakeServer(httpx.Response(200, content=OPENAI_STREAM))
    await _run(settings, OpenAICompatibleProvider(), server)

    body = json.loads(server.requests[0].content)
    assert body["stream_options"] == {"include_usage": True}


@both_providers
async def test_retries_before_first_event(
    settings: Settings, provider: Provider, recording: bytes
) -> None:
    server = FakeServer(
        httpx.Response(529),
        httpx.Response(200, content=_body_then_drop(b": connected\n\n")),
        httpx.Response(200, content=recording),
    )

    assert await _run(settings, provider, server) == (EXPECTED, None)
    assert len(server.requests) == 3


async def test_retries_anthropic_overload_before_first_event(settings: Settings) -> None:
    server = FakeServer(
        httpx.Response(200, content=OVERLOADED),
        httpx.Response(200, content=ANTHROPIC_STREAM),
    )

    assert await _run(settings, AnthropicProvider(), server) == (EXPECTED, None)
    assert len(server.requests) == 2


@both_providers
async def test_dropped_connection_after_first_event_raises(
    settings: Settings, provider: Provider, recording: bytes
) -> None:
    partial = recording[: recording.index(b"Hello") + 200]
    server = FakeServer(httpx.Response(200, content=_body_then_drop(partial)))

    events, error = await _run(settings, provider, server)

    assert events[0] == StreamEvent(text="Hello")
    assert error is not None
    assert isinstance(error.__cause__, httpx.ReadError)
    assert len(server.requests) == 1


async def test_anthropic_overload_after_first_event_raises(settings: Settings) -> None:
    end = ANTHROPIC_STREAM.index(b"event: content_block_stop")
    server = FakeServer(httpx.Response(200, content=ANTHROPIC_STREAM[:end] + OVERLOADED))

    events, error = await _run(settings, AnthropicProvider(), server)

    assert events == EXPECTED[:2]
    assert error is not None
    assert error.status_code == 529
    assert len(server.requests) == 1


async def test_openai_error_in_stream_raises(settings: Settings) -> None:
    data = '{"error": {"message": "boom", "type": "server_error"}}'
    server = FakeServer(httpx.Response(200, text=f"data: {data}\n\n"))

    events, error = await _run(settings, OpenAICompatibleProvider(), server)

    assert events == []
    assert error is not None
    assert error.body == data


@both_providers
async def test_truncated_stream_raises(
    settings: Settings, provider: Provider, recording: bytes
) -> None:
    last_event = recording.rstrip().rindex(b"\n\n") + 2
    server = FakeServer(httpx.Response(200, content=recording[:last_event]))

    events, error = await _run(settings, provider, server)

    assert events == EXPECTED[:2]
    assert error is not None
    assert "before it was complete" in str(error)


@both_providers
@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (httpx.Response(401, text="bad key"), 401),
        (httpx.Response(200, text="data: not json\n\n"), 200),
        (httpx.ReadTimeout("simulated"), None),
    ],
    ids=["401", "invalid", "read-timeout"],
)
async def test_does_not_retry(
    settings: Settings,
    provider: Provider,
    recording: bytes,
    reply: httpx.Response | Exception,
    status: int | None,
) -> None:
    server = FakeServer(reply)

    events, error = await _run(settings, provider, server)

    assert events == []
    assert error is not None
    assert error.status_code == status
    assert len(server.requests) == 1


async def test_raises_after_retries_are_exhausted(settings: Settings) -> None:
    server = FakeServer(*[httpx.Response(503, text="busy") for _ in range(3)])

    _, error = await _run(settings, OpenAICompatibleProvider(), server)

    assert error is not None
    assert (error.status_code, error.body) == (503, "busy")
    assert len(server.requests) == 3


async def test_anthropic_skips_thinking_and_uses_latest_usage() -> None:
    async def events() -> AsyncIterator[str]:
        yield '{"type": "message_start", "message": {"usage": {"input_tokens": 1}}}'
        yield (
            '{"type": "content_block_start",'
            ' "content_block": {"type": "thinking", "thinking": "", "signature": ""}}'
        )
        yield '{"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": ""}}'
        yield (
            '{"type": "content_block_delta",'
            ' "delta": {"type": "signature_delta", "signature": "s"}}'
        )
        yield '{"type": "something_new", "extra": 1}'
        yield (
            '{"type": "message_delta", "delta": {"stop_reason": "max_tokens"},'
            ' "usage": {"input_tokens": 30, "output_tokens": 9}}'
        )
        yield '{"type": "message_stop"}'

    assert [event async for event in AnthropicProvider().parse_stream(events())] == [
        StreamEvent(
            finish_reason="length",
            usage=Usage(input_tokens=30, output_tokens=9),
            message=Message(
                role="assistant",
                content="",
                provider_content=[{"type": "thinking", "thinking": "", "signature": "s"}],
            ),
        )
    ]


async def test_stream_outside_context_manager_raises(settings: Settings) -> None:
    with pytest.raises(RuntimeError):
        await anext(LLMClient(settings).stream(REQUEST))
