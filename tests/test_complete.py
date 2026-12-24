import json
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from llmkit import (
    AnthropicProvider,
    CompletionRequest,
    CompletionResult,
    LLMClient,
    Message,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    Settings,
    Usage,
)

REQUEST = CompletionRequest(
    model="test-model",
    messages=[Message(role="system", content="be nice"), Message(role="user", content="hi")],
)


@dataclass
class Case:
    """One provider with the HTTP exchange it should produce for REQUEST."""

    provider: Provider
    url: str
    auth_header: tuple[str, str]
    body: dict[str, Any]
    response: dict[str, Any]
    empty_response: dict[str, Any]
    provider_content: list[dict[str, Any]] | None


OPENAI = Case(
    provider=OpenAICompatibleProvider(),
    url="http://test/v1/chat/completions",
    auth_header=("Authorization", "Bearer test-key"),
    body={
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hi"},
        ],
    },
    response={
        "id": "chatcmpl-1",
        "model": "test-model-001",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    },
    empty_response={
        "model": "test-model-001",
        "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5},
    },
    provider_content=None,
)

ANTHROPIC = Case(
    provider=AnthropicProvider(),
    url="http://test/v1/messages",
    auth_header=("x-api-key", "test-key"),
    body={
        "model": "test-model",
        "system": "be nice",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16000,
    },
    response={
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "test-model-001",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "text", "text": "hel"},
            {"type": "text", "text": "lo"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 5, "cache_read_input_tokens": 0},
    },
    empty_response={
        "model": "test-model-001",
        "content": [{"type": "thinking", "thinking": "", "signature": "abc"}],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 3, "output_tokens": 5},
    },
    provider_content=[
        {"type": "thinking", "thinking": "", "signature": "abc"},
        {"type": "text", "text": "hel"},
        {"type": "text", "text": "lo"},
    ],
)


@pytest.fixture(params=[OPENAI, ANTHROPIC], ids=["openai", "anthropic"])
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


async def test_complete_sends_request_and_parses_result(case: Case) -> None:
    settings = Settings(provider_api_key="test-key", base_url="http://test/v1")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=case.response)

    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        result = await client.complete(REQUEST)

    assert result == CompletionResult(
        text="hello",
        model="test-model-001",
        finish_reason="stop",
        usage=Usage(input_tokens=3, output_tokens=5),
        provider_content=case.provider_content,
    )
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert str(requests[0].url) == case.url
    assert json.loads(requests[0].content) == case.body

    name, value = case.auth_header
    assert requests[0].headers[name] == value
    sent_auth = {"authorization", "x-api-key"} & set(requests[0].headers)
    assert sent_auth == {name.lower()}


async def test_complete_returns_empty_text_when_truncated(settings: Settings, case: Case) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=case.empty_response))
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        result = await client.complete(REQUEST)

    assert result.text == ""
    assert result.finish_reason == "length"


async def test_complete_raises_provider_error_on_error_status(
    settings: Settings, case: Case
) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(401, text="bad key"))
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        with pytest.raises(ProviderError) as exc_info:
            await client.complete(REQUEST)

    assert exc_info.value.status_code == 401
    assert exc_info.value.body == "bad key"


async def test_complete_raises_provider_error_on_transport_error(case: Case) -> None:
    settings = Settings(provider_api_key="test-key", base_url="http://test", max_retries=0)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("simulated")

    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        with pytest.raises(ProviderError) as exc_info:
            await client.complete(REQUEST)

    assert exc_info.value.status_code is None
    assert isinstance(exc_info.value.__cause__, httpx.ConnectTimeout)


@pytest.mark.parametrize("body", ["not json", '{"unexpected": true}'])
async def test_complete_raises_provider_error_on_invalid_body(
    settings: Settings, case: Case, body: str
) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        with pytest.raises(ProviderError) as exc_info:
            await client.complete(REQUEST)

    assert exc_info.value.status_code == 200
    assert exc_info.value.body == body


@pytest.mark.parametrize("error", [httpx.ReadError, httpx.RemoteProtocolError])
async def test_complete_retries_dropped_connection(
    settings: Settings, case: Case, error: type[httpx.TransportError]
) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            raise error("simulated")
        return httpx.Response(200, json=case.response)

    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        result = await client.complete(REQUEST)

    assert result.text == "hello"
    assert calls["count"] == 2


async def test_complete_does_not_retry_read_timeout(settings: Settings, case: Case) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        raise httpx.ReadTimeout("simulated")

    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=case.provider) as client:
        with pytest.raises(ProviderError) as exc_info:
            await client.complete(REQUEST)

    assert calls["count"] == 1
    assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)


async def test_anthropic_rejects_temperature_without_sending(settings: Settings) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json=ANTHROPIC.response)

    req = REQUEST.model_copy(update={"temperature": 0.0})
    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=AnthropicProvider()) as client:
        with pytest.raises(ProviderError, match="temperature"):
            await client.complete(req)

    assert calls["count"] == 0
