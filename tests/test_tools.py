import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from llmkit import (
    AnthropicProvider,
    CompletionRequest,
    Message,
    OpenAICompatibleProvider,
    Provider,
    StreamEvent,
    Tool,
    ToolCall,
)

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
WEATHER = Tool(name="get_weather", description="Weather for a city.", parameters=SCHEMA)
CALLS = [
    ToolCall(id="call_1", name="get_weather", arguments='{"city": "Oslo"}'),
    ToolCall(id="call_2", name="get_weather", arguments='{"city": "Boston"}'),
]
REQUEST = CompletionRequest(
    model="m",
    messages=[
        Message(role="user", content="hi"),
        Message(role="assistant", content="Checking.", tool_calls=CALLS),
        Message(role="tool", content="rain", tool_call_id="call_1"),
        Message(role="tool", content="sun", tool_call_id="call_2"),
    ],
    tools=[WEATHER],
)

ANTHROPIC_BLOCKS: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
    {"type": "text", "text": "Checking."},
    {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Oslo"}},
    {"type": "tool_use", "id": "call_2", "name": "get_weather", "input": {"city": "Boston"}},
]


def _openai_response(finish_reason: str) -> bytes:
    calls = [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
        for c in CALLS
    ]
    message = {"role": "assistant", "content": "Checking.", "tool_calls": calls}
    choice = {"message": message, "finish_reason": finish_reason}
    return json.dumps({"model": "m", "choices": [choice]}).encode()


def _anthropic_response(stop_reason: str) -> bytes:
    usage = {"input_tokens": 1, "output_tokens": 2}
    return json.dumps(
        {"model": "m", "content": ANTHROPIC_BLOCKS, "stop_reason": stop_reason, "usage": usage}
    ).encode()


def _openai_stream(finish_reason: str) -> list[str]:
    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        return json.dumps({"choices": [{"delta": delta, "finish_reason": finish_reason}]})

    def part(index: int, **fields: Any) -> str:
        return chunk({"tool_calls": [{"index": index, **fields}]})

    return [
        chunk({"content": "Checking."}),
        part(0, id="call_1", function={"name": "get_weather", "arguments": ""}),
        part(0, function={"arguments": '{"city": '}),
        part(0, function={"arguments": '"Oslo"}'}),
        part(1, id="call_2", function={"name": "get_weather", "arguments": '{"city": "Boston"}'}),
        chunk({}, finish_reason),
        "[DONE]",
    ]


def _anthropic_stream(stop_reason: str) -> list[str]:
    def start(**block: Any) -> dict[str, Any]:
        return {"type": "content_block_start", "content_block": block}

    def delta(**fields: Any) -> dict[str, Any]:
        return {"type": "content_block_delta", "delta": fields}

    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 1}}},
        start(type="thinking", thinking="", signature=""),
        delta(type="thinking_delta", thinking="hmm"),
        delta(type="signature_delta", signature="sig"),
        start(type="text", text=""),
        delta(type="text_delta", text="Checking."),
        start(type="tool_use", id="call_1", name="get_weather", input={}),
        delta(type="input_json_delta", partial_json=""),
        delta(type="input_json_delta", partial_json='{"city": '),
        delta(type="input_json_delta", partial_json='"Oslo"}'),
        start(type="tool_use", id="call_2", name="get_weather", input={}),
        delta(type="input_json_delta", partial_json='{"city": "Boston"}'),
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]
    return [json.dumps(event) for event in events]


async def _last_event(provider: Provider, stream: list[str]) -> StreamEvent:
    async def events() -> AsyncIterator[str]:
        for data in stream:
            yield data

    return [event async for event in provider.parse_stream(events())][-1]


def test_openai_request_with_tools() -> None:
    body = OpenAICompatibleProvider().build_body(REQUEST)

    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city.",
                "parameters": SCHEMA,
            },
        }
    ]
    _, assistant, *results = body["messages"]
    assert assistant["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'},
    }
    assert results == [
        {"role": "tool", "content": "rain", "tool_call_id": "call_1"},
        {"role": "tool", "content": "sun", "tool_call_id": "call_2"},
    ]


def test_anthropic_request_with_tools() -> None:
    body = AnthropicProvider().build_body(REQUEST)

    assert body["tools"] == [
        {"name": "get_weather", "description": "Weather for a city.", "input_schema": SCHEMA}
    ]
    assert body["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": ANTHROPIC_BLOCKS[1:]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "rain"},
                {"type": "tool_result", "tool_use_id": "call_2", "content": "sun"},
            ],
        },
    ]


@pytest.mark.parametrize(
    "provider", [OpenAICompatibleProvider(), AnthropicProvider()], ids=["openai", "anthropic"]
)
def test_extra_body_is_added_to_the_request(provider: Provider) -> None:
    req = REQUEST.model_copy(update={"extra_body": {"reasoning_effort": "none"}})

    expected = {**provider.build_body(REQUEST), "reasoning_effort": "none"}
    assert provider.build_body(req) == expected
    assert "extra_body" not in expected


def test_openai_parses_tool_calls() -> None:
    result = OpenAICompatibleProvider().parse_response(_openai_response("tool_calls"))

    assert result.finish_reason == "tool_calls"
    assert result.message == Message(role="assistant", content="Checking.", tool_calls=CALLS)


def test_anthropic_parses_tool_calls_and_sends_blocks_back_unchanged() -> None:
    provider = AnthropicProvider()
    result = provider.parse_response(_anthropic_response("tool_use"))

    assert result.finish_reason == "tool_calls"
    assert result.text == "Checking."
    assert result.tool_calls == CALLS

    body = provider.build_body(CompletionRequest(model="m", messages=[result.message]))
    assert body["messages"] == [{"role": "assistant", "content": ANTHROPIC_BLOCKS}]


@pytest.mark.parametrize(
    ("provider", "stream", "response"),
    [
        (
            OpenAICompatibleProvider(),
            _openai_stream("tool_calls"),
            _openai_response("tool_calls"),
        ),
        (AnthropicProvider(), _anthropic_stream("tool_use"), _anthropic_response("tool_use")),
    ],
    ids=["openai", "anthropic"],
)
async def test_streamed_message_matches_complete(
    provider: Provider, stream: list[str], response: bytes
) -> None:
    last = await _last_event(provider, stream)

    assert last.finish_reason == "tool_calls"
    assert last.message == provider.parse_response(response).message


@pytest.mark.parametrize(
    ("provider", "stream", "response"),
    [
        (OpenAICompatibleProvider(), _openai_stream("length"), _openai_response("length")),
        (AnthropicProvider(), _anthropic_stream("max_tokens"), _anthropic_response("max_tokens")),
    ],
    ids=["openai", "anthropic"],
)
async def test_cut_off_tool_calls_are_dropped(
    provider: Provider, stream: list[str], response: bytes
) -> None:
    last = await _last_event(provider, stream)

    assert last.finish_reason == "length"
    assert last.message is not None
    assert last.message.tool_calls == []
    assert "tool_use" not in str(last.message.provider_content)
    assert last.message == provider.parse_response(response).message
