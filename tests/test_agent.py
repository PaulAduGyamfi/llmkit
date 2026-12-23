import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from llmkit import (
    AgentResult,
    AgentTool,
    AnthropicProvider,
    CompletionRequest,
    LLMClient,
    Message,
    Settings,
    Usage,
    run_agent,
)

REQUEST = CompletionRequest(model="m", messages=[Message(role="user", content="Weather in Oslo?")])


class City(BaseModel):
    city: str


async def _get_weather(args: City) -> str:
    if args.city == "Atlantis":
        raise RuntimeError("secret detail")
    return f"rain in {args.city}"


WEATHER = AgentTool(
    name="get_weather", description="Weather for a city.", args=City, run=_get_weather
)


def _reply(stop_reason: str, *blocks: dict[str, Any]) -> httpx.Response:
    usage = {"input_tokens": 10, "output_tokens": 5}
    return httpx.Response(
        200, json={"model": "m", "content": blocks, "stop_reason": stop_reason, "usage": usage}
    )


def _asks_for(name: str, args: dict[str, Any]) -> httpx.Response:
    return _reply(
        "tool_use",
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "call_1", "name": name, "input": args},
    )


def _says(text: str) -> httpx.Response:
    return _reply("end_turn", {"type": "text", "text": text})


async def _run(
    settings: Settings, replies: list[httpx.Response], max_steps: int = 10
) -> tuple[AgentResult, list[dict[str, Any]]]:
    """Return the result and the body of each request sent."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return replies.pop(0)

    transport = httpx.MockTransport(handler)
    async with LLMClient(settings, transport=transport, provider=AnthropicProvider()) as client:
        return await run_agent(client, REQUEST, [WEATHER], max_steps=max_steps), bodies


async def test_runs_tool_and_returns_final_reply(settings: Settings) -> None:
    replies = [_asks_for("get_weather", {"city": "Oslo"}), _says("Bring an umbrella.")]
    result, bodies = await _run(settings, replies)

    assert result.text == "Bring an umbrella."
    assert result.finish_reason == "stop"
    assert result.steps == 2
    assert result.usage == Usage(input_tokens=20, output_tokens=10)
    assert [m.role for m in result.messages] == ["user", "assistant", "tool", "assistant"]
    assert len(REQUEST.messages) == 1

    assert bodies[0]["tools"][0]["input_schema"] == City.model_json_schema()
    _, assistant, tool_result = bodies[1]["messages"]
    assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig"}
    assert tool_result["content"][0]["content"] == "rain in Oslo"


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("missing", {}, "Error: there is no tool named 'missing'"),
        ("get_weather", {"town": "Oslo"}, "Error: invalid arguments"),
        ("get_weather", {"city": "Atlantis"}, "Error: the tool failed with RuntimeError"),
    ],
)
async def test_tool_problems_are_sent_to_the_model(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    name: str,
    args: dict[str, Any],
    expected: str,
) -> None:
    with caplog.at_level(logging.ERROR):
        result, _ = await _run(settings, [_asks_for(name, args), _says("Sorry.")])

    output = result.messages[2].content
    assert output.startswith(expected)
    assert "secret detail" not in output
    assert ("secret detail" in caplog.text) == (args == {"city": "Atlantis"})


async def test_stops_at_max_steps(settings: Settings) -> None:
    replies = [_asks_for("get_weather", {"city": "Oslo"}) for _ in range(3)]
    result, bodies = await _run(settings, replies, max_steps=2)

    assert result.finish_reason == "max_steps"
    assert result.steps == 2
    assert len(bodies) == 2
    assert result.messages[-1].role == "tool"


async def test_max_steps_must_be_positive(settings: Settings) -> None:
    with pytest.raises(ValueError, match="max_steps"):
        await _run(settings, [], max_steps=0)
