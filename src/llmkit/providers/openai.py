from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, Field

from llmkit.types import (
    CompletionRequest,
    CompletionResult,
    Message,
    ProviderError,
    StreamEvent,
    ToolCall,
    Usage,
)

# A reply that ended for one of these reasons may contain half-written tool calls.
CUT_OFF = {"length", "content_filter"}


class _Function(BaseModel):
    name: str
    arguments: str


class _ToolCall(BaseModel):
    id: str
    function: _Function


class _ChatMessage(BaseModel):
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _ChatChoice(BaseModel):
    message: _ChatMessage
    finish_reason: str | None = None


class _ChatUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class _ChatResponse(BaseModel):
    model: str
    choices: list[_ChatChoice] = Field(min_length=1)
    usage: _ChatUsage | None = None


class _FunctionDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None


class _ToolCallDelta(BaseModel):
    index: int
    id: str | None = None
    function: _FunctionDelta = _FunctionDelta()


class _ChatDelta(BaseModel):
    content: str | None = None
    tool_calls: list[_ToolCallDelta] | None = None


class _ChatChunkChoice(BaseModel):
    delta: _ChatDelta
    finish_reason: str | None = None


class _ChatChunk(BaseModel):
    choices: list[_ChatChunkChoice] = []
    usage: _ChatUsage | None = None
    error: Any = None


class OpenAICompatibleProvider:
    path = "/chat/completions"

    def headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"}

    def build_body(self, req: CompletionRequest) -> dict[str, Any]:
        body = req.model_dump(exclude_none=True, exclude={"messages", "tools", "extra_body"})
        body["messages"] = [_message_body(message) for message in req.messages]
        if req.tools:
            body["tools"] = [
                {"type": "function", "function": tool.model_dump()} for tool in req.tools
            ]
        return {**body, **req.extra_body}

    def parse_response(self, body: bytes) -> CompletionResult:
        response = _ChatResponse.model_validate_json(body)
        choice = response.choices[0]
        tool_calls: list[ToolCall] = []
        if choice.finish_reason not in CUT_OFF:
            tool_calls = [
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments or "{}",
                )
                for call in choice.message.tool_calls or []
            ]
        return CompletionResult(
            text=choice.message.content or "",
            model=response.model,
            finish_reason=choice.finish_reason,
            usage=_usage(response.usage),
            tool_calls=tool_calls,
        )

    def build_stream_body(self, req: CompletionRequest) -> dict[str, Any]:
        # Without include_usage, the stream carries no token counts.
        return {
            **self.build_body(req),
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    async def parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        text = ""
        tool_calls: dict[int, ToolCall] = {}
        finish_reason: str | None = None
        usage: Usage | None = None

        async for data in events:
            if data == "[DONE]":
                if finish_reason in CUT_OFF:
                    tool_calls = {}
                for call in tool_calls.values():
                    call.arguments = call.arguments or "{}"
                message = Message(
                    role="assistant", content=text, tool_calls=list(tool_calls.values())
                )
                yield StreamEvent(finish_reason=finish_reason, usage=usage, message=message)
                return

            chunk = _ChatChunk.model_validate_json(data)
            if chunk.error is not None:
                raise ProviderError(
                    "provider reported an error in the stream", status_code=200, body=data
                )
            usage = _usage(chunk.usage) or usage
            # The usage chunk has no choices.
            for choice in chunk.choices:
                finish_reason = choice.finish_reason or finish_reason
                for part in choice.delta.tool_calls or []:
                    _add_tool_call_part(tool_calls, part)
                if choice.delta.content:
                    text += choice.delta.content
                    yield StreamEvent(text=choice.delta.content)

        raise ProviderError("stream ended before it was complete", status_code=200)


def _message_body(message: Message) -> dict[str, Any]:
    body: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_call_id is not None:
        body["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        body["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    return body


def _usage(usage: _ChatUsage | None) -> Usage | None:
    if usage is None:
        return None
    return Usage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)


def _add_tool_call_part(tool_calls: dict[int, ToolCall], part: _ToolCallDelta) -> None:
    """The first part of a call has its id and name. The arguments arrive in pieces."""
    call = tool_calls.setdefault(part.index, ToolCall(id="", name="", arguments=""))
    call.id = part.id or call.id
    call.name = part.function.name or call.name
    call.arguments += part.function.arguments or ""
