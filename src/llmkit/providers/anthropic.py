import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel

from llmkit.types import (
    CompletionRequest,
    CompletionResult,
    Message,
    ProviderError,
    StreamEvent,
    ToolCall,
    Usage,
)


class _Block(BaseModel):
    """The fields llmkit reads from a content block. The raw block is kept as well."""

    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict[str, Any] = {}


class _Response(BaseModel):
    model: str
    content: list[dict[str, Any]]
    stop_reason: str | None = None
    usage: Usage


# One model per stream event that parse_stream() reads.


class _Event(BaseModel):
    type: str


class _MessageStart(BaseModel):
    class Message(BaseModel):
        class StartUsage(BaseModel):
            input_tokens: int

        usage: StartUsage

    message: Message


class _ContentBlockStart(BaseModel):
    content_block: dict[str, Any]


class _ContentBlockDelta(BaseModel):
    class Delta(BaseModel):
        type: str
        text: str = ""
        thinking: str = ""
        signature: str = ""
        partial_json: str = ""

    delta: Delta


class _MessageDelta(BaseModel):
    class Delta(BaseModel):
        stop_reason: str | None = None

    class DeltaUsage(BaseModel):
        input_tokens: int | None = None
        output_tokens: int

    delta: Delta
    usage: DeltaUsage


class _StreamError(BaseModel):
    class Error(BaseModel):
        type: str

    error: Error


class AnthropicProvider:
    path = "/messages"

    # Anthropic requires max_tokens, so this is sent when the request leaves it unset.
    DEFAULT_MAX_TOKENS = 16000

    FINISH_REASONS = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "refusal": "content_filter",
        "tool_use": "tool_calls",
    }

    # An error inside a stream arrives after a 200, so give it the status it
    # would have had as a normal response.
    ERROR_STATUS = {
        "rate_limit_error": 429,
        "api_error": 500,
        "timeout_error": 504,
        "overloaded_error": 529,
    }

    def headers(self, api_key: str) -> dict[str, str]:
        return {"x-api-key": api_key, "anthropic-version": "2026-10-21"}

    def build_body(self, req: CompletionRequest) -> dict[str, Any]:
        if req.temperature is not None:
            raise ProviderError("Anthropic does not support temperature; leave it unset")

        body = req.model_dump(exclude_none=True, exclude={"messages", "tools", "extra_body"})
        body.setdefault("max_tokens", self.DEFAULT_MAX_TOKENS)

        # The opening system prompt is a top-level field, not a message.
        messages = list(req.messages)
        system: list[str] = []
        while messages and messages[0].role == "system":
            system.append(messages.pop(0).content)
        if system:
            body["system"] = "\n\n".join(system)

        body["messages"] = _messages_body(messages)
        if req.tools:
            body["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
                for tool in req.tools
            ]
        return {**body, **req.extra_body}

    def parse_response(self, body: bytes) -> CompletionResult:
        response = _Response.model_validate_json(body)
        message = _message_from_blocks(response.content, response.stop_reason)
        return CompletionResult(
            text=message.content,
            model=response.model,
            finish_reason=self._finish_reason(response.stop_reason),
            usage=response.usage,
            tool_calls=message.tool_calls,
            provider_content=message.provider_content,
        )

    def build_stream_body(self, req: CompletionRequest) -> dict[str, Any]:
        return {**self.build_body(req), "stream": True}

    async def parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        blocks: list[dict[str, Any]] = []  # Deltas always belong to the last block.
        stop_reason: str | None = None
        input_tokens = 0
        output_tokens = 0

        async for data in events:
            match _Event.model_validate_json(data).type:
                case "message_start":
                    start = _MessageStart.model_validate_json(data)
                    input_tokens = start.message.usage.input_tokens

                case "content_block_start":
                    block = _ContentBlockStart.model_validate_json(data).content_block
                    if block["type"] == "tool_use":
                        block["input"] = ""  # Arrives as pieces of JSON, parsed at the end.
                    blocks.append(block)

                case "content_block_delta":
                    delta = _ContentBlockDelta.model_validate_json(data).delta
                    match delta.type:
                        case "text_delta":
                            blocks[-1]["text"] += delta.text
                            if delta.text:
                                yield StreamEvent(text=delta.text)
                        case "input_json_delta":
                            blocks[-1]["input"] += delta.partial_json
                        case "thinking_delta":
                            blocks[-1]["thinking"] += delta.thinking
                        case "signature_delta":
                            blocks[-1]["signature"] = delta.signature
                        case _:
                            pass

                case "message_delta":
                    end = _MessageDelta.model_validate_json(data)
                    stop_reason = end.delta.stop_reason or stop_reason
                    # These counts are running totals, so they replace earlier ones.
                    output_tokens = end.usage.output_tokens
                    if end.usage.input_tokens is not None:
                        input_tokens = end.usage.input_tokens

                case "message_stop":
                    if stop_reason == "tool_use":
                        for block in blocks:
                            if block["type"] == "tool_use":
                                block["input"] = json.loads(block["input"] or "{}")
                    yield StreamEvent(
                        finish_reason=self._finish_reason(stop_reason),
                        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
                        message=_message_from_blocks(blocks, stop_reason),
                    )
                    return

                case "error":
                    error_type = _StreamError.model_validate_json(data).error.type
                    raise ProviderError(
                        "provider reported an error in the stream",
                        status_code=self.ERROR_STATUS.get(error_type, 200),
                        body=data,
                    )

                case _:
                    pass  # ping, content_block_stop, or a new type

        raise ProviderError("stream ended before it was complete", status_code=200)

    def _finish_reason(self, stop_reason: str | None) -> str | None:
        if stop_reason is None:
            return None
        return self.FINISH_REASONS.get(stop_reason, stop_reason)


def _message_from_blocks(blocks: list[dict[str, Any]], stop_reason: str | None) -> Message:
    if stop_reason != "tool_use":
        # The reply was cut off or refused, so a tool call in it may be half-written.
        blocks = [block for block in blocks if block.get("type") != "tool_use"]

    parsed = [_Block.model_validate(block) for block in blocks]
    only_text = all(block.type == "text" for block in parsed)
    return Message(
        role="assistant",
        content="".join(block.text for block in parsed if block.type == "text"),
        tool_calls=[
            ToolCall(id=block.id, name=block.name, arguments=json.dumps(block.input))
            for block in parsed
            if block.type == "tool_use"
        ],
        provider_content=None if only_text else blocks,
    )


def _messages_body(messages: list[Message]) -> list[dict[str, Any]]:
    bodies: list[dict[str, Any]] = []
    previous_role = ""
    for message in messages:
        if message.role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            # All results for one reply must go in a single user message.
            if previous_role == "tool":
                bodies[-1]["content"].append(result)
            else:
                bodies.append({"role": "user", "content": [result]})
        elif message.provider_content is not None:
            bodies.append({"role": message.role, "content": message.provider_content})
        elif message.tool_calls:
            bodies.append({"role": message.role, "content": _blocks_from_message(message)})
        else:
            bodies.append({"role": message.role, "content": message.content})
        previous_role = message.role
    return bodies


def _blocks_from_message(message: Message) -> list[dict[str, Any]]:
    """For an assistant turn that did not come from Anthropic."""
    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": json.loads(call.arguments),
            }
        )
    return blocks
