from collections.abc import AsyncIterator
from typing import Any, Protocol

from pydantic import BaseModel, Field

from llmkit.types import CompletionRequest, CompletionResult, ProviderError, StreamEvent, Usage


class Provider(Protocol):
    """Translates between llmkit types and one vendor's HTTP format."""

    path: str

    def headers(self, api_key: str) -> dict[str, str]: ...

    def build_body(self, req: CompletionRequest) -> dict[str, Any]: ...

    def parse_response(self, body: bytes) -> CompletionResult:
        """Raises pydantic.ValidationError if the body is not a valid completion."""
        ...

    def build_stream_body(self, req: CompletionRequest) -> dict[str, Any]: ...

    def parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        """Takes the data of each server-sent event.

        Raises ProviderError if the provider reports an error or the stream is cut
        off, and pydantic.ValidationError if an event is not valid.
        """
        ...


class _ChatMessage(BaseModel):
    content: str | None = None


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


class _ChatDelta(BaseModel):
    content: str | None = None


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
        return req.model_dump(exclude_none=True)

    def parse_response(self, body: bytes) -> CompletionResult:
        response = _ChatResponse.model_validate_json(body)
        choice = response.choices[0]
        usage = None
        if response.usage is not None:
            usage = Usage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )
        return CompletionResult(
            text=choice.message.content or "",
            model=response.model,
            finish_reason=choice.finish_reason,
            usage=usage,
        )

    def build_stream_body(self, req: CompletionRequest) -> dict[str, Any]:
        # Without include_usage, the stream carries no token counts.
        return {
            **self.build_body(req),
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    async def parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        finish_reason: str | None = None
        usage: Usage | None = None
        async for data in events:
            if data == "[DONE]":
                yield StreamEvent(finish_reason=finish_reason, usage=usage)
                return
            chunk = _ChatChunk.model_validate_json(data)
            if chunk.error is not None:
                raise ProviderError(
                    "provider reported an error in the stream", status_code=200, body=data
                )
            if chunk.usage is not None:
                usage = Usage(
                    input_tokens=chunk.usage.prompt_tokens,
                    output_tokens=chunk.usage.completion_tokens,
                )
            # The usage chunk has no choices.
            for choice in chunk.choices:
                finish_reason = choice.finish_reason or finish_reason
                if choice.delta.content:
                    yield StreamEvent(text=choice.delta.content)
        raise ProviderError("stream ended before it was complete", status_code=200)


class _AnthropicBlock(BaseModel):
    type: str
    text: str = ""


class _AnthropicResponse(BaseModel):
    model: str
    content: list[_AnthropicBlock]
    stop_reason: str | None = None
    usage: Usage


# One model per Anthropic stream event that parse_stream() reads.


class _AnthropicEvent(BaseModel):
    type: str


class _MessageStart(BaseModel):
    class Message(BaseModel):
        class StartUsage(BaseModel):
            input_tokens: int

        usage: StartUsage

    message: Message


class _ContentBlockDelta(BaseModel):
    class Delta(BaseModel):
        type: str
        text: str = ""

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

        body = req.model_dump(exclude_none=True)
        body.setdefault("max_tokens", self.DEFAULT_MAX_TOKENS)

        # The opening system prompt is a top-level field, not a message.
        messages = body["messages"]
        system: list[str] = []
        while messages and messages[0]["role"] == "system":
            system.append(messages.pop(0)["content"])
        if system:
            body["system"] = "\n\n".join(system)
        return body

    def parse_response(self, body: bytes) -> CompletionResult:
        response = _AnthropicResponse.model_validate_json(body)
        finish_reason = response.stop_reason
        if finish_reason is not None:
            finish_reason = self.FINISH_REASONS.get(finish_reason, finish_reason)
        return CompletionResult(
            text="".join(block.text for block in response.content if block.type == "text"),
            model=response.model,
            finish_reason=finish_reason,
            usage=response.usage,
        )

    def build_stream_body(self, req: CompletionRequest) -> dict[str, Any]:
        return {**self.build_body(req), "stream": True}

    async def parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
        finish_reason: str | None = None
        input_tokens = 0
        output_tokens = 0

        async for data in events:
            match _AnthropicEvent.model_validate_json(data).type:
                case "message_start":
                    start = _MessageStart.model_validate_json(data)
                    input_tokens = start.message.usage.input_tokens

                case "content_block_delta":
                    delta = _ContentBlockDelta.model_validate_json(data).delta
                    if delta.type == "text_delta" and delta.text:
                        yield StreamEvent(text=delta.text)

                case "message_delta":
                    end = _MessageDelta.model_validate_json(data)
                    if end.delta.stop_reason is not None:
                        finish_reason = self.FINISH_REASONS.get(
                            end.delta.stop_reason, end.delta.stop_reason
                        )
                    # These counts are running totals, so they replace earlier ones.
                    output_tokens = end.usage.output_tokens
                    if end.usage.input_tokens is not None:
                        input_tokens = end.usage.input_tokens

                case "message_stop":
                    usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
                    yield StreamEvent(finish_reason=finish_reason, usage=usage)
                    return

                case "error":
                    error_type = _StreamError.model_validate_json(data).error.type
                    raise ProviderError(
                        "provider reported an error in the stream",
                        status_code=self.ERROR_STATUS.get(error_type, 200),
                        body=data,
                    )

                case _:
                    pass  # ping, content_block_start, content_block_stop, or a new type

        raise ProviderError("stream ended before it was complete", status_code=200)
