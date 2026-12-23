from typing import Any, Protocol

from pydantic import BaseModel, Field

from llmkit.types import CompletionRequest, CompletionResult, ProviderError, Usage


class Provider(Protocol):
    """Translates between llmkit types and one vendor's HTTP format."""

    path: str

    def headers(self, api_key: str) -> dict[str, str]: ...

    def build_body(self, req: CompletionRequest) -> dict[str, Any]: ...

    def parse_response(self, body: bytes) -> CompletionResult:
        """Raises pydantic.ValidationError if the body is not a valid completion."""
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


class _AnthropicBlock(BaseModel):
    type: str
    text: str = ""


class _AnthropicResponse(BaseModel):
    model: str
    content: list[_AnthropicBlock]
    stop_reason: str | None = None
    usage: Usage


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
