from typing import Any, Literal

from pydantic import BaseModel


class Tool(BaseModel):
    """A tool the model may ask for. parameters is a JSON Schema for its arguments."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """The model asking for a tool. arguments is JSON it wrote, so validate it before use."""

    id: str
    name: str
    arguments: str


class Message(BaseModel):
    """One turn of the conversation.

    To answer a tool call, send role "tool" with the call's id as tool_call_id.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = []
    tool_call_id: str | None = None

    # The provider's own version of an assistant turn, set when content and
    # tool_calls do not capture all of it, such as Anthropic's thinking blocks.
    # It must be sent back unchanged.
    provider_content: list[dict[str, Any]] | None = None


class CompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int | None = None
    temperature: float | None = None
    tools: list[Tool] = []

    # Provider-specific fields, added to the request body as they are.
    extra_body: dict[str, Any] = {}


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class CompletionResult(BaseModel):
    text: str
    model: str
    finish_reason: str | None = None
    usage: Usage | None = None
    tool_calls: list[ToolCall] = []
    provider_content: list[dict[str, Any]] | None = None

    @property
    def message(self) -> Message:
        """The reply as a message, to append to the conversation."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=self.tool_calls,
            provider_content=self.provider_content,
        )


class StreamEvent(BaseModel):
    """A piece of text, or the last event, which has all the other fields.

    message is the whole reply, including any tool calls, to append to the conversation.
    """

    text: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None
    message: Message | None = None


class ProviderError(Exception):
    """A completion failed. status_code and body are None if the connection failed."""

    def __init__(
        self, message: str, *, status_code: int | None = None, body: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
