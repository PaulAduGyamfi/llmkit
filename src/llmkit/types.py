from typing import Literal

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int | None = None
    temperature: float | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class CompletionResult(BaseModel):
    text: str
    model: str
    finish_reason: str | None = None
    usage: Usage | None = None


class StreamEvent(BaseModel):
    """A piece of text, or the last event, which has the finish reason and usage."""

    text: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


class ProviderError(Exception):
    """A completion failed. status_code and body are None if the connection failed."""

    def __init__(
        self, message: str, *, status_code: int | None = None, body: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
