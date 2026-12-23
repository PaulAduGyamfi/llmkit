from collections.abc import AsyncIterator
from typing import Any, Protocol

from llmkit.types import CompletionRequest, CompletionResult, StreamEvent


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
