import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from pydantic import ValidationError

from llmkit.calls import CallRecord, log_call
from llmkit.http import log_attempt, provider_request_id, raise_for_status
from llmkit.providers import OpenAICompatibleProvider, Provider
from llmkit.retry import RETRYABLE_STATUS, wait_before_retry
from llmkit.settings import Settings
from llmkit.streaming import stream_with_retries
from llmkit.types import CompletionRequest, CompletionResult, ProviderError, StreamEvent


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        provider: Provider | None = None,
    ) -> None:
        self._settings = settings
        self._provider: Provider = provider or OpenAICompatibleProvider()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.base_url,
                timeout=httpx.Timeout(
                    connect=5.0, read=self._settings.timeout_s, write=10.0, pool=5.0
                ),
                headers=self._provider.headers(self._settings.provider_api_key),
                transport=self._transport,
            )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._client = None

    async def complete(self, req: CompletionRequest) -> CompletionResult:
        """Send the request and return the whole reply."""
        with log_call(self._provider, req.model) as call:
            body = self._provider.build_body(req)
            try:
                response = await self._send("POST", self._provider.path, body, call)
            except httpx.RequestError as e:
                raise ProviderError(f"request failed: {type(e).__name__}") from e

            raise_for_status(response)
            try:
                result = self._provider.parse_response(response.content)
            except ValidationError as e:
                raise ProviderError(
                    "provider returned an invalid completion",
                    status_code=response.status_code,
                    body=response.text,
                ) from e
            call.finish_reason = result.finish_reason
            call.usage = result.usage
            return result

    def stream(self, req: CompletionRequest) -> AsyncGenerator[StreamEvent]:
        """Yield text as it arrives, then one last event with everything else.

        Failures are retried only until the first event is yielded. After that they
        raise ProviderError, because a retry would repeat text the caller already has.
        """
        return stream_with_retries(
            self._open_client(), self._provider, req, self._settings.max_retries
        )

    async def request(
        self, method: str, path: str, *, json: dict[str, Any] | None = None
    ) -> httpx.Response:
        """Send any request, with retries. Error statuses are returned, not raised."""
        return await self._send(method, path, json, CallRecord())

    async def _send(
        self, method: str, path: str, json: dict[str, Any] | None, call: CallRecord
    ) -> httpx.Response:
        client = self._open_client()
        for attempt in range(self._settings.max_retries + 1):
            call.start_attempt()
            last_attempt = attempt == self._settings.max_retries
            started = time.perf_counter()
            try:
                response = await client.request(method, path, json=json)
            except httpx.TransportError as e:
                log_attempt(method, path, attempt, started, error=type(e).__name__)
                # The provider may already be generating, so a retry could be billed twice.
                read_timeout_on_post = method == "POST" and isinstance(e, httpx.ReadTimeout)
                if last_attempt or read_timeout_on_post:
                    raise
            else:
                log_attempt(method, path, attempt, started, status=response.status_code)
                call.provider_request_id = provider_request_id(response)
                if last_attempt or response.status_code not in RETRYABLE_STATUS:
                    return response
            await wait_before_retry(attempt)

        raise AssertionError("unreachable: loop always returns or raises")

    def _open_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("LLMClient must be used as an async context manager")
        return self._client
