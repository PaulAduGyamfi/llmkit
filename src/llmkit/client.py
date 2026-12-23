import asyncio
import logging
import random
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import httpx
from pydantic import ValidationError

from llmkit.providers import OpenAICompatibleProvider, Provider
from llmkit.settings import Settings
from llmkit.sse import decode_sse
from llmkit.types import CompletionRequest, CompletionResult, ProviderError, StreamEvent

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset[int]({429, 500, 502, 503, 504, 529})


def _is_retryable(error: ProviderError) -> bool:
    """Whether a failed stream can be retried, if nothing has been yielded yet."""
    if isinstance(error.__cause__, httpx.ReadTimeout):
        return False  # The provider may still be generating, so a retry could be billed twice.
    if isinstance(error.__cause__, httpx.TransportError):
        return True
    return error.status_code in RETRYABLE_STATUS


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
        try:
            response = await self.request(
                "POST", self._provider.path, json=self._provider.build_body(req)
            )
        except httpx.RequestError as e:
            raise ProviderError(f"request failed: {type(e).__name__}") from e

        if not response.is_success:
            raise ProviderError(
                f"provider returned status {response.status_code}",
                status_code=response.status_code,
                body=response.text,
            )
        try:
            return self._provider.parse_response(response.content)
        except ValidationError as e:
            raise ProviderError(
                "provider returned an invalid completion",
                status_code=response.status_code,
                body=response.text,
            ) from e

    async def stream(self, req: CompletionRequest) -> AsyncGenerator[StreamEvent]:
        """Yield text as it arrives, then one last event with finish_reason and usage.

        Failures are retried only until the first event is yielded. After that they
        raise ProviderError, because a retry would repeat text the caller already has.
        """
        for attempt in range(self._settings.max_retries + 1):
            yielded = False
            try:
                async with aclosing(self._stream_once(req, attempt)) as events:
                    async for event in events:
                        yielded = True
                        yield event
                return
            except ProviderError as e:
                log.warning(
                    "stream failed",
                    extra={
                        "ctx": {"path": self._provider.path, "attempt": attempt, "error": str(e)}
                    },
                )
                last_attempt = attempt == self._settings.max_retries
                if yielded or last_attempt or not _is_retryable(e):
                    raise
            await self._sleep(attempt)

    async def _stream_once(
        self, req: CompletionRequest, attempt: int
    ) -> AsyncGenerator[StreamEvent]:
        """Send the request once. Every failure is raised as ProviderError."""
        if self._client is None:
            raise RuntimeError("LLMClient must be used as an async context manager")

        path = self._provider.path
        body = self._provider.build_stream_body(req)
        started = time.perf_counter()
        try:
            async with self._client.stream("POST", path, json=body) as response:
                log.info(
                    "request attempt",
                    extra={
                        "ctx": {
                            "method": "POST",
                            "path": path,
                            "status": response.status_code,
                            "attempt": attempt,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                        }
                    },
                )
                if not response.is_success:
                    await response.aread()
                    raise ProviderError(
                        f"provider returned status {response.status_code}",
                        status_code=response.status_code,
                        body=response.text,
                    )
                async for event in self._provider.parse_stream(decode_sse(response.aiter_bytes())):
                    yield event
        except httpx.RequestError as e:
            raise ProviderError(f"request failed: {type(e).__name__}") from e
        except (ValidationError, UnicodeDecodeError) as e:
            raise ProviderError("provider returned an invalid stream", status_code=200) from e

    async def request(
        self, method: str, path: str, *, json: dict[str, Any] | None = None
    ) -> httpx.Response:
        if self._client is None:
            raise RuntimeError("LLMClient must be used as an async context manager")

        for attempt in range(self._settings.max_retries + 1):
            started = time.perf_counter()
            try:
                response = await self._client.request(method, path, json=json)
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                log.warning(
                    "request failed",
                    extra={
                        "ctx": {
                            "method": method,
                            "path": path,
                            "attempt": attempt,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                            "error": type(e).__name__,
                        }
                    },
                )
                # The provider may already be generating, so a retry could be billed twice.
                read_timeout_on_post = method == "POST" and isinstance(e, httpx.ReadTimeout)
                if read_timeout_on_post or attempt == self._settings.max_retries:
                    raise
                await self._sleep(attempt)
                continue
            else:
                log.info(
                    "request attempt",
                    extra={
                        "ctx": {
                            "method": method,
                            "path": path,
                            "status": response.status_code,
                            "attempt": attempt,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                        }
                    },
                )

            if response.status_code not in RETRYABLE_STATUS:
                return response
            if attempt == self._settings.max_retries:
                return response
            await self._sleep(attempt)

        raise AssertionError("unreachable: loop always returns or raises")

    async def _sleep(self, attempt: int) -> None:
        delay = 0.5 * 2**attempt
        delay += random.uniform(0, delay * 0.25)
        await asyncio.sleep(delay)
