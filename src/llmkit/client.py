import asyncio
import logging
import random
import time
from typing import Any

import httpx
from pydantic import ValidationError

from llmkit.providers import OpenAICompatibleProvider, Provider
from llmkit.settings import Settings
from llmkit.types import CompletionRequest, CompletionResult, ProviderError

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset[int]({429, 500, 502, 503, 504, 529})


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
