import logging
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing

import httpx

from llmkit.calls import CallRecord, log_call
from llmkit.http import log_attempt, provider_request_id, raise_for_status
from llmkit.providers import Provider
from llmkit.retry import is_retryable, wait_before_retry
from llmkit.sse import decode_sse
from llmkit.types import CompletionRequest, ProviderError, StreamEvent

log = logging.getLogger(__name__)


async def stream_with_retries(
    client: httpx.AsyncClient, provider: Provider, req: CompletionRequest, max_retries: int
) -> AsyncGenerator[StreamEvent]:
    """Stream the reply, starting again after a failure if nothing was yielded yet."""
    with log_call(provider, req.model) as call:
        for attempt in range(max_retries + 1):
            call.start_attempt()
            yielded = False
            try:
                async with aclosing(_stream_once(client, provider, req, call)) as events:
                    async for event in events:
                        yielded = True
                        call.finish_reason = event.finish_reason
                        call.usage = event.usage
                        yield event
                return
            except ProviderError as e:
                ctx = {"path": provider.path, "attempt": attempt, "error": str(e)}
                log.warning("stream failed", extra={"ctx": ctx})
                last_attempt = attempt == max_retries
                if yielded or last_attempt or not is_retryable(e):
                    raise
            await wait_before_retry(attempt)


async def _stream_once(
    client: httpx.AsyncClient, provider: Provider, req: CompletionRequest, call: CallRecord
) -> AsyncGenerator[StreamEvent]:
    """Send the request once. Every failure is raised as ProviderError."""
    body = provider.build_stream_body(req)
    started = time.perf_counter()
    try:
        async with client.stream("POST", provider.path, json=body) as response:
            log_attempt(
                "POST", provider.path, call.attempts - 1, started, status=response.status_code
            )
            call.provider_request_id = provider_request_id(response)
            if not response.is_success:
                await response.aread()
            raise_for_status(response)
            async for event in provider.parse_stream(decode_sse(response.aiter_bytes())):
                yield event
    except httpx.RequestError as e:
        raise ProviderError(f"request failed: {type(e).__name__}") from e
    except (ValueError, LookupError) as e:  # Invalid UTF-8, JSON or event fields.
        raise ProviderError("provider returned an invalid stream", status_code=200) from e
