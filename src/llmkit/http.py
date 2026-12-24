import logging
import time
from typing import Any

import httpx

from llmkit.types import ProviderError

log = logging.getLogger(__name__)


def raise_for_status(response: httpx.Response) -> None:
    if not response.is_success:
        raise ProviderError(
            f"provider returned status {response.status_code}",
            status_code=response.status_code,
            body=response.text,
        )


def provider_request_id(response: httpx.Response) -> str | None:
    """The provider's own id for the request, which its support team will ask for."""
    # Anthropic sends request-id, OpenAI sends x-request-id.
    return response.headers.get("request-id") or response.headers.get("x-request-id")


def log_attempt(
    method: str,
    path: str,
    attempt: int,
    started: float,
    *,
    status: int | None = None,
    error: str | None = None,
) -> None:
    ctx: dict[str, Any] = {
        "method": method,
        "path": path,
        "attempt": attempt,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if error is not None:
        log.warning("request failed", extra={"ctx": {**ctx, "error": error}})
    else:
        log.info("request attempt", extra={"ctx": {**ctx, "status": status}})
