import asyncio
import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from llmkit.cost import PRICES, compute_cost
from llmkit.providers import Provider
from llmkit.types import ProviderError, Usage

log = logging.getLogger(__name__)


@dataclass
class CallRecord:
    """What is known about a call so far. Filled in while the call runs."""

    attempts: int = 0
    provider_request_id: str | None = None
    finish_reason: str | None = None
    usage: Usage | None = None
    error: str | None = None

    def start_attempt(self) -> None:
        self.attempts += 1
        self.provider_request_id = None


@contextmanager
def log_call(provider: Provider, model: str) -> Generator[CallRecord]:
    """Log one line when the call ends, whether it worked or not."""
    call = CallRecord()
    started = time.perf_counter()
    level = logging.INFO
    try:
        yield call
    except (GeneratorExit, asyncio.CancelledError):
        # Not a failure, and nothing is missing if the last event was already sent.
        if call.finish_reason is None:
            call.error = "stopped by the caller"
        raise
    except BaseException as e:
        level = logging.ERROR
        # Other exceptions may have private details in their message.
        call.error = str(e) if isinstance(e, ProviderError) else type(e).__name__
        raise
    finally:
        cost = None
        # An unknown model is logged without a cost, instead of warning on every call.
        if call.usage is not None and model in PRICES:
            cost = compute_cost(model, call.usage.input_tokens, call.usage.output_tokens)
        ctx = {
            "provider": type(provider).__name__,
            "model": model,
            "provider_request_id": call.provider_request_id,
            "finish_reason": call.finish_reason,
            "input_tokens": call.usage.input_tokens if call.usage else None,
            "output_tokens": call.usage.output_tokens if call.usage else None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "cost_usd": cost,
            "attempts": call.attempts,
            "error": call.error,
        }
        log.log(level, "llm call", extra={"ctx": ctx})
