import asyncio
import random

import httpx

from llmkit.types import ProviderError

RETRYABLE_STATUS = frozenset[int]({429, 500, 502, 503, 504, 529})


def is_retryable(error: ProviderError) -> bool:
    """Whether a failed stream can be retried, if nothing has been yielded yet."""
    if isinstance(error.__cause__, httpx.ReadTimeout):
        return False  # The provider may still be generating, so a retry could be billed twice.
    if isinstance(error.__cause__, httpx.TransportError):
        return True
    return error.status_code in RETRYABLE_STATUS


async def wait_before_retry(attempt: int) -> None:
    """Wait 0.5s, 1s, 2s, ... plus up to 25% random jitter."""
    delay = 0.5 * 2**attempt
    delay += random.uniform(0, delay * 0.25)
    await asyncio.sleep(delay)
