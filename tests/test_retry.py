import asyncio

import pytest

from llmkit.retry import wait_before_retry


async def test_wait_doubles_with_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record)
    for attempt in range(3):
        await wait_before_retry(attempt)

    for delay, base in zip(delays, [0.5, 1.0, 2.0], strict=True):
        assert base <= delay <= base * 1.25
