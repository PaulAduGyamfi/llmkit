import pytest

from llmkit.settings import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(provider_api_key="test-key", base_url="http://test", max_retries=2)


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_wait(attempt: int) -> None: ...

    monkeypatch.setattr("llmkit.client.wait_before_retry", no_wait)
    monkeypatch.setattr("llmkit.streaming.wait_before_retry", no_wait)
