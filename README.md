# llmkit

Typed async foundations for LLM services: a completion client with retries and
timeouts, environment-driven settings, and structured JSON logging with
correlation IDs.

## Install

Requires Python 3.12+.

```bash
uv add git+https://github.com/PaulAduGyamfi/llmkit
```

## Configuration

Settings are read from environment variables (or a `.env` file) with the
`LLMKIT_` prefix.

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLMKIT_PROVIDER_API_KEY` | yes | — | Sent on every request in the provider's auth header (`Authorization: Bearer <key>` by default) |
| `LLMKIT_BASE_URL` | yes | — | Base URL all request paths are relative to, including any version prefix, e.g. `https://api.openai.com/v1` or `https://api.anthropic.com/v1` |
| `LLMKIT_TIMEOUT_S` | no | `600.0` | **Read** timeout in seconds. For `complete()` this must cover the whole generation; for `stream()` it is the longest gap between chunks. Connect timeout is fixed at 5s |
| `LLMKIT_MAX_RETRIES` | no | `2` | Retries after the first attempt (`2` means 3 attempts total) |

Missing or invalid values raise a `pydantic.ValidationError` naming the field
when `get_settings()` is called. Call it once at application startup so a
misconfigured service fails on boot rather than on its first request.

## Usage

```python
import asyncio

from llmkit import CompletionRequest, LLMClient, Message, configure, get_settings, request_id


async def main() -> None:
    configure()  # JSON logs to stderr
    request_id.set("req-123")  # tags every log line in this task

    settings = get_settings()  # validates the environment
    async with LLMClient(settings) as client:
        result = await client.complete(
            CompletionRequest(
                model="your-model",
                messages=[Message(role="user", content="Hello")],
            )
        )
        print(result.text, result.usage)


asyncio.run(main())
```

`complete()` raises `ProviderError` on transport failures, error statuses and
invalid response bodies. Its `status_code` and `body` are `None` when no
response was received. `result.text` is empty when the provider returns no
text; check `finish_reason`, which is `stop`, `length` or `content_filter` for
every provider. Any other value is the vendor's own.

### Streaming

`stream()` takes the same request and yields `StreamEvent`s: text as it arrives,
then one last event with `finish_reason` and `usage`.

```python
async for event in client.stream(request):
    print(event.text, end="", flush=True)
    if event.usage is not None:
        print(event.usage)
```

It raises `ProviderError` like `complete()`, and also when the stream reports an
error or is cut off. Failures are retried only until the first event is yielded;
after that they raise, and the text you already have is incomplete. To stop
early, wrap the stream in `contextlib.aclosing()` so the connection closes at once.

### Providers

The default `OpenAICompatibleProvider` works with any vendor that serves
`/chat/completions`: set `LLMKIT_BASE_URL`. For Anthropic, use
`LLMClient(settings, provider=AnthropicProvider())`; it sends `max_tokens=16000`
when the request leaves it unset, and raises `ProviderError` without sending
anything if the request sets `temperature`, which Anthropic does not support. For other APIs, pass your own object implementing the `Provider`
protocol.

`request()` is the low-level method. It returns the raw `httpx.Response` and does not raise on error
statuses; check `response.status_code` yourself.

### Cost

`compute_cost(model, input_tokens, output_tokens)` returns the cost in USD, using
the per-model prices in `PRICES`. For a model not in the table it warns and
returns `None`. Names must match exactly, so pass the model you requested rather
than `result.model`, which may be a dated snapshot name:

```python
if result.usage is not None:
    cost = compute_cost("gpt-4o", result.usage.input_tokens, result.usage.output_tokens)
```

Prices are maintained by hand in `src/llmkit/cost.py`.

### Retry behaviour

| Outcome | Retried |
|---|---|
| 429, 500, 502, 503, 504, 529 | yes |
| `httpx.ReadTimeout` on a POST, including `complete()` | no, the provider may already be generating |
| Any other `httpx.TimeoutException`, `httpx.ConnectError` | yes |
| `stream()`: dropped connection, or an Anthropic rate limit, overload or server error sent in the stream | yes, before the first event only |
| `stream()`: any failure after the first event | no |
| Any other status, including 400, 401, 404 | no, returned immediately |

Retries use exponential backoff (0.5s, 1s, 2s, …) with up to 25% random
jitter. After the final attempt, `request()` returns a retryable status
to the caller and re-raises a transport error; `complete()` raises
`ProviderError` for both.

Each attempt logs one JSON line with `method`, `path`, `status` (or `error`),
`attempt`, `elapsed_ms` and `request_id`. Libraries should not call
`configure()`; applications should, once.

### Testing code that uses llmkit

Pass an `httpx.MockTransport` to avoid the network:

```python
import httpx
from llmkit.client import LLMClient
from llmkit.settings import Settings

transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))
settings = Settings(provider_api_key="test", base_url="http://test")

async with LLMClient(settings, transport=transport) as client:
    response = await client.request("GET", "/anything")
```

## Development

```bash
make setup   # install dependencies and pre-commit hooks
make test    # pytest
make lint    # ruff check, ruff format --check, pyright
make fmt     # auto-format and fix lint issues
```

CI runs the tests and lint checks on every push and pull request.