# llmkit

Typed async Python toolkit for LLM services and agents: one provider-neutral
client for OpenAI-compatible APIs and Anthropic.

- [Completions](#usage) and [SSE streaming](#streaming), with
  [retries](#retry-behaviour) and timeouts
- [Tool calling](#tool-calling-without-the-loop) and a small [agent loop](#agents)
- [Cost calculation](#cost)
- [Structured JSON logging](#logging) with request IDs, including one line per call
  with its tokens, latency, cost and errors
- [Settings](#configuration) from environment variables

## Install

Requires Python 3.12+.

```bash
uv add git+https://github.com/PaulAduGyamfi/llmkit --tag v0.6.0
```

Pin a [release tag](https://github.com/PaulAduGyamfi/llmkit/tags), so that upgrades
are deliberate.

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
text; check `finish_reason`, which is `stop`, `length`, `content_filter` or
`tool_calls` for every provider. Any other value is the vendor's own.

### Streaming

`stream()` takes the same request and yields `StreamEvent`s: text as it arrives,
then one last event with `finish_reason`, `usage` and `message`, the whole reply.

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

### Agents

`run_agent()` calls the model, runs the tools it asks for, sends the results
back, and repeats until the model replies without asking for a tool. A tool is an
async function whose arguments are a Pydantic model:

```python
from pydantic import BaseModel
from llmkit import AgentTool, run_agent


class City(BaseModel):
    city: str


async def get_weather(args: City) -> str:
    return f"Rain in {args.city}"


weather = AgentTool(
    name="get_weather",
    description="Current weather for a city.",
    args=City,
    run=get_weather,
)
result = await run_agent(client, request, [weather], max_steps=10)
print(result.text, result.usage)
```

- `finish_reason` is `max_steps` if the model was still asking for tools at the
  limit. `result.messages` has the whole conversation, so you can continue from it.
- Unknown tools, invalid arguments and exceptions are reported to the model as an
  error, so it can try again. Exception details go to the log only.
- Tools run one at a time and without approval. If a tool sends, pays or deletes
  something, check for approval inside its function.

Some OpenAI models, such as `gpt-6-luna`, only accept tools on
`/chat/completions` with reasoning turned off. Set it with `extra_body`, which adds
provider-specific fields to the request:

```python
CompletionRequest(..., extra_body={"reasoning_effort": "none"})
```

### Tool calling without the loop

Pass `tools=[Tool(...)]` in the request. If `result.tool_calls` is not empty, add
the reply and one `tool` message per call to the conversation, then send it again:

```python
messages.append(result.message)
for call in result.tool_calls:
    output = ...  # call.name, and call.arguments as a JSON string
    messages.append(Message(role="tool", content=output, tool_call_id=call.id))
```

Always append `result.message` (or the last stream event's `message`) as it is: it
also holds Anthropic's thinking blocks, which must be sent back unchanged. Tool
calls in a reply that was cut off are dropped, because they may be incomplete.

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

Prices are maintained by hand in `src/llmkit/cost.py`, including the higher prices
some models charge for long prompts. The cost is an estimate: it does not include
discounts such as cached input.

### Retry behaviour

| Outcome | Retried |
|---|---|
| 429, 500, 502, 503, 504, 529 | yes |
| `httpx.ReadTimeout` on a POST, including `complete()` | no, the provider may already be generating |
| Any other `httpx.TransportError`: other timeouts, failed or dropped connections | yes, for `stream()` before the first event only |
| `stream()`: an Anthropic rate limit, overload or server error sent in the stream | yes, before the first event only |
| `stream()`: any failure after the first event | no |
| Any other status, including 400, 401, 404 | no, returned immediately |

Retries use exponential backoff (0.5s, 1s, 2s, …) with up to 25% random
jitter. After the final attempt, `request()` returns a retryable status
to the caller and re-raises a transport error; `complete()` raises
`ProviderError` for both.

A dropped connection may be billed twice, because the provider may have finished
the first reply.

### Logging

Every `complete()` or `stream()` call logs one `llm call` line when it ends, at
`ERROR` level if it failed. `run_agent()` makes one call per step.

| Field | Meaning |
|---|---|
| `ts`, `level`, `request_id` | On every line. `request_id` is the one your application set |
| `provider`, `model` | The provider class and the model requested |
| `provider_request_id` | The provider's id for the request, to quote to its support |
| `finish_reason` | Why the model stopped |
| `input_tokens`, `output_tokens`, `cost_usd` | `null` if unknown. `cost_usd` is also `null` for a model not in `PRICES` |
| `latency_ms` | The whole call, including retries. For `stream()` it includes the time your code takes between events |
| `attempts`, `error` | `error` is `null` if the call worked. A call that is cancelled or stopped early is noted here, at `INFO` level |

Prompts and replies are never logged. Each attempt also logs a line with `method`,
`path`, `status` (or `error`), `attempt` and `elapsed_ms`. A stream attempt that
fails logs a `stream failed` line with `path`, `attempt` and `error`.

Libraries should not call `configure()`; applications should, once.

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

CI runs the tests and lint checks on every pull request and every push to `main`.