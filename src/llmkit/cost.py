import warnings

# USD per 1M tokens: (input_price, output_price). Checked on 2026-12-24 against
# https://platform.claude.com/docs/en/about-claude/pricing and
# https://developers.openai.com/api/docs/pricing
PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-sonnet-4-5-20250929": (3.0, 15.0),
    "gpt-6.3-astra": (8.0, 40.0),
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    # No longer on OpenAI's pricing page, so these are the last known prices.
    "gpt-5": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "o3": (2.0, 8.0),
    "o4-mini": (1.10, 4.40),
}

# Some models charge more for the whole request when the prompt is longer than a
# limit: (limit in input tokens, input_price, output_price)
LONG_PROMPT_PRICES: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
    "gpt-6.3-astra": (272_000, 16.0, 60.0),
    "gpt-6.2-astra": (272_000, 16.0, 60.0),
    "gpt-6-astra": (272_000, 20.0, 75.0),
    "gpt-6.2-sol": (272_000, 4.0, 15.0),
    "gpt-6.1-sol": (272_000, 4.0, 15.0),
    "gpt-6-sol": (272_000, 4.0, 15.0),
    "gpt-6.1-terra": (272_000, 2.0, 7.50),
    "gpt-6-luna": (272_000, 0.20, 0.75),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None with a warning if the model is not in PRICES."""
    rates = PRICES.get(model)
    if rates is None:
        warnings.warn(f"Unknown model {model!r} in PRICES; cost is None", stacklevel=2)
        return None
    price_in, price_out = rates
    if model in LONG_PROMPT_PRICES:
        limit, long_price_in, long_price_out = LONG_PROMPT_PRICES[model]
        if input_tokens > limit:
            price_in, price_out = long_price_in, long_price_out
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
