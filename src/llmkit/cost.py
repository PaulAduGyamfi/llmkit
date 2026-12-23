import warnings

# USD per 1M tokens: (input_price, output_price)
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-sonnet-4-5-20250929": (3.0, 15.0),
    "gpt-5": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "o3": (2.0, 8.0),
    "o4-mini": (1.10, 4.40),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None with a warning if the model is not in PRICES."""
    rates = PRICES.get(model)
    if rates is None:
        warnings.warn(f"Unknown model {model!r} in PRICES; cost is None", stacklevel=2)
        return None
    price_in, price_out = rates
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
