import pytest

from llmkit import PRICES, compute_cost
from llmkit.cost import LONG_PROMPT_PRICES


def test_compute_cost_known_models() -> None:
    assert compute_cost("claude-sonnet-4-6", 1_000_000, 500_000) == pytest.approx(10.5)
    assert compute_cost("gpt-4o", 200_000, 100_000) == pytest.approx(1.5)


def test_compute_cost_unknown_model_warns_and_returns_none() -> None:
    with pytest.warns(UserWarning, match="Unknown model 'unknown-model'"):
        assert compute_cost("unknown-model", 10, 10) is None


@pytest.mark.parametrize(
    ("input_tokens", "expected"), [(100_000, 0.01 + 0.0005), (100_001, 0.0500005 + 0.0025)]
)
def test_compute_cost_long_prompt(input_tokens: int, expected: float) -> None:
    assert compute_cost("claude-haiku-5-5", input_tokens, 1_000) == pytest.approx(expected)


def test_long_prompt_models_also_have_a_normal_price() -> None:
    assert LONG_PROMPT_PRICES.keys() <= PRICES.keys()
