import pytest

from llmkit import compute_cost


def test_compute_cost_known_models() -> None:
    assert compute_cost("claude-sonnet-4-6", 1_000_000, 500_000) == pytest.approx(10.5)
    assert compute_cost("gpt-4o", 200_000, 100_000) == pytest.approx(1.5)


def test_compute_cost_unknown_model_warns_and_returns_none() -> None:
    with pytest.warns(UserWarning, match="Unknown model 'unknown-model'"):
        assert compute_cost("unknown-model", 10, 10) is None
