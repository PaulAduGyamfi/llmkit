import pytest
from pydantic import ValidationError

from llmkit.providers import AnthropicProvider, OpenAICompatibleProvider
from llmkit.types import CompletionRequest, Message


def test_headers_use_bearer_auth() -> None:
    assert OpenAICompatibleProvider().headers("key") == {"Authorization": "Bearer key"}


def test_build_body_omits_unset_options() -> None:
    req = CompletionRequest(
        model="m", messages=[Message(role="user", content="hi")], temperature=0.0
    )

    assert OpenAICompatibleProvider().build_body(req) == {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
    }


def test_parse_response_allows_null_content_and_missing_usage() -> None:
    body = b'{"model": "m", "choices": [{"message": {"content": null}, "finish_reason": "length"}]}'

    result = OpenAICompatibleProvider().parse_response(body)

    assert result.text == ""
    assert result.finish_reason == "length"
    assert result.usage is None


def test_parse_response_rejects_empty_choices() -> None:
    with pytest.raises(ValidationError):
        OpenAICompatibleProvider().parse_response(b'{"model": "m", "choices": []}')


def test_anthropic_headers_use_api_key_and_version() -> None:
    assert AnthropicProvider().headers("key") == {
        "x-api-key": "key",
        "anthropic-version": "2026-10-21",
    }


def test_anthropic_build_body_moves_only_leading_system_messages() -> None:
    req = CompletionRequest(
        model="m",
        messages=[
            Message(role="system", content="one"),
            Message(role="system", content="two"),
            Message(role="user", content="hi"),
            Message(role="system", content="later"),
        ],
        max_tokens=10,
    )

    assert AnthropicProvider().build_body(req) == {
        "model": "m",
        "system": "one\n\ntwo",
        "messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "later"}],
        "max_tokens": 10,
    }
    assert len(req.messages) == 4


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("something_new", "something_new"),
    ],
)
def test_anthropic_parse_response_maps_stop_reason(stop_reason: str, expected: str) -> None:
    body = (
        f'{{"model": "m", "content": [], "stop_reason": "{stop_reason}",'
        ' "usage": {"input_tokens": 1, "output_tokens": 0}}'
    )

    assert AnthropicProvider().parse_response(body.encode()).finish_reason == expected
