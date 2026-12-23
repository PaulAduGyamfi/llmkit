from collections.abc import AsyncIterator

import pytest

from llmkit.sse import decode_sse


async def _chunks(body: bytes, size: int) -> AsyncIterator[bytes]:
    for i in range(0, len(body), size):
        yield body[i : i + size]


@pytest.mark.parametrize("size", [1, 7, 1000])
async def test_decode_sse(size: int) -> None:
    body = (
        ": comment\n\n"
        "event: greeting\ndata: caf\u00e9\n\n"
        "data:no space\r\n\r\n"
        "data: a\ndata: b\n\n"
        "data: line\u2028separator\n\n"
        "data: unterminated"
    ).encode()

    assert [data async for data in decode_sse(_chunks(body, size))] == [
        "caf\u00e9",
        "no space",
        "a\nb",
        "line\u2028separator",
        "unterminated",
    ]
