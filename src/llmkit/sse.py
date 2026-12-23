from collections.abc import AsyncIterator


async def decode_sse(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Yield the data of each server-sent event.

    An event is one or more "data:" lines followed by a blank line. Other lines,
    such as "event:" and comments, are ignored.
    """
    data: list[str] = []
    async for line in _lines(chunks):
        if line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
        elif line == "" and data:
            yield "\n".join(data)
            data = []

    # Some servers leave out the blank line after the last event.
    if data:
        yield "\n".join(data)


async def _lines(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Join chunks, which can end anywhere, and split them into lines.

    httpx's aiter_lines() is not used because it also splits on characters such
    as U+2028, which are legal inside a JSON string.
    """
    unfinished = b""
    async for chunk in chunks:
        *lines, unfinished = (unfinished + chunk).split(b"\n")
        for line in lines:
            yield line.removesuffix(b"\r").decode()
    yield unfinished.removesuffix(b"\r").decode()
