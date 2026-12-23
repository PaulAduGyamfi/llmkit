import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from llmkit.client import LLMClient
from llmkit.types import CompletionRequest, Message, Tool, ToolCall, Usage

log = logging.getLogger(__name__)


@dataclass
class AgentTool[ArgsT: BaseModel]:
    """A tool and the function that runs it.

    args is a Pydantic model. The model sees its JSON Schema, and run receives a
    validated instance of it.
    """

    name: str
    description: str
    args: type[ArgsT]
    run: Callable[[ArgsT], Awaitable[str]]


class AgentResult(BaseModel):
    """text is the last reply. usage is the total for all steps."""

    text: str
    finish_reason: str | None
    messages: list[Message]
    usage: Usage
    steps: int


async def run_agent(
    client: LLMClient,
    req: CompletionRequest,
    tools: list[AgentTool[Any]],
    *,
    max_steps: int = 10,
) -> AgentResult:
    """Call the model and run the tools it asks for, until it replies without any.

    A step is one call to the model. After max_steps the result is returned with
    finish_reason "max_steps". Tools run one at a time, without asking anyone, so
    a tool that needs approval must check for it inside its run function.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    tools_by_name = {tool.name: tool for tool in tools}
    definitions = [
        Tool(name=tool.name, description=tool.description, parameters=tool.args.model_json_schema())
        for tool in tools
    ]
    messages = list(req.messages)
    usage = Usage(input_tokens=0, output_tokens=0)
    text = ""

    for step in range(1, max_steps + 1):
        result = await client.complete(
            req.model_copy(update={"messages": messages, "tools": definitions})
        )
        text = result.text
        messages.append(result.message)
        if result.usage is not None:
            usage.input_tokens += result.usage.input_tokens
            usage.output_tokens += result.usage.output_tokens

        if not result.tool_calls:
            return AgentResult(
                text=text,
                finish_reason=result.finish_reason,
                messages=messages,
                usage=usage,
                steps=step,
            )
        for call in result.tool_calls:
            output = await _run_tool(tools_by_name, call)
            messages.append(Message(role="tool", content=output, tool_call_id=call.id))

    return AgentResult(
        text=text, finish_reason="max_steps", messages=messages, usage=usage, steps=max_steps
    )


async def _run_tool(tools: dict[str, AgentTool[Any]], call: ToolCall) -> str:
    """Return the tool's output, or an error message the model can react to."""
    tool = tools.get(call.name)
    if tool is None:
        return f"Error: there is no tool named {call.name!r}"
    try:
        args = tool.args.model_validate_json(call.arguments)
    except ValidationError as e:
        return f"Error: invalid arguments: {e}"
    try:
        return await tool.run(args)
    except Exception as e:
        # The details may be private, so they go to the log and not to the model.
        log.exception("tool failed", extra={"ctx": {"tool": call.name}})
        return f"Error: the tool failed with {type(e).__name__}"
