import json
from typing import Any

from langchain_core.messages import AnyMessage


def _format_tool_call(tool_call: Any) -> str:
    """Format a LangChain tool_call dict or object as a readable tool invocation."""
    if isinstance(tool_call, dict):
        name = tool_call.get("name", "unknown")
        args = tool_call.get("args", {})
    else:
        name = getattr(tool_call, "name", "unknown")
        args = getattr(tool_call, "args", {})

    try:
        args_str = json.dumps(args, ensure_ascii=False, sort_keys=True)
    except TypeError:
        args_str = str(args)
    return f"Calling tool '{name}' with args {args_str}"


def state_to_text(state: list[AnyMessage] | object) -> str:
    """Converts a list of messages or a LangGraph State object into formatted text."""
    if isinstance(state, list):
        messages = state
    else:
        messages = state.messages

    lines: list[str] = []
    for m in messages:
        role = m.name if getattr(m, "name", None) else m.type
        content = "" if m.content is None else str(m.content)
        tool_calls = getattr(m, "tool_calls", None) or []

        if tool_calls:
            calls_text = "; ".join(_format_tool_call(tc) for tc in tool_calls)
            body = f"{content}\n{calls_text}" if content.strip() else calls_text
        else:
            body = content

        lines.append(f"[{role}]: {body}")

    return "\n".join(lines)

