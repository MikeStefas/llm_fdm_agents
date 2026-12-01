from typing import Optional

from config import (
    fdm_client,
    llm_client_thinking_off,
    llm_client_thinking_on,
)
from harness.orchestrators.base import BaseOrchestrator
from harness.orchestrators.fdm_orchestrator import FDMOrchestrator
from harness.orchestrators.llm_orchestrator import LLMOrchestrator
from harness.react_agents.base import BaseReactAgent
from harness.react_agents.subagent_instances import llm_subagents_thinking_on


def create_orchestrator(
    kind: str,
    subagents: Optional[list[BaseReactAgent]] = None,
) -> BaseOrchestrator:
    if kind == "llm_thinking_off":
        return LLMOrchestrator(llm_client=llm_client_thinking_off, subagents=subagents)
    if kind == "llm_thinking_on":
        return LLMOrchestrator(llm_client=llm_client_thinking_on, subagents=subagents)
    if kind in {"fdm", "fdm_thinking_off", "fdm_thinking_on"}:
        return FDMOrchestrator(fdm_client=fdm_client, subagents=subagents)
    raise ValueError(f"Unknown orchestrator kind: {kind!r}")


llm_orchestrator_thinking_off = create_orchestrator(
    "llm_thinking_off",
    subagents=llm_subagents_thinking_on,
)
llm_orchestrator_thinking_on = create_orchestrator(
    "llm_thinking_on",
    subagents=llm_subagents_thinking_on,
)
fdm_orchestrator_thinking_off = create_orchestrator(
    "fdm_thinking_off",
    subagents=llm_subagents_thinking_on,
)
