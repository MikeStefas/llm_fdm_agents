from config import finalizer_llm_client
from harness.mas_builder.mas_builder import MultiAgentSystem
from harness.orchestrators.orch_instances import create_orchestrator
from harness.react_agents.subagent_instances import (
    create_fdm_subagents,
    create_llm_subagents,
)


def create_mas(orch_kind: str, sub_kind: str, log_path: str) -> MultiAgentSystem:
    """Construct a MultiAgentSystem with isolated orchestrator and subagent instances."""
    if sub_kind == "llm":
        subagents = create_llm_subagents()
    elif sub_kind == "fdm":
        subagents = create_fdm_subagents()
    else:
        raise ValueError(f"Unknown subagent kind: {sub_kind!r}")

    orchestrator = create_orchestrator(orch_kind, subagents=subagents)
    return MultiAgentSystem(
        orchestrator=orchestrator,
        subagents=subagents,
        finalizer_llm_client=finalizer_llm_client,
        log_path=log_path,
    )


# Config 1: Full LLM with thinking on orchestrator and subagents
mas_1_llm_orch_think_llm_sub_think = create_mas(
    "llm_thinking_on",
    "llm",
    "results/mas_1/llm_orch_think_llm_sub_think.csv",
)

# Config 2: FDM orchestrator with LLM subagents (thinking on)
mas_2_fdm_orch_llm_sub_think = create_mas(
    "fdm_thinking_off",
    "llm",
    "results/mas_2/fdm_orch_llm_sub_think.csv",
)

# Config 3: LLM orchestrator (thinking off) with LLM subagents (thinking on)
mas_3_llm_orch_no_think_llm_sub_think = create_mas(
    "llm_thinking_off",
    "llm",
    "results/mas_3/llm_orch_no_think_llm_sub_think.csv",
)

# Config 4: Full FDM (FDM orchestrator + FDM subagents)
mas_4_fdm_orch_fdm_sub = create_mas(
    "fdm_thinking_off",
    "fdm",
    "results/mas_4/fdm_orch_fdm_sub.csv",
)

# Config 5: LLM orchestrator (thinking on) with FDM subagents
mas_5_llm_orch_think_fdm_sub = create_mas(
    "llm_thinking_on",
    "fdm",
    "results/mas_5/llm_orch_think_fdm_sub.csv",
)

__all__ = [
    "create_mas",
    "mas_1_llm_orch_think_llm_sub_think",
    "mas_2_fdm_orch_llm_sub_think",
    "mas_3_llm_orch_no_think_llm_sub_think",
    "mas_4_fdm_orch_fdm_sub",
    "mas_5_llm_orch_think_fdm_sub",
]
