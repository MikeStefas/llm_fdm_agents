from typing import Annotated, Optional

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from harness.mas_builder.finalizer import FinalizerNode
from harness.orchestrators.base import BaseOrchestrator
from harness.react_agents.base import BaseReactAgent


class State(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    state_step: int = 1
    next_subagent: Optional[str] = None
    subagent_prompt: Optional[str] = None
    task_id: Optional[str] = None


class MultiAgentSystem:
    def __init__(
        self,
        orchestrator: BaseOrchestrator,
        log_path: str,
        subagents: Optional[list[BaseReactAgent]] = None,
        finalizer_llm_client: Optional[ChatOpenAI] = None,
        max_steps: int = 8,
    ):
        self.orchestrator = orchestrator
        self.subagents: list[BaseReactAgent] = []
        if subagents is not None:
            self.set_subagents(subagents)
        elif orchestrator.has_subagents():
            self.subagents = orchestrator.get_subagents()

        self.finalizer = FinalizerNode(
            log_path=log_path,
            llm_client=finalizer_llm_client,
        )
        self.max_steps = max_steps

        self.builder = StateGraph(State)
        self.log_path = log_path
        self.set_log_path()

    def set_subagents(self, subagents: list[BaseReactAgent]) -> None:
        """Sets the subagents on the MAS and passes them to the orchestrator before building the graph."""
        self.subagents = subagents
        self.orchestrator.set_subagents(subagents)

    def build_graph(self):
        if not self.subagents:
            if self.orchestrator.has_subagents():
                self.subagents = self.orchestrator.get_subagents()
            else:
                raise ValueError(
                    "MultiAgentSystem has no subagents configured. "
                    "Provide subagents in __init__ or call mas.set_subagents(subagents) before build_graph()."
                )
        self.orchestrator.ensure_has_subagents()

        self.builder = StateGraph(State)
        self._create_orchestrator_node()
        self._create_all_subagent_nodes()
        self._create_finalizer_node()
        self._add_edges()
        self.set_log_path()
        return self.builder.compile()

    def _create_orchestrator_node(self):
        valid_actions = [s.subagent_name for s in self.subagents] + ["finalizer"]

        def orchestrator_node(state: State) -> dict:
            decision = self.orchestrator(state)
            if isinstance(decision, dict):
                next_action = str(decision["next_subagent"]).strip()
                subagent_prompt = str(decision["subagent_prompt"])
            else:
                next_action = str(decision).strip()
                subagent_prompt = None

            next_step = state.state_step + 1
            extra_messages: list[AnyMessage] = []
            if next_action not in valid_actions and next_step < self.max_steps:
                extra_messages.append(
                    HumanMessage(
                        content=(
                            f"Invalid action '{next_action}'. "
                            f"Respond with ONLY one of: {', '.join(valid_actions)}."
                        )
                    )
                )

            update: dict = {
                "next_subagent": next_action,
                "state_step": next_step,
                "task_id": state.task_id,
            }
            if subagent_prompt is not None:
                update["subagent_prompt"] = subagent_prompt
            if extra_messages:
                update["messages"] = extra_messages
            return update

        self.builder.add_node("orchestrator", orchestrator_node)
        return orchestrator_node

    def _create_subagent_node(self, name: str, subagent):
        def subagent_node(state: State) -> dict:
            messages = list(state.messages)
            if state.subagent_prompt:
                messages.append(HumanMessage(content=state.subagent_prompt))
            res = subagent(messages, state_step=state.state_step, task_id=state.task_id)
            return {
                "messages": [AIMessage(content=res, name=name)],
                "subagent_prompt": None,
                "task_id": state.task_id,
            }

        return subagent_node

    def _create_all_subagent_nodes(self):
        for subagent in self.subagents:
            name = subagent.subagent_name
            self.builder.add_node(name, self._create_subagent_node(name, subagent))

    def _create_finalizer_node(self):
        def finalizer_node(state: State) -> dict:
            output_text = self.finalizer(
                state.messages,
                state_step=state.state_step,
                task_id=state.task_id,
            )
            return {
                "messages": [AIMessage(content=output_text, name="finalizer")],
                "task_id": state.task_id,
            }

        self.builder.add_node("finalizer", finalizer_node)
        return finalizer_node

    def _add_edges(self):
        self.builder.add_conditional_edges(
            START,
            self._entry_condition,
            {"orchestrator": "orchestrator", "finalizer": "finalizer"},
        )
        for subagent in self.subagents:
            name = subagent.subagent_name
            self.builder.add_conditional_edges(
                name,
                self._post_subagent_condition,
                {"orchestrator": "orchestrator", "finalizer": "finalizer"},
            )
        self.builder.add_edge("finalizer", END)

        routing_destinations = {subagent.subagent_name: subagent.subagent_name for subagent in self.subagents}
        routing_destinations["orchestrator"] = "orchestrator"
        routing_destinations["finalizer"] = "finalizer"

        self.builder.add_conditional_edges(
            "orchestrator",
            self._routing_condition,
            routing_destinations,
        )

    def _entry_condition(self, state: State) -> str:
        return "finalizer" if state.state_step >= self.max_steps else "orchestrator"

    def _post_subagent_condition(self, state: State) -> str:
        return "finalizer" if state.state_step >= self.max_steps else "orchestrator"

    def _routing_condition(self, state: State) -> str:
        for subagent in self.subagents:
            if state.next_subagent == subagent.subagent_name:
                return subagent.subagent_name
        if state.next_subagent == "finalizer" or state.state_step >= self.max_steps:
            return "finalizer"
        return "orchestrator"

    def set_log_path(self, new_log_path: Optional[str] = None):
        if new_log_path:
            self.log_path = new_log_path
        for subagent in self.subagents:
            subagent.set_log_path(self.log_path)
        self.orchestrator.set_log_path(self.log_path)
        self.finalizer.set_log_path(self.log_path)
