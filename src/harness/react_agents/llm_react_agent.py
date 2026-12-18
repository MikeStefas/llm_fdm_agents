import json
import time
from typing import Optional
from typing_extensions import override
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI

from harness.react_agents.base import BaseReactAgent
from harness.utils import print_state_to_console_and_md


class LLMReactAgent(BaseReactAgent):
    bound_llm: Runnable[object, object]

    def __init__(
        self,
        subagent_name: str,
        tools: list[Tool],
        description: str,
        llm_client: ChatOpenAI,
        log_path: Optional[str] = None,
        max_iter: int = 12,
    ) -> None:
        super().__init__(
            subagent_name=subagent_name,
            tools=tools,
            description=description,
            llm_client=llm_client,
            log_path=log_path,
            max_iter=max_iter,
        )
        self.bound_llm = self.llm_client.bind_tools(self.tools, parallel_tool_calls=False)

    @override
    def react(self, state: list[BaseMessage], state_step: int = 0, task_id: str | None = None) -> str:
        if self.log_path is None:
            raise ValueError("log_path is not set. Call set_log_path() before running react agent.")
        substep_count = 0
        final_res = None
        messages = self.prepare_messages(state)
        t_substep_start = time.perf_counter()
        last_tool_input = None
        seen_observations: set[tuple[str, str]] = set()

        try:
            for i in range(self.max_iter):
                substep_count = i + 1
                t_substep_start = time.perf_counter()
                step_tkns_in = 0
                step_tkns_out = 0

                # llm decides next action/tool and args
                print(
                    "\n" + "=" * 60
                    + f"\n[LLM SUBAGENT INPUT ({self.subagent_name} | loop {substep_count})]\n"
                    + f"Bound tools: {[t.name for t in self.tools]}\n\n"
                    + f"Messages:\n{self.state_to_text(messages)}\n"
                    + "=" * 60
                )
                t_api_start = time.perf_counter()
                res = self.bound_llm.invoke(messages)
                duration = time.perf_counter() - t_api_start
                if res.usage_metadata:
                    step_tkns_in = res.usage_metadata["input_tokens"]
                    step_tkns_out = res.usage_metadata["output_tokens"]

                # If no tool calls, this is the final natural response directly
                if not res.tool_calls:
                    final_res = res
                    self.log_step(
                        substep_count=substep_count,
                        llm_tkns_in=step_tkns_in,
                        llm_tkns_out=step_tkns_out,
                        fdm_tkns_in=0,
                        fdm_tkns_out=0,
                        duration=duration,
                        final_response=str(res.content),
                        error=None,
                        state_step=state_step,
                        task_id=task_id,
                    )
                    print_state_to_console_and_md(
                        log_path=self.log_path,
                        title=f"llm subagent ({self.subagent_name})",
                        input_text=self.state_to_text(messages),
                        output_text=str(res.content),
                    )
                    break

                # Enforce single tool call!!!!
                active_tool_call = res.tool_calls[0]
                res.tool_calls = [active_tool_call]
                messages.append(res)  # log required tool

                tool_msg, substep_error, last_tool_input, is_repeated = self.execute_tool_call(
                    active_tool_call,
                    last_input=last_tool_input,
                    seen_observations=seen_observations,
                )
                messages.append(tool_msg)  # log tool res

                step_response = res.content if res.content else str(tool_msg.content)
                self.log_step(
                    substep_count=substep_count,
                    llm_tkns_in=step_tkns_in,
                    llm_tkns_out=step_tkns_out,
                    fdm_tkns_in=0,
                    fdm_tkns_out=0,
                    duration=duration,
                    final_response=step_response,
                    tool_name=str(active_tool_call["name"]),
                    tool_args=active_tool_call["args"],
                    error=substep_error,
                    state_step=state_step,
                    task_id=task_id,
                )
                print_state_to_console_and_md(
                    log_path=self.log_path,
                    title=f"llm subagent ({self.subagent_name})",
                    input_text=self.state_to_text(messages[:-2]),  # messages before adding res and tool_msg
                    output_text=f"Tool: {active_tool_call['name']}\nArgs: {json.dumps(active_tool_call['args'])}\nObservation: {tool_msg.content}",
                )

            # If final response has substantive text, return it
            if final_res is not None and str(final_res.content).strip():
                return str(final_res.content).strip()

            # Otherwise (max_iter surpassed or model returned empty content on tool stop), synthesize summary
            return self.synthesize_fallback(
                messages=messages,
                substep_count=substep_count,
                state_step=state_step,
                task_id=task_id,
            )
        except Exception as e:
            return self.handle_unhandled_exception(
                e=e,
                substep_count=substep_count,
                t_substep_start=t_substep_start,
                state_step=state_step,
                task_id=task_id,
            )
