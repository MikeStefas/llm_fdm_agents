import json
import time
from typing import Optional, cast
from typing_extensions import override
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from typesafe_sdk import Choice, SystemOneResponse, TypeSafeClient

from harness.react_agents.base import BaseReactAgent
from harness.utils import print_state_to_console_and_md
from harness.utils.react_agent_prompts import (
    FDM_REACT_FINISH_ACTION,
    FDM_REACT_FINISH_DESCRIPTION,
    FDM_REACT_INSTRUCTIONS_TEMPLATE,
)


class FDMReactAgent(BaseReactAgent):
    criteria: dict[str, str]
    fdm_client: TypeSafeClient
    llm_client: ChatOpenAI
    summary_llm_client: ChatOpenAI

    def __init__(
        self,
        subagent_name: str,
        tools: list[Tool],
        description: str,
        fdm_client: TypeSafeClient,
        llm_client: ChatOpenAI,
        summary_llm_client: Optional[ChatOpenAI] = None,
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
        self.criteria = self._get_criteria()
        self.fdm_client = fdm_client
        self.summary_llm_client = summary_llm_client or llm_client

    @override
    def _summarise(self, messages: list[BaseMessage]):
        if self.tools:
            try:
                return self.summary_llm_client.bind_tools(self.tools, tool_choice="none").invoke(messages)
            except Exception:
                pass
        return self.summary_llm_client.invoke(messages)

    @staticmethod
    def _get_tool_param_names(tool: Tool) -> tuple[set[str], set[str]]:
        """Return (all_parameter_names, required_parameter_names) for a tool."""
        try:
            schema = tool.get_input_schema().model_json_schema()
        except Exception:
            args = getattr(tool, "args", None) or {}
            return set(args.keys()), set(args.keys())
        props = set((schema.get("properties") or {}).keys())
        required = set(schema.get("required") or [])
        return props, required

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
                step_fdm_in = 0
                step_fdm_out = 0
                step_llm_in = 0
                step_llm_out = 0

                # fdm decides next action and calc usage
                route_messages = [m for m in messages if not isinstance(m, SystemMessage)]
                route_state_text = f"Role: {self.subagent_name}\n{self.state_to_text(route_messages)}"
                route_input = (
                    f"State:\n{route_state_text}\n\n"
                    f"Instructions:\n{FDM_REACT_INSTRUCTIONS_TEMPLATE.format(tools=list(self.criteria.keys()))}\n\n"
                    f"Criteria:\n{json.dumps(self.criteria, indent=2)}"
                )
                print(
                    "\n" + "=" * 60
                    + f"\n[FDM SUBAGENT ROUTING INPUT ({self.subagent_name} | loop {substep_count})]\n"
                    + f"{route_input}\n"
                    + "=" * 60
                )
                t_fdm_start = time.perf_counter()
                action, res = self._route(messages)
                fdm_duration = time.perf_counter() - t_fdm_start
                if res.usage is not None:
                    step_fdm_in += res.usage.input_tokens
                    step_fdm_out += res.usage.output_tokens

                print_state_to_console_and_md(
                    log_path=self.log_path,
                    title=f"fdm subagent routing ({self.subagent_name})",
                    input_text=route_input,
                    output_text=action,
                )

                # If finish action, generate final response directly
                if action.lower() in ["no tool call", "finish"]:
                    finish_prompt = list(messages) + [
                        HumanMessage(
                            content="You have gathered the necessary observations. "
                            "Please provide a concise bulleted summary of your findings (max 4-5 bullet points) in plain text based on the observations above. "
                            "Do NOT output internal monologue or call any tools."
                        )
                    ]
                    print(
                        "\n" + "=" * 60
                        + f"\n[FDM SUBAGENT SUMMARY INPUT ({self.subagent_name} | loop {substep_count})]\n"
                        + f"Messages:\n{self.state_to_text(finish_prompt)}\n"
                        + "=" * 60
                    )
                    t_llm_start = time.perf_counter()
                    final_res = self._summarise(finish_prompt)
                    llm_duration = time.perf_counter() - t_llm_start
                    if final_res.usage_metadata:
                        step_llm_in += final_res.usage_metadata["input_tokens"]
                        step_llm_out += final_res.usage_metadata["output_tokens"]
                    duration = fdm_duration + llm_duration
                    self.log_step(
                        substep_count=substep_count,
                        llm_tkns_in=step_llm_in,
                        llm_tkns_out=step_llm_out,
                        fdm_tkns_in=step_fdm_in,
                        fdm_tkns_out=step_fdm_out,
                        duration=duration,
                        final_response=str(final_res.content),
                        error=None,
                        state_step=state_step,
                        task_id=task_id,
                    )
                    print_state_to_console_and_md(
                        log_path=self.log_path,
                        title=f"fdm subagent llm summary ({self.subagent_name})",
                        input_text=self.state_to_text(finish_prompt),
                        output_text=str(final_res.content),
                    )
                    break

                tool = self.tools_by_name[action]
                all_params, required_params = self._get_tool_param_names(tool)
                call_id = f"fdm_call_{state_step}_{substep_count}"

                if not all_params:
                    llm_duration = 0.0
                    arg_res = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": action,
                                "args": {},
                                "id": call_id,
                                "type": "tool_call",
                            }
                        ],
                    )
                else:
                    t_llm_start = time.perf_counter()
                    arg_res = self._generate_args(messages, action)
                    llm_duration = time.perf_counter() - t_llm_start
                    if arg_res.usage_metadata:
                        step_llm_in += arg_res.usage_metadata["input_tokens"]
                        step_llm_out += arg_res.usage_metadata["output_tokens"]

                    if not arg_res.tool_calls and not required_params:
                        arg_res.content = ""
                        arg_res.tool_calls = [
                            {
                                "name": action,
                                "args": {},
                                "id": call_id,
                                "type": "tool_call",
                            }
                        ]

                args_output = (
                    f"Tool Calls: {arg_res.tool_calls}"
                    if arg_res.tool_calls
                    else f"Content: {arg_res.content}"
                )
                args_input_text = f"Action: {action}\nMessages:\n{self.state_to_text(messages)}"
                print_state_to_console_and_md(
                    log_path=self.log_path,
                    title=f"fdm subagent llm args ({self.subagent_name})",
                    input_text=args_input_text,
                    output_text=args_output,
                )

                duration = fdm_duration + llm_duration

                # If no tool calls were produced by the LLM
                if not arg_res.tool_calls:
                    substep_error = f"LLM did not produce arguments for chosen action '{action}'."
                    self.log_step(
                        substep_count=substep_count,
                        llm_tkns_in=step_llm_in,
                        llm_tkns_out=step_llm_out,
                        fdm_tkns_in=step_fdm_in,
                        fdm_tkns_out=step_fdm_out,
                        duration=duration,
                        final_response=str(arg_res.content),
                        error=substep_error,
                        state_step=state_step,
                        task_id=task_id,
                    )
                    messages.append(arg_res)
                    messages.append(
                        HumanMessage(
                            content=f"Error: You did not call the tool '{action}'. You must invoke '{action}' with valid arguments."
                        )
                    )
                    continue

                # Single tool call!!!!
                active_tool_call = arg_res.tool_calls[0]
                arg_res.tool_calls = [active_tool_call]
                messages.append(arg_res)  # log required tool

                tool_msg, substep_error, last_tool_input, is_repeated = self.execute_tool_call(
                    active_tool_call,
                    last_input=last_tool_input,
                    seen_observations=seen_observations,
                )
                messages.append(tool_msg)  # log tool res

                step_response = arg_res.content if arg_res.content else str(tool_msg.content)
                self.log_step(
                    substep_count=substep_count,
                    llm_tkns_in=step_llm_in,
                    llm_tkns_out=step_llm_out,
                    fdm_tkns_in=step_fdm_in,
                    fdm_tkns_out=step_fdm_out,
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
                    title=f"fdm subagent tool ({self.subagent_name})",
                    input_text=f"Tool: {active_tool_call['name']}\nArgs: {json.dumps(active_tool_call['args'])}",
                    output_text=str(tool_msg.content),
                )

            if final_res is not None and str(final_res.content).strip():
                return str(final_res.content).strip()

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

    def _route(self, state: list[BaseMessage]) -> tuple[str, SystemOneResponse]:
        """FDM decides next tool call """
        #rm unecessary llm sys prompt
        route_state = [m for m in state if not isinstance(m, SystemMessage)]

        res = self.fdm_client.system_one(
            state=f"Role: {self.subagent_name}\n{self.state_to_text(route_state)}",
            questions={"next_action": Choice(
                instructions=FDM_REACT_INSTRUCTIONS_TEMPLATE.format(tools=list(self.criteria.keys())),
                criteria=self.criteria,
            )},
        )
        action = str(res.answers["next_action"].choice).strip().strip("'\"")
        return action, res

    def _generate_args(self, state: list[BaseMessage], action: str) -> AIMessage:
        """LLM generates arguments for tool call"""
        tool = self.tools_by_name[action]
        arg_system = SystemMessage(
            content=(
                f"{self.system_prompt}\n\n"
                f"You are generating arguments for the selected tool '{action}'. "
                f"You MUST invoke '{action}' now with valid arguments based on the conversation. "
                "Do NOT finish or respond with plain text without calling the tool."
            )
        )
        history = [m for m in state if not isinstance(m, SystemMessage)]
        prompt = [arg_system, *history, HumanMessage(content=f"Invoke tool '{action}' now with valid arguments.")]
        print(
            "\n" + "=" * 60
            + f"\n[FDM SUBAGENT ARGS INPUT ({self.subagent_name})]\n"
            + f"Bound tool (single): {[tool.name]}\n\n"
            + f"Messages:\n{self.state_to_text(prompt)}\n"
            + "=" * 60
        )
        bound_llm = self.llm_client.bind_tools([tool], parallel_tool_calls=False, tool_choice=tool.name)
        return cast(AIMessage, bound_llm.invoke(prompt))

    def _get_criteria(self) -> dict[str, str]:
        criteria = {}
        for tool_name, tool in self.tools_by_name.items():
            desc = (tool.description or tool_name).strip()
            try:
                schema = tool.get_input_schema().model_json_schema()
            except Exception:
                schema = {}
            props = schema.get("properties") or {}
            required = set(schema.get("required") or [])
            if props:
                param_parts = []
                for pname, pinfo in props.items():
                    ptype = pinfo.get("type", "any")
                    req_tag = "required" if pname in required else f"default={pinfo.get('default')!r}"
                    pdesc = str(pinfo.get("description") or "").strip()
                    part = f"{pname} ({ptype}, {req_tag})" + (f": {pdesc}" if pdesc else "")
                    param_parts.append(part)
                desc = f"{desc} Parameters: {'; '.join(param_parts)}"
            criteria[tool_name] = desc
        criteria[FDM_REACT_FINISH_ACTION] = FDM_REACT_FINISH_DESCRIPTION
        return criteria
