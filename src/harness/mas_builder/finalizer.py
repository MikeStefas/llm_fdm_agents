import time
from typing import Optional

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from langchain_openai import ChatOpenAI

from harness.utils.logger import append_to_csv, print_state_to_console_and_md
from harness.utils.finalizer_prompts import (
    FINALIZER_TASK_PROMPT_TEMPLATE,
    GAIA_FINALIZER_PROMPT,
)
from harness.utils.state_formatter import state_to_text


class FinalizerNode:
    system_prompt: str
    log_path: str
    llm_client: ChatOpenAI

    def __init__(
        self,
        log_path: str = "",
        llm_client: Optional[ChatOpenAI] = None,
    ) -> None:
        self.system_prompt = GAIA_FINALIZER_PROMPT
        self.log_path = log_path
        if llm_client is None:
            from config import finalizer_llm_client
            llm_client = finalizer_llm_client
        self.llm_client = llm_client

    def set_log_path(self, log_path: str) -> None:
        self.log_path = log_path

    @staticmethod
    def state_to_text(messages: list[AnyMessage]) -> str:
        return state_to_text(messages)

    def finalize(
        self,
        messages: list[AnyMessage],
        state_step: int = 0,
        task_id: Optional[str] = None,
    ) -> str:
        t_start = time.perf_counter()
        past_conversation = self.state_to_text(messages)

        try:
            res = self.llm_client.invoke([
                SystemMessage(content=self.system_prompt),
                HumanMessage(
                    content=FINALIZER_TASK_PROMPT_TEMPLATE.format(past_conversation=past_conversation)
                ),
            ])
            output_text = str(res.content).strip()
            duration = time.perf_counter() - t_start
            usage = getattr(res, "usage_metadata", None) or {}
            llm_client_tkns_in = usage.get("input_tokens", 0)
            llm_client_tkns_out = usage.get("output_tokens", 0)
            self.log_step(
                state_step=state_step,
                llm_client_tkns_in=llm_client_tkns_in,
                llm_client_tkns_out=llm_client_tkns_out,
                fdm_tkns_in=0,
                fdm_tkns_out=0,
                duration=duration,
                response=output_text,
                error=None,
                task_id=task_id,
            )
            print_state_to_console_and_md(
                log_path=self.log_path,
                title="finalizer",
                input_text=f"System Prompt:\n{self.system_prompt}\n\nTask:\n{FINALIZER_TASK_PROMPT_TEMPLATE.format(past_conversation=past_conversation)}",
                output_text=output_text,
            )
            return output_text
        except Exception as e:
            duration = time.perf_counter() - t_start
            error = str(e)
            self.log_step(
                state_step=state_step,
                llm_client_tkns_in=0,
                llm_client_tkns_out=0,
                fdm_tkns_in=0,
                fdm_tkns_out=0,
                duration=duration,
                response=None,
                error=error,
                task_id=task_id,
            )
            raise

    def log_step(
        self,
        state_step: int,
        llm_client_tkns_in: int,
        llm_client_tkns_out: int,
        fdm_tkns_in: int,
        fdm_tkns_out: int,
        duration: float,
        response: Optional[str] = None,
        error: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> None:
        log = {
            "task_id": task_id,
            "node": "finalizer",
            "subagent_steps": None,
            "state_step": state_step,
            "reasoning": False,
            "compute_time_seconds": duration,
            "llm_tkns_in": llm_client_tkns_in,
            "llm_tkns_out": llm_client_tkns_out,
            "fdm_tkns_in": fdm_tkns_in,
            "fdm_tkns_out": fdm_tkns_out,
            "response": response,
            "error": error,
        }
        print(log)
        append_to_csv(self.log_path, log)

    def __call__(
        self,
        messages: list[AnyMessage],
        state_step: int = 0,
        task_id: Optional[str] = None,
    ) -> str:
        return self.finalize(messages, state_step=state_step, task_id=task_id)
