from config import (
    fdm_client,
    llm_client_thinking_off,
    llm_client_thinking_on,
)
from harness.react_agents.fdm_react_agent import FDMReactAgent
from harness.react_agents.llm_react_agent import LLMReactAgent
from harness.tools import (
    CODE_TOOLS,
    DOC_READER_TOOLS,
    MEDIA_READER_TOOLS,
    WEB_SEARCH_TOOLS,
)
from harness.utils import (
    CODE_INTERPRETER_DESCRIPTION,
    DOC_READER_DESCRIPTION,
    MEDIA_READER_DESCRIPTION,
    WEB_SEARCH_DESCRIPTION,
)

_SUBAGENT_SPECS = (
    ("web_search", WEB_SEARCH_TOOLS, WEB_SEARCH_DESCRIPTION),
    ("doc_reader", DOC_READER_TOOLS, DOC_READER_DESCRIPTION),
    ("media_reader", MEDIA_READER_TOOLS, MEDIA_READER_DESCRIPTION),
    ("code_interpreter", CODE_TOOLS, CODE_INTERPRETER_DESCRIPTION),
)


def create_llm_subagents() -> list[LLMReactAgent]:
    """Create a fresh set of LLM-backed ReAct subagents for one MAS instance."""
    return [
        LLMReactAgent(
            subagent_name=name,
            tools=tools,
            description=desc,
            llm_client=llm_client_thinking_on,
        )
        for name, tools, desc in _SUBAGENT_SPECS
    ]


def create_fdm_subagents() -> list[FDMReactAgent]:
    """Create a fresh set of FDM-routed ReAct subagents for one MAS instance."""
    return [
        FDMReactAgent(
            subagent_name=name,
            tools=tools,
            description=desc,
            fdm_client=fdm_client,
            llm_client=llm_client_thinking_on,
            summary_llm_client=llm_client_thinking_off,
        )
        for name, tools, desc in _SUBAGENT_SPECS
    ]


llm_subagents_thinking_on = create_llm_subagents()
(
    llm_web_search_thinking_on,
    llm_doc_reader_thinking_on,
    llm_media_reader_thinking_on,
    llm_code_interpreter_thinking_on,
) = llm_subagents_thinking_on

fdm_subagents_thinking_on = create_fdm_subagents()
(
    fdm_web_search_thinking_on,
    fdm_doc_reader_thinking_on,
    fdm_media_reader_thinking_on,
    fdm_code_interpreter_thinking_on,
) = fdm_subagents_thinking_on
