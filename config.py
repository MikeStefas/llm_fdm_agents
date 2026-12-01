import os
from typing import Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typesafe_sdk import TypeSafeClient

load_dotenv(override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_FDM_BASE_URL = "https://openrouter.ai/api"

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
DEFAULT_FDM_MODEL = "cloudflare/clef-flash"

PINNED_PROVIDER_EXTRA_BODY = {
    "provider": {
        "order": ["SiliconFlow"],
        "allow_fallbacks": True,
    }
}

FDM_PROVIDER_EXTRA_BODY = {
    "provider": {
        "order": ["DeepInfra"],
        "allow_fallbacks": False,
    }
}


class DeterministicFDMClient(TypeSafeClient):
    def system_one(self, state: Any, questions: Any) -> Any:
        return super().system_one(
            state=state,
            questions=questions,
            extra_body={
                "seed": 42,
                **FDM_PROVIDER_EXTRA_BODY,
            },
        )


llm_client_thinking_off = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    seed=42,
    request_timeout=90.0,
    max_retries=2,
    reasoning_effort="none",
    extra_body=PINNED_PROVIDER_EXTRA_BODY,
)

llm_client_thinking_on = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    seed=42,
    request_timeout=90.0,
    max_retries=2,
    extra_body=PINNED_PROVIDER_EXTRA_BODY,
)

finalizer_llm_client = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    max_tokens=4096,
    seed=42,
    request_timeout=90.0,
    max_retries=2,
    reasoning_effort="none",
    extra_body=PINNED_PROVIDER_EXTRA_BODY,
)

fdm_client = DeterministicFDMClient(
    model=DEFAULT_FDM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_FDM_BASE_URL,
    timeout=90.0,
)

__all__ = [
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_FDM_BASE_URL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_FDM_MODEL",
    "PINNED_PROVIDER_EXTRA_BODY",
    "DeterministicFDMClient",
    "finalizer_llm_client",
    "llm_client_thinking_off",
    "llm_client_thinking_on",
    "fdm_client",
]
