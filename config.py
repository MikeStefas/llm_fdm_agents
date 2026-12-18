import os
import time
from typing import Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typesafe_sdk import TypeSafeClient

load_dotenv(override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_FDM_BASE_URL = "https://openrouter.ai/api"
FASTINO_API_KEY = os.getenv("FASTINO_API_KEY")
FASTINO_BASE_URL = "https://api.fastino.ai"

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
DEFAULT_FDM_MODEL = os.getenv("FDM_MODEL", "cloudflare/clef-flash")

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
        max_retries = 6
        for attempt in range(max_retries + 1):
            try:
                return super().system_one(
                    state=state,
                    questions=questions,
                    extra_body={"seed": 42, **FDM_PROVIDER_EXTRA_BODY},
                )
            except Exception as e:
                if attempt == max_retries:
                    raise
                print(f"[FDM] Error ({e}), retrying in 45s ({attempt + 1}/{max_retries})...")
                time.sleep(45)


llm_client_thinking_off = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    seed=42,
    request_timeout=90.0,
    max_retries=6,
    reasoning_effort="none",
    extra_body=PINNED_PROVIDER_EXTRA_BODY,
)

llm_client_thinking_on = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    seed=42,
    request_timeout=90.0,
    max_retries=6,
    extra_body=PINNED_PROVIDER_EXTRA_BODY,
)

finalizer_llm_client = ChatOpenAI(
    model=DEFAULT_LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    max_tokens=4096,
    seed=42,
    request_timeout=90.0,
    max_retries=6,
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
    "FASTINO_API_KEY",
    "FASTINO_BASE_URL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_FDM_MODEL",
    "PINNED_PROVIDER_EXTRA_BODY",
    "DeterministicFDMClient",
    "finalizer_llm_client",
    "llm_client_thinking_off",
    "llm_client_thinking_on",
    "fdm_client",
]
