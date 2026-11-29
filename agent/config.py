"""Settings from .env and a factory that returns the configured chat model.

Keys are read from the environment / a .env file, never hard-coded.
"""

import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
SAP_BASE_URL = os.getenv("SAP_BASE_URL", "http://127.0.0.1:8000")
MAX_TOKENS = 512  # a work order draft is ~200 tokens


def get_llm() -> BaseChatModel:
    """Return a chat model for LLM_PROVIDER (ollama | openai | anthropic), temperature 0."""
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        # reasoning=False turns off "thinking" output on models that have it (e.g. qwen3).
        # num_predict caps the answer length and repeat_penalty discourages loops: in
        # evaluation a small model once repeated one sentence until it hit no limit (75 min).
        return ChatOllama(
            model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False,
            num_predict=MAX_TOKENS, repeat_penalty=1.1, client_kwargs={"timeout": 180},
        )
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=OPENAI_MODEL, temperature=0, max_tokens=MAX_TOKENS)  # reads OPENAI_API_KEY
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=ANTHROPIC_MODEL, temperature=0, max_tokens=MAX_TOKENS)  # reads ANTHROPIC_API_KEY
    raise ValueError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}' (use ollama, openai or anthropic)")


def llm_name() -> str:
    """Human-readable provider/model, for logs."""
    model = {"ollama": OLLAMA_MODEL, "openai": OPENAI_MODEL, "anthropic": ANTHROPIC_MODEL}.get(LLM_PROVIDER)
    return f"{LLM_PROVIDER}/{model}"
