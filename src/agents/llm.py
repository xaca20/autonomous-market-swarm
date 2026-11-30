import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

DEFAULT_MODEL = "gemini-2.5-flash"


def _model_name(role: str) -> str:
    # np. GEMINI_SUPERVISOR_MODEL, fallback na GEMINI_MODEL
    specific = os.getenv(f"GEMINI_{role.upper()}_MODEL")
    return specific or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=8)
def get_llm(role: str = "worker", temperature: float = 0.0) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set (check .env)")

    return ChatGoogleGenerativeAI(
        model=_model_name(role),
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )
