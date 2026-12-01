from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

DEFAULT_MODEL = "gemini-3.6-flash"

_limiters: dict[str, InMemoryRateLimiter] = {}


def _model_name(role: str, fallback: str | None) -> str:
    # np. GEMINI_WEB_RESEARCHER_MODEL -> GEMINI_WORKER_MODEL -> GEMINI_MODEL
    names = [f"GEMINI_{role.upper()}_MODEL"]
    if fallback:
        names.append(f"GEMINI_{fallback.upper()}_MODEL")
    names.append("GEMINI_MODEL")
    return next((os.environ[n] for n in names if os.getenv(n)), DEFAULT_MODEL)


def _limiter(model: str):
    # GEMINI_RPM = limit zapytań na minutę; limity Google są liczone osobno dla każdego modelu
    rpm = float(os.getenv("GEMINI_RPM") or 0)
    if rpm <= 0:
        return None
    if model not in _limiters:
        _limiters[model] = InMemoryRateLimiter(
            requests_per_second=rpm / 60, check_every_n_seconds=0.2, max_bucket_size=1
        )
    return _limiters[model]


@lru_cache(maxsize=8)
def get_llm(role: str = "worker", temperature: float = 0.0, fallback: str | None = None) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set (check .env)")

    model = _model_name(role, fallback)
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=int(os.getenv("GEMINI_RETRIES", "6")),
        timeout=float(os.getenv("GEMINI_TIMEOUT", "90")),
        rate_limiter=_limiter(model),
    )
