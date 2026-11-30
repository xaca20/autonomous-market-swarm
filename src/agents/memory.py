import hashlib
import os
from typing import Callable, Optional

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .researchers import _content_to_text
from .state import recent_history

HISTORY_WINDOW = int(os.getenv("CHAT_HISTORY_WINDOW", "12"))
HISTORY_MAX_CHARS = int(os.getenv("CHAT_HISTORY_MAX_CHARS", "8000"))
KEEP_LAST = 6

Summarizer = Callable[[str], str]


def shorten(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _extractive(text: str, limit: int = 1500) -> str:
    # awaryjne streszczenie bez LLM: początek każdej wypowiedzi
    lines = [shorten(line, 160) for line in text.splitlines() if line.strip()]
    return shorten("\n".join(lines), limit)


def make_summarizer(llm=None) -> Summarizer:
    """Streszczacz z cache'em; gdy LLM padnie, spada na wersję ekstrakcyjną."""
    cache: dict[str, str] = {}

    def summarize(text: str) -> str:
        key = hashlib.sha1(text.encode()).hexdigest()
        if key in cache:
            return cache[key]
        try:
            if llm is None:
                from .llm import get_llm

                model = get_llm("summarizer")
            else:
                model = llm
            prompt = [
                SystemMessage(
                    content="Summarize this earlier part of a conversation in at most 150 words. "
                    "Keep entities, numbers, decisions and open questions. Same language as the text."
                ),
                HumanMessage(content=text),
            ]
            out = _content_to_text(model.invoke(prompt).content).strip()
        except Exception:  # noqa: BLE001
            out = ""
        cache[key] = out or _extractive(text)
        return cache[key]

    return summarize


def _render(messages: list[BaseMessage]) -> str:
    return "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {_content_to_text(m.content)}" for m in messages
    )


def prepare_history(
    messages: list[BaseMessage],
    summarize: Optional[Summarizer] = None,
    window: int = HISTORY_WINDOW,
    max_chars: int = HISTORY_MAX_CHARS,
) -> tuple[str, list[BaseMessage]]:
    """Zwraca (streszczenie starszej rozmowy, ostatnie wiadomości).

    Krótka rozmowa przechodzi bez zmian; dłuższa jest ucinana do ostatnich
    KEEP_LAST wiadomości, a reszta ląduje w streszczeniu.
    """
    total = sum(len(_content_to_text(m.content)) for m in messages)
    if len(messages) <= window and total <= max_chars:
        return "", recent_history(messages, window)

    recent = recent_history(messages, KEEP_LAST)
    older = messages[: len(messages) - len(recent)]
    if not older:
        return "", recent
    summarize = summarize or _extractive
    return summarize(_render(older)), recent
