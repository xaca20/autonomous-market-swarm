"""Tryb offline: sztuczne modele i wyszukiwarka, żeby pokazać graf i UI bez kluczy."""
import json
import os
import time
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from . import tools
from .graph import SupervisorDecision, TaskSpec, build_graph

DELAY = float(os.getenv("DEMO_DELAY", "0.5"))

_real = {"search_web": tools.search_web, "fetch_page": tools.fetch_page}


def fake_search_web(query, max_results=5, topic="general", days=None, provider="auto"):
    time.sleep(DELAY)
    slug = "".join(c if c.isalnum() else "-" for c in query.lower())[:40].strip("-")
    return [
        {
            "title": f"[DEMO] Raport rynkowy: {query[:60]}",
            "url": f"https://demo.example.com/raport/{slug}",
            "snippet": "Przykładowy wynik. Rynek rośnie ok. 18% rocznie, głównymi graczami są trzy duże firmy.",
        },
        {
            "title": "[DEMO] Wiadomości branżowe",
            "url": f"https://demo.example.com/news/{slug}",
            "snippet": "Przykładowa wiadomość o nowej inwestycji i zmianach regulacyjnych.",
        },
    ][:max_results]


def fake_fetch_page(url, max_chars=8000):
    time.sleep(DELAY)
    return {
        "url": url,
        "title": "[DEMO] Przykładowa strona",
        "description": "",
        "text": "Wartość rynku w 2025 r.: 12 mld zł. Prognoza CAGR 2025-2030: 18%. "
        "Udział trzech największych firm: 54%. (dane przykładowe)",
        "truncated": False,
        "links": [],
    }


def enable(on: bool = True) -> None:
    """Podmienia (albo przywraca) prawdziwe funkcje wyszukiwania i pobierania stron."""
    tools.search_web = fake_search_web if on else _real["search_web"]
    tools.fetch_page = fake_fetch_page if on else _real["fetch_page"]


def _last_human(messages) -> str:
    return next((m.content for m in reversed(messages) if m.type == "human"), "")


def _is_smalltalk(text: str) -> bool:
    t = text.lower().strip(" !.")
    return len(t) < 25 and "?" not in t and any(
        w in t for w in ("dzięki", "dzieki", "cześć", "czesc", "hej", "ok", "thanks", "hi")
    )


class DemoSupervisor:
    def with_structured_output(self, schema):
        def decide(messages):
            time.sleep(DELAY)
            query = _last_human(messages[1:])
            system = messages[0].content
            if _is_smalltalk(query):
                return SupervisorDecision(reasoning="Small talk, badania niepotrzebne.", action="finish")
            if "(none yet)" in system.split("Findings so far:")[-1][:20]:
                return SupervisorDecision(
                    reasoning="Dzielę pytanie na wielkość rynku, aktualne newsy i konkurencję.",
                    action="delegate",
                    tasks=[
                        TaskSpec(worker="data_gatherer", instruction=f"Market size and growth for: {query}"),
                        TaskSpec(worker="news_gatherer", instruction=f"Recent news and events for: {query}"),
                        TaskSpec(worker="web_researcher", instruction=f"Main competitors and players for: {query}"),
                    ],
                )
            return SupervisorDecision(reasoning="Wyniki wystarczają do odpowiedzi.", action="finish")

        return RunnableLambda(decide)


class DemoWorker(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "demo-worker"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(DELAY)
        task = next(
            (l.split("Your assigned task:", 1)[1].strip() for m in messages for l in str(m.content).splitlines()
             if "Your assigned task:" in l),
            "task",
        )
        tool_msgs = [m for m in messages if m.type == "tool"]
        if not tool_msgs:
            msg = AIMessage(content="", tool_calls=[
                {"name": "web_search", "args": {"query": task}, "id": uuid.uuid4().hex}])
        elif len(tool_msgs) == 1:
            try:
                url = json.loads(tool_msgs[0].content)[0]["url"]
            except Exception:  # noqa: BLE001
                url = "https://demo.example.com"
            msg = AIMessage(content="", tool_calls=[
                {"name": "fetch_webpage", "args": {"url": url}, "id": uuid.uuid4().hex}])
        else:
            msg = AIMessage(content=(
                f"- [DEMO] Zadanie: {task}\n"
                "- Wartość rynku ok. 12 mld zł (2025), CAGR 18% [https://demo.example.com/raport]\n"
                "- Trzech największych graczy ma łącznie 54% udziału [https://demo.example.com/raport]\n"
                "- Dane przykładowe, bez weryfikacji."))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class DemoSynthesizer(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "demo-synth"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(DELAY)
        system = str(messages[0].content)
        done = [l for l in system.splitlines() if l.startswith("### [done]")]
        query = _last_human(messages[1:])
        if not done:
            text = "Chętnie pomogę. Napisz, jaki rynek lub firmę mam sprawdzić. *(tryb demo)*"
        else:
            bullets = "\n".join(f"- {l.split(': ', 1)[-1]}" for l in done)
            text = (
                f"**Podsumowanie (tryb demo)**\n\nPytanie: *{query}*\n\n"
                f"Rój wykonał {len(done)} zadania badawcze:\n{bullets}\n\n"
                "Rynek rośnie w tempie ok. 18% rocznie, a trzech największych graczy ma ponad połowę udziału. "
                "Źródła: [raport](https://demo.example.com/raport), [newsy](https://demo.example.com/news).\n\n"
                "*To odpowiedź wygenerowana bez Gemini. Dane są przykładowe.*"
            )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def build_demo_graph(knowledge=None, **kwargs):
    enable(True)
    if knowledge is not None:
        kwargs.setdefault("graph_retriever", knowledge.retriever)
        kwargs.setdefault("knowledge_writer", knowledge.writer)
    return build_graph(
        supervisor_llm=DemoSupervisor(),
        worker_llm=DemoWorker(),
        synthesizer_llm=DemoSynthesizer(),
        **kwargs,
    )


if __name__ == "__main__":
    import sys

    from langchain_core.messages import HumanMessage

    from .knowledge import build_knowledge

    app = build_demo_graph(build_knowledge(demo=True))
    question = " ".join(sys.argv[1:]) or "Jak wygląda rynek pojazdów elektrycznych w Polsce?"
    cfg = {"configurable": {"thread_id": "demo-cli"}}
    result = app.invoke({"messages": [HumanMessage(content=question)]}, cfg)
    print(result["final_answer"])
