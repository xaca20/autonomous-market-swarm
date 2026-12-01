from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from .llm import get_llm
from .state import Finding, GraphContext, WorkerState
from .tools import fetch_webpage_tool, web_search_tool

MAX_TOOL_STEPS = int(os.getenv("WORKER_MAX_TOOL_STEPS", "6"))
MAX_TOOL_OUTPUT_CHARS = 12_000

_COMMON_RULES = """
Rules:
- Use the tools to gather facts; do not rely on prior knowledge for numbers, dates or recent events.
- Prefer primary and reputable sources (company reports, regulators, established media, research firms).
- Every key fact in your report must cite its source URL in square brackets, e.g. [https://...].
- If sources conflict or data is missing, say so explicitly instead of guessing.
- Finish with a concise, structured report (bullet points) focused only on the assigned task.
"""


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    description: str  # trafia do promptu supervisora
    system_prompt: str
    tools: list[BaseTool] = field(default_factory=list)


WORKERS: dict[str, WorkerSpec] = {
    spec.name: spec
    for spec in [
        WorkerSpec(
            name="web_researcher",
            description=(
                "General market researcher: searches the web and reads pages to find "
                "market overviews, competitors, products, pricing and trends."
            ),
            system_prompt=(
                "You are a market intelligence researcher. Search the web, open the most "
                "relevant pages and extract facts that answer the assigned task." + _COMMON_RULES
            ),
            tools=[web_search_tool, fetch_webpage_tool],
        ),
        WorkerSpec(
            name="news_gatherer",
            description=(
                "News scout: finds recent news, announcements, deals, regulatory events "
                "and sentiment about companies or markets (last weeks/months)."
            ),
            system_prompt=(
                "You are a news analyst tracking recent market events. Use web_search with "
                "topic='news' (and the 'days' filter when recency matters), then read the key "
                "articles. Report events chronologically with dates." + _COMMON_RULES
            ),
            tools=[web_search_tool, fetch_webpage_tool],
        ),
        WorkerSpec(
            name="data_gatherer",
            description=(
                "Quantitative data gatherer: finds hard numbers such as market size, growth "
                "rates (CAGR), revenues, market share, prices and financial metrics."
            ),
            system_prompt=(
                "You are a quantitative market data analyst. Find concrete figures (with units, "
                "currency, period and region). Use topic='finance' for company financials. "
                "Present figures in a compact table-like list." + _COMMON_RULES
            ),
            tools=[web_search_tool, fetch_webpage_tool],
        ),
        WorkerSpec(
            name="page_analyst",
            description=(
                "Reads specific URLs given in the task (no searching) and extracts the "
                "requested information from them."
            ),
            system_prompt=(
                "You read the specific web pages listed in the task with fetch_webpage and "
                "extract exactly the requested information." + _COMMON_RULES
            ),
            tools=[fetch_webpage_tool],
        ),
    ]
}


def describe_workers() -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in WORKERS.values())




def _task_prompt(state: WorkerState) -> str:
    parts = [
        f"Overall user question (context): {state['user_query']}",
        f"Your assigned task: {state['task']['instruction']}",
    ]
    graph_ctx: GraphContext | None = state.get("graph_context")
    if graph_ctx and graph_ctx.get("summary"):
        parts.append(f"Known background from the knowledge graph:\n{graph_ctx['summary']}")
    return "\n\n".join(parts)


def _content_to_text(content) -> str:
    # gemini czasem zwraca listę bloków zamiast stringa
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b if isinstance(b, str) else b.get("text", "")
            for b in content
            if isinstance(b, str) or b.get("type") == "text"
        )
    return str(content)


def _collect_sources(tool_name: str, output: str, sources: list[str]) -> None:
    try:
        data = json.loads(output)
    except (TypeError, ValueError):
        return
    if tool_name == "web_search" and isinstance(data, list):
        sources.extend(r["url"] for r in data if isinstance(r, dict) and r.get("url"))
    elif tool_name == "fetch_webpage" and isinstance(data, dict) and data.get("url"):
        sources.append(data["url"])


def run_tool_loop(
    llm: BaseChatModel,
    spec: WorkerSpec,
    messages: list[BaseMessage],
    max_steps: int = MAX_TOOL_STEPS,
) -> tuple[str, list[str]]:
    tools_by_name = {t.name: t for t in spec.tools}
    bound = llm.bind_tools(spec.tools) if spec.tools else llm
    sources: list[str] = []

    for _ in range(max_steps):
        ai: AIMessage = bound.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return _content_to_text(ai.content), list(dict.fromkeys(sources))
        for call in ai.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                output = json.dumps({"error": f"Unknown tool {call['name']}"})
            else:
                output = str(tool.invoke(call["args"]))
                _collect_sources(call["name"], output, sources)
            messages.append(
                ToolMessage(content=output[:MAX_TOOL_OUTPUT_CHARS], tool_call_id=call["id"], name=call["name"])
            )

    # skończył się limit kroków - wymuszamy raport z tego co jest
    messages.append(
        HumanMessage(content="Tool budget exhausted. Write your final report now using only the data gathered so far.")
    )
    final = llm.invoke(messages)
    return _content_to_text(final.content), list(dict.fromkeys(sources))


def run_worker(spec: WorkerSpec, state: WorkerState, llm: BaseChatModel | None = None) -> dict:
    task = state["task"]
    llm = llm or get_llm(spec.name, fallback="worker")
    messages: list[BaseMessage] = [
        SystemMessage(content=spec.system_prompt),
        HumanMessage(content=_task_prompt(state)),
    ]
    try:
        summary, sources = run_tool_loop(llm, spec, messages)
        finding: Finding = {
            "task_id": task["id"],
            "worker": spec.name,
            "instruction": task["instruction"],
            "summary": summary.strip() or "(empty report)",
            "sources": sources,
            "status": "done",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - jeden padnięty worker nie może wywalić całej tury
        finding = {
            "task_id": task["id"],
            "worker": spec.name,
            "instruction": task["instruction"],
            "summary": "",
            "sources": [],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"findings": [finding]}


def make_worker_node(name: str, llm: BaseChatModel | None = None) -> Callable[[WorkerState], dict]:
    spec = WORKERS[name]

    def node(state: WorkerState) -> dict:
        return run_worker(spec, state, llm=llm)

    node.__name__ = f"{name}_node"
    return node
