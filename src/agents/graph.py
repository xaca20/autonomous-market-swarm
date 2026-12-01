from __future__ import annotations

import os
import re
import uuid
from typing import Callable, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from .llm import get_llm
from .researchers import WORKERS, _content_to_text, describe_workers, make_worker_node
from .memory import make_summarizer, prepare_history, shorten
from .state import CLEAR, AgentState, Finding, GraphContext, SubTask, WorkerState

MAX_ITERATIONS = int(os.getenv("SUPERVISOR_MAX_ITERATIONS", "3"))
MAX_PARALLEL_TASKS = int(os.getenv("SUPERVISOR_MAX_PARALLEL_TASKS", "4"))
SUPERVISOR_FINDING_CHARS = 1500

GraphRetriever = Callable[[str, list[BaseMessage]], Optional[GraphContext]]



class TaskSpec(BaseModel):
    worker: str = Field(description="Name of the worker agent that should execute the task.")
    instruction: str = Field(
        description="Self-contained, specific research instruction (entities, metrics, region, time range)."
    )


class SupervisorDecision(BaseModel):
    reasoning: str = Field(description="Short justification of the decision.")
    action: Literal["delegate", "finish"] = Field(
        description="'delegate' to dispatch new tasks, 'finish' when the gathered information is sufficient "
        "or no research is needed (e.g. small talk, question answerable from conversation history)."
    )
    tasks: list[TaskSpec] = Field(default_factory=list, description="New tasks to run in parallel (only for 'delegate').")


SUPERVISOR_PROMPT = """You are the Supervisor of an autonomous market intelligence swarm.
Your job is query breakdown and orchestration: decompose the user's question into focused,
non-overlapping research tasks and delegate each to the most suitable worker.

Available workers:
{workers}

Guidelines:
- Round {iteration} of at most {max_iterations}. Dispatch at most {max_tasks} tasks per round.
- In the first round, cover the main dimensions of the question (e.g. market size, competitors, news, pricing).
- In later rounds, only delegate tasks that fill concrete gaps or resolve contradictions in the findings below.
  Never repeat a task that already succeeded.
- Choose 'finish' as soon as the findings are sufficient to answer well, or when no research is needed.
- Write instructions in English, self-contained, naming entities, metrics, regions and time ranges.

Earlier conversation (summary):
{history_summary}

Knowledge-graph context:
{graph_context}

Findings so far:
{findings}
"""

SYNTHESIZER_PROMPT = """You are the lead analyst of a market intelligence team.
Write the final answer to the user's latest message, using the conversation history, the
knowledge-graph context and the research findings below.

- Answer in the same language as the user's latest message.
- Structure: short executive summary, then key insights (bullets), then risks / open questions if relevant.
- Cite sources inline as [n], using the numbers from the numbered source list below. Do not invent facts, numbers or URLs.
- If findings are missing or a worker failed, state what could not be verified.

Earlier conversation (summary):
{history_summary}

Knowledge-graph context:
{graph_context}

Numbered sources:
{sources}

Research findings:
{findings}
"""




def format_findings(findings: list[Finding], limit: int | None = None) -> str:
    if not findings:
        return "(none yet)"
    blocks = []
    for f in findings:
        head = f"### [{f['status']}] {f['worker']} (task {f['task_id']}): {f['instruction']}"
        body = f["summary"] if f["status"] == "done" else f"ERROR: {f.get('error')}"
        if limit:
            body = shorten(body, limit)
        src = "\nSources: " + ", ".join(f["sources"][:10]) if f.get("sources") else ""
        blocks.append(f"{head}\n{body}{src}")
    return "\n\n".join(blocks)


def collect_sources(findings: list[Finding], limit: int = 20) -> list[str]:
    urls: list[str] = []
    for f in findings:
        for u in f.get("sources") or []:
            if u not in urls:
                urls.append(u)
    return urls[:limit]


def sources_footer(answer: str, urls: list[str]) -> str:
    # dopisujemy listę tylko dla numerów, które model faktycznie zacytował
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(urls)})
    if not used:
        return ""
    return "\n\n**Źródła**\n" + "\n".join(f"{n}. {urls[n - 1]}" for n in used)


def format_graph_context(ctx: Optional[GraphContext]) -> str:
    if not ctx:
        return "(not available)"
    if ctx.get("summary"):
        return ctx["summary"]
    ents = ", ".join(e.get("name", "?") for e in ctx.get("entities", [])[:30])
    rels = "; ".join(
        f"{r.get('source')} -[{r.get('type')}]-> {r.get('target')}" for r in ctx.get("relations", [])[:30]
    )
    return f"Entities: {ents or '-'}\nRelations: {rels or '-'}"




def build_graph(
    supervisor_llm: BaseChatModel | None = None,
    worker_llm: BaseChatModel | None = None,
    synthesizer_llm: BaseChatModel | None = None,
    summarizer_llm: BaseChatModel | None = None,
    graph_retriever: GraphRetriever | None = None,
    knowledge_writer: Callable[[list[Finding], str], str] | None = None,
    checkpointer=None,
    max_iterations: int = MAX_ITERATIONS,
    max_parallel_tasks: int = MAX_PARALLEL_TASKS,
):
    # modele można podmienić (np. w testach); checkpointer=False wyłącza pamięć

    summarize = make_summarizer(summarizer_llm)

    def start_turn(state: AgentState) -> dict:
        last_human = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
        return {
            "user_query": _content_to_text(last_human.content) if last_human else "",
            "plan": [],
            "findings": CLEAR,
            "iteration": 0,
            "supervisor_notes": "",
            "final_answer": "",
            "stored_facts": "",
        }

    def retrieve_graph_context(state: AgentState) -> dict:
        # INTEGRATION POINT: tu wchodzi retriever z graph_rag (patrz retrieval.make_hybrid_retriever)
        if graph_retriever is None:
            return {"graph_context": None}
        try:
            return {"graph_context": graph_retriever(state["user_query"], state.get("messages", []))}
        except Exception as exc:  # noqa: BLE001
            return {"graph_context": None, "supervisor_notes": f"graph retrieval failed: {exc}"}

    def supervisor(state: AgentState) -> dict:
        iteration = state.get("iteration", 0) + 1
        plan = list(state.get("plan", []))
        if iteration > max_iterations:
            return {"iteration": iteration, "supervisor_notes": "iteration limit reached"}

        llm = (supervisor_llm or get_llm("supervisor")).with_structured_output(SupervisorDecision)
        summary, history = prepare_history(state.get("messages", []), summarize)
        system = SUPERVISOR_PROMPT.format(
            workers=describe_workers(),
            iteration=iteration,
            max_iterations=max_iterations,
            max_tasks=max_parallel_tasks,
            graph_context=format_graph_context(state.get("graph_context")),
            findings=format_findings(state.get("findings", []), SUPERVISOR_FINDING_CHARS),
            history_summary=summary or "(none)",
        )
        try:
            decision: SupervisorDecision = llm.invoke([SystemMessage(content=system), *history])
        except Exception as exc:  # noqa: BLE001
            # jak planowanie padnie w 1. rundzie, puszczamy całe pytanie do web_researchera
            if iteration == 1:
                decision = SupervisorDecision(
                    reasoning=f"fallback after supervisor error: {exc}",
                    action="delegate",
                    tasks=[TaskSpec(worker="web_researcher", instruction=state["user_query"])],
                )
            else:
                decision = SupervisorDecision(reasoning=f"supervisor error: {exc}", action="finish")

        new_tasks: list[SubTask] = []
        if decision.action == "delegate":
            for spec in decision.tasks[:max_parallel_tasks]:
                worker = spec.worker if spec.worker in WORKERS else "web_researcher"
                new_tasks.append(
                    {"id": f"{iteration}.{len(new_tasks) + 1}-{uuid.uuid4().hex[:6]}",
                     "worker": worker, "instruction": spec.instruction, "status": "in_progress"}
                )
        return {"iteration": iteration, "plan": plan + new_tasks, "supervisor_notes": decision.reasoning}

    def route_from_supervisor(state: AgentState):
        done_ids = {f["task_id"] for f in state.get("findings", [])}
        pending = [t for t in state.get("plan", []) if t["id"] not in done_ids]
        if not pending or state.get("iteration", 0) > max_iterations:
            return "synthesizer"
        return [
            Send(t["worker"], WorkerState(task=t, user_query=state["user_query"],
                                          graph_context=state.get("graph_context")))
            for t in pending
        ]

    def synthesizer(state: AgentState) -> dict:
        summary, history = prepare_history(state.get("messages", []), summarize)
        findings_text = format_findings(state.get("findings", []))
        urls = collect_sources(state.get("findings", []))
        system = SYNTHESIZER_PROMPT.format(
            sources="\n".join(f"{i}. {u}" for i, u in enumerate(urls, 1)) or "(none)",
            graph_context=format_graph_context(state.get("graph_context")),
            findings=findings_text,
            history_summary=summary or "(none)",
        )
        try:
            llm = synthesizer_llm or get_llm("synthesizer", temperature=0.2)
            answer = _content_to_text(llm.invoke([SystemMessage(content=system), *history]).content)
            answer += sources_footer(answer, urls)
        except Exception as exc:  # noqa: BLE001
            # model padł, ale agenci coś zebrali: oddajemy surowe wyniki zamiast tracić turę
            answer = (f"Nie udało się złożyć odpowiedzi (błąd modelu: {type(exc).__name__}). "
                      f"Zebrane wyniki:\n\n{findings_text}")
        status = {f["task_id"]: f["status"] for f in state.get("findings", [])}
        plan = [{**t, "status": status.get(t["id"], t["status"])} for t in state.get("plan", [])]
        return {"final_answer": answer, "plan": plan, "messages": [AIMessage(content=answer, name="supervisor")]}

    def remember(state: AgentState, config: RunnableConfig) -> dict:
        # zapis wiedzy do grafu po odpowiedzi; można wyłączyć przez configurable["writeback"]=False
        if knowledge_writer is None or not config.get("configurable", {}).get("writeback", True):
            return {"stored_facts": ""}
        try:
            return {"stored_facts": knowledge_writer(state.get("findings", []), state["user_query"])}
        except Exception as exc:  # noqa: BLE001 - odpowiedź już jest, błąd zapisu jej nie psuje
            return {"stored_facts": f"Nie zapisano do grafu: {type(exc).__name__}: {exc}"}

    builder = StateGraph(AgentState)
    builder.add_node("start_turn", start_turn)
    builder.add_node("retrieve_graph_context", retrieve_graph_context)
    builder.add_node("supervisor", supervisor)
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("remember", remember)
    for name in WORKERS:
        builder.add_node(name, make_worker_node(name, llm=worker_llm))
        builder.add_edge(name, "supervisor")

    builder.add_edge(START, "start_turn")
    builder.add_edge("start_turn", "retrieve_graph_context")
    builder.add_edge("retrieve_graph_context", "supervisor")
    builder.add_conditional_edges("supervisor", route_from_supervisor, [*WORKERS, "synthesizer"])
    builder.add_edge("synthesizer", "remember")
    builder.add_edge("remember", END)

    if checkpointer is None:
        checkpointer = MemorySaver()
    return builder.compile(checkpointer=None if checkpointer is False else checkpointer)



_app = None


def get_app():
    global _app
    if _app is None:
        _app = build_graph()
    return _app


def ask(question: str, thread_id: str = "default", app=None) -> AgentState:
    app = app or get_app()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    return app.invoke({"messages": [HumanMessage(content=question)]}, config)


if __name__ == "__main__":
    import sys

    from .knowledge import build_knowledge

    q = " ".join(sys.argv[1:]) or "Jak wygląda rynek pojazdów elektrycznych w Polsce w 2026 roku?"
    knowledge = build_knowledge()
    print(knowledge.status, flush=True)
    app = build_graph(graph_retriever=knowledge.retriever, knowledge_writer=knowledge.writer)
    config = {"configurable": {"thread_id": "cli"}, "recursion_limit": 50}
    for chunk in app.stream({"messages": [HumanMessage(content=q)]}, config, stream_mode="updates"):
        for node, update in chunk.items():
            extra = f": {update['supervisor_notes']}" if node == "supervisor" and update else ""
            print(f"[{node}]{extra}", flush=True)
    state = app.get_state(config).values
    print("\n" + state["final_answer"])
    if state.get("stored_facts"):
        print("\n" + state["stored_facts"])
