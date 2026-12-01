from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from langchain_core.messages import AnyMessage, BaseMessage, trim_messages
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

TaskStatus = Literal["pending", "in_progress", "done", "failed"]


class SubTask(TypedDict):
    id: str
    worker: str  # klucz z researchers.WORKERS
    instruction: str
    status: TaskStatus


class Finding(TypedDict):
    task_id: str
    worker: str
    instruction: str
    summary: str
    sources: list[str]
    status: TaskStatus
    error: Optional[str]


class GraphEntity(TypedDict, total=False):
    name: str
    type: str
    properties: dict[str, Any]


class GraphRelation(TypedDict, total=False):
    source: str
    target: str
    type: str
    properties: dict[str, Any]


class GraphContext(TypedDict, total=False):
    # TODO: wypełniane przez retriever z graph_rag, na razie tylko kształt danych
    query: str
    entities: list[GraphEntity]
    relations: list[GraphRelation]
    summary: str
    source: str
    retrieved_at: str


CLEAR = "__clear__"


def merge_findings(left: list[Finding] | None, right: list[Finding] | str | None) -> list[Finding]:
    # stan jest checkpointowany między turami, więc na starcie tury czyścimy wyniki
    if right == CLEAR:
        return []
    return list(left or []) + list(right or [])


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    graph_context: Optional[GraphContext]
    plan: list[SubTask]
    findings: Annotated[list[Finding], merge_findings]
    iteration: int
    supervisor_notes: str
    final_answer: str
    stored_facts: str


class WorkerState(TypedDict):
    task: SubTask
    user_query: str
    graph_context: Optional[GraphContext]


def initial_state(user_query: str) -> AgentState:
    from langchain_core.messages import HumanMessage

    return {"messages": [HumanMessage(content=user_query)]}


def recent_history(messages: list[BaseMessage], max_messages: int = 12) -> list[BaseMessage]:
    return trim_messages(
        messages,
        strategy="last",
        token_counter=len,  # liczy wiadomości, nie tokeny
        max_tokens=max_messages,
        start_on="human",
        include_system=False,
    )
