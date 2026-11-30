from typing import Callable, Optional

from langchain_core.messages import BaseMessage

from .memory import shorten
from .state import GraphContext

# Szukajka zwracająca (część) GraphContext dla zapytania.
Search = Callable[[str], Optional[GraphContext]]

SUMMARY_LIMIT = 3000


def merge_contexts(*contexts: Optional[GraphContext]) -> Optional[GraphContext]:
    parts = [c for c in contexts if c]
    if not parts:
        return None

    entities, seen_e = [], set()
    relations, seen_r = [], set()
    summaries = []
    for c in parts:
        for e in c.get("entities", []):
            if e.get("name") not in seen_e:
                seen_e.add(e.get("name"))
                entities.append(e)
        for r in c.get("relations", []):
            key = (r.get("source"), r.get("type"), r.get("target"))
            if key not in seen_r:
                seen_r.add(key)
                relations.append(r)
        if c.get("summary"):
            summaries.append(c["summary"])

    merged: GraphContext = {
        "query": parts[0].get("query", ""),
        "entities": entities,
        "relations": relations,
        "summary": shorten("\n\n".join(summaries), SUMMARY_LIMIT),
        "source": "+".join(c.get("source", "?") for c in parts),
    }
    return merged


def make_hybrid_retriever(
    graph_search: Optional[Search] = None,
    vector_search: Optional[Search] = None,
):
    """Składa retriever pod build_graph(graph_retriever=...).

    INTEGRATION POINT: graph_search ma wołać bazę grafową z src/graph_rag
    (zapytanie -> encje, relacje, streszczenie), a vector_search ewentualny
    indeks wektorowy / pełnotekstowy. Brak obu zwraca None i graf działa
    tak jak teraz, tylko na wynikach z sieci.
    """
    searches = [s for s in (graph_search, vector_search) if s]
    if not searches:
        return None

    def retrieve(query: str, history: list[BaseMessage]) -> Optional[GraphContext]:
        results = []
        for search in searches:
            try:
                results.append(search(query))
            except Exception:  # noqa: BLE001 - jedno źródło nie może zablokować drugiego
                continue
        return merge_contexts(*results)

    return retrieve
