"""Spina agentów z modułem graph_rag: retriever (graf + dokumenty) i zapis wiedzy do grafu."""
import os
from pathlib import Path
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableLambda

from src.graph_rag.compression import DocumentIndex, make_document_search
from src.graph_rag.database import (
    DEMO_ENTITIES,
    DEMO_RELATIONS,
    KnowledgeGraph,
    context_from_rows,
    make_graph_search,
    normalize_name,
)
from src.graph_rag.extractor import Extraction, ExtractedEntity, ExtractedRelation, extract_and_store

from .retrieval import make_hybrid_retriever
from .state import Finding

MIN_REPORT_CHARS = 80


class MemoryGraph:
    """Graf w pamięci dla trybu demo; ten sam interfejs co KnowledgeGraph."""

    def __init__(self) -> None:
        self.entities: dict[str, dict] = {}
        self.relations: list[dict] = []
        self.add_knowledge(DEMO_ENTITIES, DEMO_RELATIONS, source="demo")

    def setup_schema(self) -> None:
        pass

    def close(self) -> None:
        pass

    def ping(self) -> str:
        return "pamięć RAM (demo)"

    def stats(self) -> dict:
        return {"entities": len(self.entities), "relations": len(self.relations)}

    @staticmethod
    def _trip(r):
        return (normalize_name(r["source"]), r["type"], normalize_name(r["target"]))

    def add_knowledge(self, entities, relations, source=None):
        entities, relations = list(entities), list(relations)
        for e in entities:
            key = normalize_name(e["name"])
            props = dict(e.get("properties") or {})
            aliases = list(props.pop("aliases", []) or [])
            cur = self.entities.setdefault(key, {"name": e["name"], "type": e.get("type", "Unknown"), "aliases": []})
            cur["aliases"] = sorted(set(cur["aliases"]) | set(aliases))
            cur.update({k: v for k, v in props.items() if isinstance(v, (str, int, float))})
        known = {self._trip(x) for x in self.relations}
        for r in relations:
            if self._trip(r) not in known:
                known.add(self._trip(r))
                self.relations.append(dict(r))
        return len(entities), len(relations)

    def search(self, question: str, **_):
        q = question.lower()
        rows = []
        for ent in self.entities.values():
            names = [ent["name"], *ent["aliases"]]
            if not any(n.lower() in q for n in names):
                continue
            edges = []
            for r in self.relations:
                for here, other, outgoing in ((r["source"], r["target"], True), (r["target"], r["source"], False)):
                    if normalize_name(here) == normalize_name(ent["name"]):
                        o = self.entities.get(normalize_name(other), {"name": other, "type": "Unknown"})
                        edges.append({"type": r["type"], "outgoing": outgoing,
                                      "props": r.get("properties", {}), "other": o})
            rows.append({"seed": ent, "score": 1.0, "edges": edges})
        return context_from_rows(question, rows)


class DemoExtractorLLM:
    """Udaje ekstrakcję z raportu agenta demo (cytaty muszą pasować do tekstu demo)."""

    def with_structured_output(self, schema):
        def run(messages):
            doc = str(messages[-1].content)
            m = re.search(r"for: ([^\n]+)", doc)
            if not m or "Trzech największych graczy" not in doc:
                return Extraction()
            market = m.group(1).strip(" ?.")[:60]
            return Extraction(
                entities=[ExtractedEntity(name="Demo Corp", type="Company"),
                          ExtractedEntity(name=market, type="Market")],
                relations=[ExtractedRelation(
                    source="Demo Corp", type="OPERATES_IN", target=market,
                    evidence="Trzech największych graczy ma łącznie 54% udziału")],
            )

        return RunnableLambda(run)


@dataclass
class Knowledge:
    kg: Any = None
    index: Optional[DocumentIndex] = None
    retriever: Optional[Callable] = None
    writer: Optional[Callable[[list[Finding], str], str]] = None
    status: str = ""
    demo: bool = False
    files: list[str] = field(default_factory=list)

    def add_document(self, path) -> int:
        n = self.index.add_file(path)
        self.files.append(Path(path).name)
        return n


def neo4j_configured() -> bool:
    return bool(os.getenv("NEO4J_PASSWORD"))


def make_writer(kg, llm=None):
    def write(findings: list[Finding], query: str) -> str:
        done = [f for f in findings if f["status"] == "done" and len(f["summary"]) >= MIN_REPORT_CHARS]
        ents = rels = 0
        for f in done:
            source = f["sources"][0] if f["sources"] else f"swarm:{f['worker']}"
            res = extract_and_store(f["summary"], source=source, kg=kg, llm=llm)
            if res.stored:
                ents, rels = ents + res.stored[0], rels + res.stored[1]
        return f"Zapisano w grafie: {ents} encji, {rels} relacji (z {len(done)} raportów)"

    return write


def build_knowledge(demo: bool = False) -> Knowledge:
    index = DocumentIndex(embedder=None) if demo else DocumentIndex()
    if demo:
        kg, status, llm = MemoryGraph(), "demo: graf w pamięci RAM", DemoExtractorLLM()
    elif neo4j_configured():
        kg, llm = KnowledgeGraph(), None
        try:
            status = f"Neo4j: połączono ({kg.ping()})"
            kg.setup_schema()
        except Exception as exc:  # noqa: BLE001 - baza może być uśpiona, UI i tak ma działać
            status = f"Neo4j: błąd połączenia ({type(exc).__name__})"
    else:
        kg, llm, status = None, None, "Neo4j: nie skonfigurowano (brak NEO4J_PASSWORD w .env)"

    retriever = make_hybrid_retriever(
        graph_search=make_graph_search(kg) if kg else None,
        vector_search=make_document_search(index),
    )
    return Knowledge(kg=kg, index=index, retriever=retriever,
                     writer=make_writer(kg, llm) if kg else None, status=status, demo=demo)
