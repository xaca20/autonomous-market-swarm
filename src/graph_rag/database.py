"""Warstwa bazy grafowej (Neo4j): zapis encji i relacji oraz wyszukiwanie kontekstu.

Model danych:
    (:Entity {key, name, type, aliases, search_text, sources, updated_at, ...właściwości})
    (:Entity)-[:TYP_RELACJI {sources, updated_at, ...właściwości}]->(:Entity)

`key` to znormalizowana nazwa ("Microsoft Corp." i "microsoft" dają ten sam węzeł),
dzięki czemu kolejne dokumenty dopisują się do istniejących encji zamiast tworzyć duplikaty.

Wynik wyszukiwania ma kształt `GraphContext` z src/agents/state.py, więc
`make_graph_search()` można od razu podać do `make_hybrid_retriever(graph_search=...)`.

Szybki test z terminala (baza musi działać, dane w .env):
    python -m src.graph_rag.database ping
    python -m src.graph_rag.database seed
    python -m src.graph_rag.database search "Kto przejął Activision?"
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from dotenv import load_dotenv

from src.agents.state import GraphContext, GraphEntity, GraphRelation

load_dotenv()

FULLTEXT_INDEX = "entity_names"
DEFAULT_RELATION = "RELATED_TO"
SUMMARY_MAX_LINES = 40

# Formy prawne ucinane przy normalizacji nazw (kolejność bez znaczenia, porównujemy całe słowa na końcu nazwy).
_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "llc", "plc",
    "gmbh", "ag", "sa", "se", "nv", "bv", "spa", "srl", "ab", "oy", "as", "kk",
    "sp z o o", "sp z oo", "spzoo", "sp k", "sk", "holding", "holdings", "group", "grupa",
}

# Słowa pomijane przy budowaniu zapytania pełnotekstowego z pytania użytkownika.
_STOPWORDS = {
    # pl
    "kto", "co", "jak", "jaki", "jaka", "jakie", "czy", "gdzie", "kiedy", "ile", "dla", "oraz", "albo",
    "lub", "jest", "sa", "był", "była", "było", "przez", "pod", "nad", "przy", "się", "nie", "tak",
    "ten", "ta", "to", "te", "tym", "tej", "jego", "jej", "ich", "który", "która", "które", "firma",
    "firmy", "spółka", "spółki", "z", "w", "na", "do", "od", "o", "i", "a", "po", "za",
    # en
    "who", "what", "which", "how", "when", "where", "why", "the", "and", "or", "for", "with", "from",
    "about", "into", "did", "does", "has", "have", "had", "was", "were", "are", "is", "its", "their",
    "company", "companies", "of", "in", "on", "to", "by", "an", "a",
}

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


# ---------------------------------------------------------------- helpers (bez bazy)


def normalize_name(name: str) -> str:
    """Klucz encji: małe litery, bez akcentów, interpunkcji i formy prawnej na końcu."""
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("ł", "l").replace("Ł", "L")
    text = text.lower().replace(".", "")  # "S.A." -> "sa", "o.o." -> "oo"
    text = re.sub(r"[^\w\s]", " ", text)
    words = text.split()
    # ucinamy formy prawne od końca, ale nigdy całej nazwy
    changed = True
    while changed and len(words) > 1:
        changed = False
        for n in (4, 3, 2, 1):
            if len(words) > n and " ".join(words[-n:]) in _LEGAL_SUFFIXES:
                words = words[:-n]
                changed = True
                break
    return " ".join(words)


def relation_type(raw: Optional[str]) -> str:
    """Typ relacji jako bezpieczny identyfikator Cypher: ACQUIRED, PARTNERS_WITH itd.

    Typu relacji nie da się przekazać parametrem, więc zostawiamy tylko [A-Z0-9_].
    """
    text = unicodedata.normalize("NFKD", raw or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).replace("ł", "l").replace("Ł", "L")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").upper()
    if not text:
        return DEFAULT_RELATION
    if text[0].isdigit():
        text = "R_" + text
    return text[:60]


def clean_properties(props: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Neo4j przyjmuje tylko proste typy i listy prostych typów; resztę zapisujemy jako JSON."""
    out: dict[str, Any] = {}
    for key, value in (props or {}).items():
        key = re.sub(r"[^A-Za-z0-9_]", "_", str(key)).strip("_")
        if not key or key in _RESERVED_PROPS or value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            out[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (str, int, float, bool)) for v in value):
            if len({type(v) for v in value}) <= 1:
                out[key] = list(value)
            else:
                out[key] = [str(v) for v in value]
        else:
            out[key] = json.dumps(value, ensure_ascii=False, default=str)
    return out


_RESERVED_PROPS = {"key", "name", "type", "aliases", "alias_keys", "search_text", "sources", "updated_at"}


def build_fulltext_query(question: str, max_terms: int = 12) -> str:
    """Zamienia pytanie w zapytanie Lucene: ważne słowa połączone OR, z lekkim dopasowaniem rozmytym."""
    tokens = re.findall(r"[\w][\w.&'-]*", question or "")
    terms: list[str] = []
    seen = set()
    for tok in tokens:
        low = tok.lower().strip(".'-")
        if len(low) < 2 or low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        escaped = _LUCENE_SPECIAL.sub(r"\\\1", low)
        # krótkie słowa (np. "AI", "IBM") tylko dokładnie, dłuższe też z odmianą/literówką
        terms.append(escaped if len(low) < 4 else f"{escaped} OR {escaped}~1")
        if len(terms) >= max_terms:
            break
    return " OR ".join(f"({t})" for t in terms)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _plain(value: Any) -> Any:
    """Typy czasu z Neo4j na tekst, żeby kontekst dało się serializować do JSON/promptu."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if hasattr(value, "iso_format"):
        return value.iso_format()
    return value


def _entity_from_node(node: dict[str, Any]) -> GraphEntity:
    node = _plain(dict(node))
    props = {k: v for k, v in node.items() if k not in {"key", "name", "type", "search_text", "alias_keys"}}
    return {"name": node.get("name", ""), "type": node.get("type", "Unknown"), "properties": props}


def _format_props(props: dict[str, Any]) -> str:
    shown = {k: v for k, v in props.items() if k not in {"sources", "updated_at"}}
    if not shown:
        return ""
    return " {" + ", ".join(f"{k}: {v}" for k, v in shown.items()) + "}"


def context_from_rows(query: str, rows: Iterable[dict[str, Any]]) -> Optional[GraphContext]:
    """Składa GraphContext z wierszy zapytania `search` (seed + lista krawędzi)."""
    entities: dict[str, GraphEntity] = {}
    relations: list[GraphRelation] = []
    seen_rel = set()

    for row in rows:
        seed = row.get("seed")
        if not seed:
            continue
        seed_ent = _entity_from_node(seed)
        entities.setdefault(seed_ent["name"], seed_ent)
        for edge in row.get("edges") or []:
            other = edge.get("other") or {}
            other_ent = _entity_from_node(other)
            if not other_ent["name"]:
                continue
            entities.setdefault(other_ent["name"], other_ent)
            src, dst = (seed_ent["name"], other_ent["name"]) if edge.get("outgoing") else (
                other_ent["name"], seed_ent["name"])
            key = (src, edge.get("type"), dst)
            if key in seen_rel:
                continue
            seen_rel.add(key)
            relations.append({
                "source": src,
                "target": dst,
                "type": edge.get("type", DEFAULT_RELATION),
                "properties": _plain(dict(edge.get("props") or {})),
            })

    if not entities:
        return None

    lines = []
    for r in relations[:SUMMARY_MAX_LINES]:
        s_type = entities.get(r["source"], {}).get("type", "?")
        t_type = entities.get(r["target"], {}).get("type", "?")
        lines.append(f"{r['source']} ({s_type}) -[{r['type']}{_format_props(r['properties'])}]-> "
                     f"{r['target']} ({t_type})")
    if not lines:
        lines = [f"{e['name']} ({e['type']})" for e in entities.values()]
    if len(relations) > SUMMARY_MAX_LINES:
        lines.append(f"... i {len(relations) - SUMMARY_MAX_LINES} innych relacji")

    return {
        "query": query,
        "entities": list(entities.values()),
        "relations": relations,
        "summary": "Fakty z bazy wiedzy (graf):\n" + "\n".join(lines),
        "source": "neo4j",
        "retrieved_at": _now(),
    }


# ---------------------------------------------------------------- Cypher

_SCHEMA = [
    "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
    f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (e:Entity) ON EACH [e.search_text]",
]

# scalanie list bez duplikatów bez APOC
_UNION = "reduce(acc = [], x IN coalesce({old}, []) + coalesce({new}, []) | CASE WHEN x IN acc THEN acc ELSE acc + x END)"

def _resolve(var: str, key_expr: str, out: str, carry: str) -> str:
    """Cypher: klucz istniejącej encji, której klucz albo alias pasuje (np. "MSFT" -> "microsoft").

    Dokładne trafienie w klucz ma pierwszeństwo przed aliasem; brak trafienia zostawia klucz bez zmian.
    """
    return (
        f"OPTIONAL MATCH ({var}:Entity) WHERE {var}.key = {key_expr} OR {key_expr} IN {var}.alias_keys\n"
        f"WITH {carry}, {var} ORDER BY CASE WHEN {var}.key = {key_expr} THEN 0 ELSE 1 END\n"
        f"WITH {carry}, coalesce(head(collect({var}.key)), {key_expr}) AS {out}\n"
    )


_UPSERT_ENTITIES = (
    "UNWIND $rows AS row\n"
    + _resolve("x", "row.key", "k", "row")
    + f"""MERGE (e:Entity {{key: k}})
ON CREATE SET e.name = row.name, e.type = row.type
SET e += row.props,
    e.type = CASE WHEN row.type <> 'Unknown' OR e.type IS NULL OR e.type = 'Unknown' THEN row.type ELSE e.type END,
    e.aliases = {_UNION.format(old="e.aliases",
                               new="row.aliases + CASE WHEN e.name <> row.name THEN [row.name] ELSE [] END")},
    e.alias_keys = {_UNION.format(old="e.alias_keys", new="row.alias_keys + [row.key]")},
    e.sources = {_UNION.format(old="e.sources", new="row.sources")},
    e.updated_at = row.now
SET e.search_text = reduce(s = e.name, a IN e.aliases | s + ' ' + a)
RETURN count(e) AS n
"""
)

# __REL_TYPE__ podmieniamy po sanitacji w relation_type(); reszta idzie parametrami
_UPSERT_RELATIONS = (
    "UNWIND $rows AS row\n"
    + _resolve("sx", "row.source_key", "skey", "row")
    + _resolve("tx", "row.target_key", "tkey", "row, skey")
    + f"""WITH row, skey, tkey WHERE skey <> tkey
MERGE (a:Entity {{key: skey}})
  ON CREATE SET a.name = row.source, a.type = 'Unknown', a.aliases = [], a.alias_keys = [skey],
                a.search_text = row.source
MERGE (b:Entity {{key: tkey}})
  ON CREATE SET b.name = row.target, b.type = 'Unknown', b.aliases = [], b.alias_keys = [tkey],
                b.search_text = row.target
MERGE (a)-[r:__REL_TYPE__]->(b)
SET r += row.props,
    r.sources = {_UNION.format(old="r.sources", new="row.sources")},
    r.updated_at = row.now
RETURN count(r) AS n
"""
)

_SEARCH = f"""
CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX}', $q) YIELD node, score
WHERE score >= $min_score
WITH node, score ORDER BY score DESC LIMIT $max_seeds
OPTIONAL MATCH (node)-[r]-(other:Entity)
WITH node, score, r, other
ORDER BY coalesce(r.updated_at, '') DESC
WITH node, score, collect(CASE WHEN r IS NULL THEN null ELSE {{
    type: type(r), outgoing: startNode(r) = node, props: properties(r), other: properties(other)
}} END)[..$per_seed] AS edges
RETURN properties(node) AS seed, score, edges
ORDER BY score DESC
"""


# ---------------------------------------------------------------- klient bazy


def _tls_options(uri: str) -> tuple[str, dict[str, Any]]:
    """Dla neo4j+s:// (Aura) weryfikujemy certyfikat paczką certifi zamiast magazynu systemu.

    Python na Windowsie nie zawsze ma w magazynie główny certyfikat, którym podpisana jest
    Aura (błąd "self-signed certificate in certificate chain" / "Unable to retrieve routing
    information"). Szyfrowanie i weryfikacja zostają włączone, zmienia się tylko lista zaufanych CA.
    Sterownik przyjmuje własne CA tylko przy schemacie bez "+s", stąd przepisanie adresu.
    """
    scheme, sep, rest = uri.partition("://")
    if not sep or not scheme.endswith("+s"):
        return uri, {}
    import certifi
    from neo4j import TrustCustomCAs

    return f"{scheme[:-2]}://{rest}", {"encrypted": True, "trusted_certificates": TrustCustomCAs(certifi.where())}


class KnowledgeGraph:
    """Cienka warstwa nad sterownikiem Neo4j. Połączenie otwierane leniwie przy pierwszym zapytaniu."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
        driver: Any = None,
    ):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        # Aura podaje NEO4J_USERNAME, część poradników NEO4J_USER; obsługujemy obie
        self.user = user or os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "neo4j"
        self._password = password if password is not None else os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE") or None
        self._driver = driver  # można wstrzyknąć atrapę w testach

    # -- połączenie

    @property
    def driver(self):
        if self._driver is None:
            if not self._password:
                raise RuntimeError("NEO4J_PASSWORD not set (check .env)")
            from neo4j import GraphDatabase

            uri, options = _tls_options(self.uri)
            # Aura (Cypher 25) oznacza db.index.fulltext.queryNodes jako przestarzałe na rzecz SEARCH,
            # ale lokalne Neo4j 5.x zna tylko procedurę, więc ją zostawiamy i wyciszamy ostrzeżenie.
            options["notifications_disabled_classifications"] = ["DEPRECATION"]
            self._driver = GraphDatabase.driver(uri, auth=(self.user, self._password), **options)
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> "KnowledgeGraph":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run(self, query: str, read: bool = False, **params) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"routing_": "r" if read else "w"}
        if self.database:
            kwargs["database_"] = self.database
        result = self.driver.execute_query(query, params, **kwargs)
        return [record.data() for record in result.records]

    def ping(self) -> str:
        self.driver.verify_connectivity()
        row = self._run("CALL dbms.components() YIELD name, versions RETURN name, versions[0] AS version",
                        read=True)
        return f"{row[0]['name']} {row[0]['version']}" if row else "ok"

    # -- schemat

    def setup_schema(self) -> None:
        """Idempotentne: można wołać przy każdym starcie."""
        for statement in _SCHEMA:
            self._run(statement)

    # -- zapis

    def upsert_entities(self, entities: Iterable[GraphEntity], sources: Iterable[str] = ()) -> int:
        sources = [s for s in sources if s]
        now = _now()
        rows = []
        for ent in entities:
            name = (ent.get("name") or "").strip()
            key = normalize_name(name)
            if not key:
                continue
            props = dict(ent.get("properties") or {})
            aliases = props.pop("aliases", []) or []
            if isinstance(aliases, str):
                aliases = [aliases]
            aliases = sorted({a.strip() for a in aliases if a and a.strip() and a.strip() != name})
            rows.append({
                "key": key,
                "name": name,
                "type": (ent.get("type") or "Unknown").strip() or "Unknown",
                "aliases": aliases,
                "alias_keys": sorted({k for k in map(normalize_name, aliases) if k and k != key}),
                "props": clean_properties(props),
                "sources": sources,
                "now": now,
            })
        if not rows:
            return 0
        # W jednym zapytaniu Cypher najpierw dopasowuje wszystko, potem zapisuje, więc aliasy
        # między encjami z tej samej paczki ("MSFT" obok "Microsoft") rozwiązujemy już tutaj.
        alias_owner = {a: r["key"] for r in rows for a in r["alias_keys"]}
        for r in rows:
            r["key"] = alias_owner.get(r["key"], r["key"])
        result = self._run(_UPSERT_ENTITIES, rows=rows)
        return result[0]["n"] if result else len(rows)

    def upsert_relations(self, relations: Iterable[GraphRelation], sources: Iterable[str] = ()) -> int:
        sources = [s for s in sources if s]
        now = _now()
        by_type: dict[str, list[dict[str, Any]]] = {}
        for rel in relations:
            src, dst = (rel.get("source") or "").strip(), (rel.get("target") or "").strip()
            src_key, dst_key = normalize_name(src), normalize_name(dst)
            if not src_key or not dst_key or src_key == dst_key:
                continue
            by_type.setdefault(relation_type(rel.get("type")), []).append({
                "source": src, "target": dst, "source_key": src_key, "target_key": dst_key,
                "props": clean_properties(rel.get("properties")), "sources": sources, "now": now,
            })
        written = 0
        for rel_type, rows in by_type.items():
            result = self._run(_UPSERT_RELATIONS.replace("__REL_TYPE__", rel_type), rows=rows)
            written += result[0]["n"] if result else len(rows)
        return written

    def add_knowledge(
        self,
        entities: Iterable[GraphEntity],
        relations: Iterable[GraphRelation],
        source: Optional[str] = None,
    ) -> tuple[int, int]:
        """Zapis wyniku ekstrakcji: najpierw encje (z typami), potem relacje między nimi."""
        sources = [source] if source else []
        return self.upsert_entities(entities, sources), self.upsert_relations(relations, sources)

    # -- odczyt

    def search(
        self,
        question: str,
        max_seeds: int = 5,
        per_seed: int = 15,
        min_score: float = 0.2,
    ) -> Optional[GraphContext]:
        """Encje pasujące do pytania plus ich bezpośrednie sąsiedztwo (1 krok w grafie).

        min_score to próg trafności Lucene; do dostrojenia po testach na prawdziwych danych.
        """
        q = build_fulltext_query(question)
        if not q:
            return None
        rows = self._run(_SEARCH, read=True, q=q, max_seeds=max_seeds, per_seed=per_seed, min_score=min_score)
        return context_from_rows(question, rows)

    def stats(self) -> dict[str, int]:
        row = self._run(
            "MATCH (e:Entity) WITH count(e) AS entities "
            "OPTIONAL MATCH (:Entity)-[r]->(:Entity) RETURN entities, count(r) AS relations",
            read=True,
        )
        return row[0] if row else {"entities": 0, "relations": 0}

    def clear(self) -> None:
        """Usuwa WSZYSTKIE encje i relacje. Tylko do testów i demo."""
        self._run("MATCH (e:Entity) DETACH DELETE e")


def make_graph_search(kg: Optional[KnowledgeGraph] = None, **search_kwargs) -> Callable[[str], Optional[GraphContext]]:
    """Funkcja pod `make_hybrid_retriever(graph_search=...)` z src/agents/retrieval.py."""
    kg = kg or KnowledgeGraph()

    def graph_search(query: str) -> Optional[GraphContext]:
        return kg.search(query, **search_kwargs)

    return graph_search


# ---------------------------------------------------------------- dane demo i CLI

DEMO_ENTITIES: list[GraphEntity] = [
    {"name": "Microsoft", "type": "Company", "properties": {"aliases": ["Microsoft Corporation", "MSFT"],
                                                           "country": "USA"}},
    {"name": "Activision Blizzard", "type": "Company", "properties": {"aliases": ["Activision"]}},
    {"name": "OpenAI", "type": "Company", "properties": {"country": "USA"}},
    {"name": "Nvidia", "type": "Company", "properties": {"aliases": ["NVIDIA Corporation"]}},
    {"name": "Satya Nadella", "type": "Person"},
]

DEMO_RELATIONS: list[GraphRelation] = [
    {"source": "Microsoft", "target": "Activision Blizzard", "type": "ACQUIRED",
     "properties": {"year": 2023, "value_usd_bn": 68.7}},
    {"source": "Microsoft", "target": "OpenAI", "type": "INVESTED_IN", "properties": {"year": 2023}},
    {"source": "OpenAI", "target": "Nvidia", "type": "CUSTOMER_OF"},
    {"source": "Satya Nadella", "target": "Microsoft", "type": "CEO_OF"},
]


def _cli(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.graph_rag.database")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping", help="sprawdź połączenie i utwórz schemat")
    sub.add_parser("seed", help="wgraj kilka przykładowych encji i relacji")
    sub.add_parser("stats", help="liczba encji i relacji")
    s = sub.add_parser("search", help="pokaż kontekst dla pytania")
    s.add_argument("question")
    args = parser.parse_args(argv)

    with KnowledgeGraph() as kg:
        if args.cmd == "ping":
            print("Połączono:", kg.ping())
            kg.setup_schema()
            print("Schemat gotowy (constraint, indeksy).")
        elif args.cmd == "seed":
            kg.setup_schema()
            ents, rels = kg.add_knowledge(DEMO_ENTITIES, DEMO_RELATIONS, source="demo")
            print(f"Zapisano {ents} encji i {rels} relacji. W bazie: {kg.stats()}")
        elif args.cmd == "stats":
            print(kg.stats())
        elif args.cmd == "search":
            ctx = kg.search(args.question)
            print(ctx["summary"] if ctx else "Brak pasujących encji.")
    return 0


if __name__ == "__main__":
    import sys

    from neo4j.exceptions import AuthError, ServiceUnavailable

    try:
        raise SystemExit(_cli(sys.argv[1:]))
    except RuntimeError as exc:
        sys.exit(f"Błąd konfiguracji: {exc}")
    except ServiceUnavailable:
        sys.exit("Nie można połączyć się z Neo4j. Czy baza jest uruchomiona (Start w Neo4j Desktop) "
                 "i czy NEO4J_URI w .env jest poprawny?")
    except AuthError:
        sys.exit("Neo4j odrzucił login lub hasło (NEO4J_USERNAME / NEO4J_PASSWORD w .env).")
