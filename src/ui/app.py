import os
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv(ROOT / ".env")

from src.agents import demo  # noqa: E402
from src.agents.graph import build_graph  # noqa: E402
from src.agents.knowledge import build_knowledge  # noqa: E402
from src.agents.researchers import WORKERS  # noqa: E402

st.set_page_config(page_title="Market Intelligence Swarm", page_icon="🐝", layout="wide")

STATUS_ICON = {"done": "✅", "failed": "❌", "in_progress": "⏳", "pending": "⏳"}


@st.cache_resource
def get_runtime(demo_mode: bool):
    # osobny graf, pamięć rozmowy i baza wiedzy dla każdego trybu
    knowledge = build_knowledge(demo=demo_mode)
    if demo_mode:
        return demo.build_demo_graph(knowledge), knowledge
    app = build_graph(graph_retriever=knowledge.retriever, knowledge_writer=knowledge.writer)
    return app, knowledge


def render_trace(trace: dict) -> None:
    ctx = trace.get("graph_context")
    if ctx:
        with st.expander(f"Kontekst z bazy wiedzy ({ctx.get('source', '?')})"):
            st.text(ctx.get("summary", ""))
    for rnd in trace["rounds"]:
        st.markdown(f"**Runda {rnd['iteration']}.** {rnd['notes'] or ''}")
        for t in rnd["tasks"]:
            st.markdown(f"- `{t['worker']}`: {t['instruction']}")
    if trace["findings"]:
        st.divider()
    for f in trace["findings"]:
        with st.expander(f"{STATUS_ICON.get(f['status'], '')} {f['worker']}: {f['instruction']}"):
            if f["status"] == "failed":
                st.error(f["error"])
            else:
                st.markdown(f["summary"])
                if f["sources"]:
                    st.caption("Źródła: " + " · ".join(f["sources"][:8]))


def run_turn(app, question: str, thread_id: str, container, writeback: bool) -> tuple[str, dict]:
    trace = {"rounds": [], "findings": [], "graph_context": None, "stored": ""}
    seen_tasks: set[str] = set()
    answer = ""
    config = {"configurable": {"thread_id": thread_id, "writeback": writeback}, "recursion_limit": 50}

    for chunk in app.stream({"messages": [HumanMessage(content=question)]}, config, stream_mode="updates"):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            if node == "retrieve_graph_context":
                trace["graph_context"] = update.get("graph_context")
                if trace["graph_context"]:
                    container.write("Znaleziono kontekst w bazie wiedzy")
            elif node == "supervisor":
                new = [t for t in update.get("plan", []) if t["id"] not in seen_tasks]
                seen_tasks.update(t["id"] for t in new)
                trace["rounds"].append(
                    {"iteration": update.get("iteration", len(trace["rounds"]) + 1),
                     "notes": update.get("supervisor_notes", ""), "tasks": new}
                )
                container.write(f"**Supervisor, runda {trace['rounds'][-1]['iteration']}:** "
                                f"{update.get('supervisor_notes', '')}")
                for t in new:
                    container.write(f"→ `{t['worker']}`: {t['instruction']}")
            elif node in WORKERS:
                for f in update.get("findings", []):
                    trace["findings"].append(f)
                    container.write(f"{STATUS_ICON.get(f['status'], '')} `{f['worker']}` skończył zadanie")
            elif node == "synthesizer":
                answer = update.get("final_answer", "")
                container.write("Składam odpowiedź...")
            elif node == "remember" and update.get("stored_facts"):
                trace["stored"] = update["stored_facts"]
                container.write(trace["stored"])
    return answer, trace


# --- sidebar ---------------------------------------------------------------

has_gemini = bool(os.getenv("GEMINI_API_KEY"))
has_search = bool(os.getenv("TAVILY_API_KEY") or (os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_ID")))
default_demo = os.getenv("DEMO_MODE") == "1" or not has_gemini

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex[:8]
    st.session_state.turns = []

with st.sidebar:
    st.title("Market Swarm")
    mode = st.radio("Tryb", ["Demo (offline)", "Live (Gemini)"], index=0 if default_demo else 1)
    demo_mode = mode.startswith("Demo")
    if not demo_mode:
        if not has_gemini:
            st.error("Brak GEMINI_API_KEY w .env")
        if not has_search:
            st.warning("Brak klucza wyszukiwarki (TAVILY_API_KEY), agenci nie znajdą nic w sieci.")
    st.caption(f"Rozmowa: `{st.session_state.thread_id}`")
    if st.button("Nowa rozmowa"):
        st.session_state.thread_id = uuid.uuid4().hex[:8]
        st.session_state.turns = []
        st.rerun()
    st.divider()
    with st.expander("Agenci"):
        for w in WORKERS.values():
            st.markdown(f"**{w.name}**: {w.description}")

demo.enable(demo_mode)
app, knowledge = get_runtime(demo_mode)

with st.sidebar:
    st.subheader("Baza wiedzy")
    st.caption(knowledge.status)
    writeback = st.checkbox("Zapisuj wiedzę do grafu po odpowiedzi", value=knowledge.writer is not None,
                            disabled=knowledge.writer is None)
    uploads = st.file_uploader("Dokumenty (PDF, TXT, MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for up in uploads:
        if up.name in knowledge.files:
            continue
        path = Path(tempfile.mkdtemp()) / up.name
        path.write_bytes(up.getvalue())
        try:
            n = knowledge.add_document(path)
            st.success(f"{up.name}: {n} fragmentów")
        except Exception as exc:  # noqa: BLE001
            st.error(f"{up.name}: {exc}")
    if knowledge.files:
        st.caption("Wczytane: " + ", ".join(knowledge.files))

# --- czat ------------------------------------------------------------------

st.header("Autonomous Market Intelligence Swarm")
if demo_mode:
    st.info("Tryb demo: odpowiedzi i wyniki wyszukiwania są sztuczne, nie są potrzebne żadne klucze.")

for turn in st.session_state.turns:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("trace"):
            with st.expander("Plan Supervisora i wyniki agentów"):
                render_trace(turn["trace"])
            if turn["trace"].get("stored"):
                st.caption(turn["trace"]["stored"])

if question := st.chat_input("Zadaj pytanie o rynek..."):
    st.session_state.turns.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.status("Rój pracuje...", expanded=True) as status:
                answer, trace = run_turn(app, question, st.session_state.thread_id, status, writeback)
                status.update(label="Gotowe", state="complete", expanded=False)
            st.markdown(answer)
            with st.expander("Plan Supervisora i wyniki agentów"):
                render_trace(trace)
            if trace["stored"]:
                st.caption(trace["stored"])
            st.session_state.turns.append({"role": "assistant", "content": answer, "trace": trace})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Błąd: {type(exc).__name__}: {exc}")
