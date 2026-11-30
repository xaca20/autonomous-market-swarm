import os
import sys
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
from src.agents.researchers import WORKERS  # noqa: E402

st.set_page_config(page_title="Market Intelligence Swarm", page_icon="🐝", layout="wide")

STATUS_ICON = {"done": "✅", "failed": "❌", "in_progress": "⏳", "pending": "⏳"}


@st.cache_resource
def get_app(demo_mode: bool):
    # osobny graf (i osobna pamięć) dla każdego trybu
    return demo.build_demo_graph() if demo_mode else build_graph()


def render_trace(trace: dict) -> None:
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


def run_turn(app, question: str, thread_id: str, container) -> tuple[str, dict]:
    trace = {"rounds": [], "findings": []}
    seen_tasks: set[str] = set()
    answer = ""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}

    for chunk in app.stream({"messages": [HumanMessage(content=question)]}, config, stream_mode="updates"):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            if node == "supervisor":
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
    return answer, trace


# --- sidebar ---------------------------------------------------------------

has_gemini = bool(os.getenv("GEMINI_API_KEY"))
has_search = bool(os.getenv("TAVILY_API_KEY") or (os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_ID")))
default_demo = os.getenv("DEMO_MODE") == "1" or not has_gemini

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex[:8]
    st.session_state.turns = []

with st.sidebar:
    st.title("🐝 Market Swarm")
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
    st.caption("graph_context: czeka na integrację z graph_rag")
    with st.expander("Agenci"):
        for w in WORKERS.values():
            st.markdown(f"**{w.name}**: {w.description}")

demo.enable(demo_mode)
app = get_app(demo_mode)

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

if question := st.chat_input("Zadaj pytanie o rynek..."):
    st.session_state.turns.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.status("Rój pracuje...", expanded=True) as status:
                answer, trace = run_turn(app, question, st.session_state.thread_id, status)
                status.update(label="Gotowe", state="complete", expanded=False)
            st.markdown(answer)
            with st.expander("Plan Supervisora i wyniki agentów"):
                render_trace(trace)
            st.session_state.turns.append({"role": "assistant", "content": answer, "trace": trace})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Błąd: {type(exc).__name__}: {exc}")
