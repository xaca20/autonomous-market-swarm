# Architektura: warstwa agentów i UI

## Jak to działa

Użytkownik zadaje pytanie w czacie (Streamlit). Graf LangGraph przetwarza je w jednej turze:

1. `start_turn` wyciąga pytanie i czyści dane robocze poprzedniej tury (historia czatu zostaje).
2. `retrieve_graph_context` pobiera kontekst z bazy grafowej. Na razie pusty, patrz "Punkty integracji".
3. `supervisor` dzieli pytanie na podzadania i rozdaje je agentom. Po każdej rundzie ocenia wyniki i zleca kolejną rundę albo kończy (maks. 3 rundy).
4. Agenci wykonawczy pracują równolegle (`Send`), każdy w pętli tool-calling: wyszukiwanie w sieci i czytanie stron.
5. `synthesizer` składa odpowiedź ze źródłami.

```mermaid
flowchart TD
    U([Pytanie użytkownika]) --> S0[start_turn]
    S0 --> R[retrieve_graph_context<br/>punkt integracji z graph_rag]
    R --> SUP{supervisor<br/>podział zadań}
    SUP -- delegate --> W1[web_researcher]
    SUP -- delegate --> W2[news_gatherer]
    SUP -- delegate --> W3[data_gatherer]
    SUP -- delegate --> W4[page_analyst]
    W1 --> SUP
    W2 --> SUP
    W3 --> SUP
    W4 --> SUP
    SUP -- finish --> SYN[synthesizer]
    SYN --> A([Odpowiedź ze źródłami])
    W1 -.-> T[(web_search, fetch_webpage)]
    W2 -.-> T
    W3 -.-> T
    W4 -.-> T
```

## Pliki

| Plik | Rola |
|---|---|
| `src/agents/state.py` | stan grafu: historia czatu, plan, wyniki agentów, pole `graph_context` |
| `src/agents/graph.py` | graf, Supervisor, logika przejść, synteza |
| `src/agents/researchers.py` | rejestr agentów wykonawczych i ich pętla narzędzi |
| `src/agents/tools.py` | wyszukiwanie (Tavily / Google CSE) i pobieranie HTML |
| `src/agents/memory.py` | streszczanie długiej historii czatu |
| `src/agents/retrieval.py` | składanie kontekstu z kilku źródeł (graf + wektory) |
| `src/agents/demo.py` | sztuczne modele i wyszukiwarka do pracy bez kluczy |
| `src/ui/app.py` | czat Streamlit z podglądem planu i wyników agentów |

## Pamięć i kontekst

* Pamięć rozmowy to checkpointer LangGraph (`MemorySaver`) i `thread_id`. Po restarcie aplikacji znika; na produkcję wystarczy podmienić na `SqliteSaver` lub `PostgresSaver`.
* Do promptów trafia ostatnie 6 wiadomości. Gdy rozmowa jest dłuższa niż 12 wiadomości lub 8000 znaków, starsza część jest streszczana (LLM, a przy błędzie wersja ekstrakcyjna).
* Supervisor widzi wyniki agentów skrócone do 1500 znaków każdy, synthesizer pełne.

## Punkty integracji z graph_rag

* `graph.build_graph(graph_retriever=...)`: funkcja `(zapytanie, historia) -> GraphContext | None`.
* `retrieval.make_hybrid_retriever(graph_search, vector_search)` składa taką funkcję z dwóch źródeł i scala wyniki (encje, relacje, streszczenie). Wystarczy podać funkcje, które zwracają `GraphContext`.
* `GraphContext` (w `state.py`) ma encje, relacje, streszczenie i źródło. Kontekst trafia do promptów Supervisora, agentów i syntezy.
* Zapis nowej wiedzy do grafu (ekstrakcja z wyników agentów) nie jest jeszcze zrobiony. Naturalne miejsce to nowy węzeł po `synthesizer`.

## Uruchomienie

```
.venv\Scripts\Activate.ps1
streamlit run src/ui/app.py
```
Bez `GEMINI_API_KEY` aplikacja startuje w trybie demo (sztuczne dane). Tryb można przełączyć w panelu bocznym. W terminalu: `python -m src.agents.demo "pytanie"`.

## Ryzyka

| Ryzyko | Skutek | Co z tym robimy |
|---|---|---|
| Halucynacje modelu | błędne liczby w odpowiedzi | źródło przy każdym fakcie, prompt zakazuje zgadywania, synteza zaznacza braki |
| Niewiarygodne lub sprzeczne źródła | zła analiza | Supervisor ma doprosić o brakujące dane; brak jeszcze oceny wiarygodności domen |
| Prompt injection ze stron WWW | agent wykonuje cudze polecenia | agenci mają tylko narzędzia do czytania; do zrobienia: filtrowanie treści stron |
| SSRF przy pobieraniu stron | dostęp do sieci lokalnej | blokada adresów prywatnych w `fetch_page` (nie obejmuje przekierowań) |
| Koszty i limity API | wysoki rachunek, błędy 429 | limit rund (3), limit zadań (4), limit kroków agenta (6), ponowienia z odstępem |
| Czas odpowiedzi | pytanie trwa kilkadziesiąt sekund | agenci działają równolegle, UI pokazuje postęp na żywo |
| Pętle agentów | przepalone tokeny | twarde limity rund i kroków |
| Utrata pamięci po restarcie | rozmowa znika | `MemorySaver` do podmiany na trwały checkpointer |
| Zależność od jednej wyszukiwarki | brak danych przy awarii | wsparcie Tavily i Google CSE, błąd agenta nie zatrzymuje reszty |
| Niezgodność formatu `GraphContext` z graph_rag | poprawki przy łączeniu | struktura ustalona wcześniej, do uzgodnienia z autorem modułu |
| Nie testowano na prawdziwym Gemini i Tavily | niespodzianki przy pierwszym uruchomieniu | testy na modelach zastępczych, pierwszy przebieg po dodaniu kluczy |
