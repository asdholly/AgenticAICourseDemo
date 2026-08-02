# Stock Picker Agent Orchestration — Project Explanation

Detailed design notes exported from the project planning chat and the implemented codebase. This document describes **architecture**, **orchestration logic**, **agent chain of thought**, **packages**, **CrewAI usage**, **Streamlit UI**, and **research tools**.

---

## 1. Project Goal

Build a **single chat box** Stock Picker experience where:

1. A user asks to analyze a stock ticker (e.g. `Analyze AAPL`).
2. One **Orchestrator (manager) agent** leads the workflow.
3. Two **sub-agents** specialize in:
   - **Fundamental analysis**
   - **Technical analysis**
4. The Orchestrator **synthesizes** both reports into a final Buy / Hold / Avoid style recommendation.
5. All LLMs are accessed through **OpenRouter** (OpenAI-compatible API).

**v1 locked scope**

| Decision | Choice |
|----------|--------|
| UI | Streamlit only (one chat box) |
| User capability | Analyze a **given ticker** |
| Framework | CrewAI (Python agents/tasks; no YAML) |
| LLM gateway | OpenRouter |
| Market data | yfinance |

**Out of scope for v1:** sector screening, portfolio optimization, trading execution, Next.js/FastAPI, fancy charts, long-term memory beyond Streamlit session.

---

## 2. High-Level Architecture

```text
User (browser)
    │
    ▼
Streamlit Chat UI  (app/main.py)
    │
    ▼
run_stock_crew()   (app/agents/crew.py)
    │
    ├─ extract ticker from user message
    ├─ load OpenRouter key/model from .env and/or st.secrets (app/config.py)
    │
    ▼
CrewAI Crew (Process.sequential)
    │
    ├─(1) Fundamental Analyst  + fundamental tools (yfinance)
    ├─(2) Technical Analyst    + technical tools (yfinance)
    └─(3) Orchestrator         synthesizes both task contexts
            │
            ▼
Markdown recommendation + disclaimer → chat reply
```

```mermaid
flowchart TB
    User[User Chat] --> UI[Streamlit app/main.py]
    UI --> Run[run_stock_crew]
    Run --> Parse[extract_ticker]
    Run --> Env[load_openrouter_env .env and/or st.secrets]
    Env --> LLM[CrewAI LLM via OpenRouter]
    Run --> Crew[Crew sequential]
    Crew --> Fund[Fundamental Analyst]
    Crew --> Tech[Technical Analyst]
    Crew --> Orch[Orchestrator Synthesis]
    Fund --> FundTools[Company info ratios financials]
    Tech --> TechTools[Price history indicators]
    FundTools --> YF[yfinance]
    TechTools --> YF
    Fund --> Orch
    Tech --> Orch
    Orch --> UI
```

---

## 3. Design Rationale (Chain of Thought from Planning)

### Why multi-agent instead of one prompt?

Stock picking mixes **two different research styles**:

| Style | Questions | Failure mode if mixed poorly |
|-------|-----------|------------------------------|
| Fundamental | Is the business cheap/expensive? Healthy? Growing? | Invented PE/ROE without data |
| Technical | Is trend/momentum supportive right now? | Invented RSI/SMA without prices |

Separating specialists forces each agent to use **its own tools**, then a manager reconciles disagreements (e.g. strong fundamentals but weak chart → often **Hold**).

### Why CrewAI?

| Option | Fit for this homework |
|--------|------------------------|
| **CrewAI** (chosen) | Clear roles, tasks, context handoff; maps 1:1 to Orchestrator + 2 analysts |
| LangGraph | More control, more boilerplate |
| AutoGen / AG2 | Conversation-heavy; heavier than needed for 2 specialists |

CrewAI was chosen for **role clarity** and homework readability.

### Why Python agents instead of YAML?

CrewAI CLI scaffolds often use `agents.yaml` / `tasks.yaml`. This project defines agents/tasks **in Python** (`Agent(...)`, `Task(...)`) because:

- One small app folder; UI + tools + agents stay co-located
- Easier to attach Python tool functions directly
- Same CrewAI concepts; YAML is optional sugar, not required

### Why Streamlit?

Fastest path to a **single chat box** demo for coursework. No separate frontend/backend for v1.

### Why OpenRouter?

One API key unlocks many models (`openai/...`, `deepseek/...`, etc.). The app uses CrewAI’s `LLM` with:

- `base_url = https://openrouter.ai/api/v1`
- `api_key` from `.env` (local) or Streamlit `st.secrets` (Cloud / secrets.toml)
- model slug such as `openrouter/deepseek/deepseek-v4-flash`

### Why yfinance tools (not “LLM memory of prices”)?

LLMs invent numbers. Tools return **deterministic JSON** from market data so analysts must ground claims. Prompts explicitly say: *never invent numbers/prices*.

---

## 4. Orchestration Logic (Runtime Chain of Thought)

End-to-end thought process when a user types e.g. `Analyze AAPL`:

### Step A — UI intake (`app/main.py`)

1. User submits chat text.
2. Message is stored in Streamlit `session_state`.
3. Spinner: “Analyzing with Orchestrator, Fundamental, and Technical agents…”
4. Call `run_stock_crew(prompt)`.
5. Append disclaimer to the final markdown reply.

### Step B — Pre-crew validation (`app/agents/crew.py`)

1. Reject empty messages.
2. **Extract ticker** with regex heuristics (`extract_ticker`):
   - `Analyze AAPL`, `ticker: MSFT`, `$NVDA`, or a single ticker-like token.
3. Normalize/validate ticker shape (`normalize_ticker`).
4. Clear per-request yfinance caches.
5. `load_openrouter_env(override=True)` so the key comes from `.env` and/or Streamlit secrets.
6. `build_crew()` → `crew.kickoff(inputs={user_message, ticker})`.

### Step C — Specialist research (sequential Crew process)

**Task 1 — Fundamental Analyst**

- Thought: “What is this company worth and how healthy is it?”
- Actions: call tools → read JSON → score bias/confidence → markdown report.
- Constraint: figures only from tools.

**Task 2 — Technical Analyst**

- Thought: “What is the chart saying about trend and timing?”
- Actions: price history + indicators → interpret SMA/RSI/MACD/levels → report.
- Constraint: prices/indicators only from tools.

**Task 3 — Orchestrator synthesis**

- Thought: “Do the two reports agree? What should a chat user hear?”
- Inputs: prior task outputs via CrewAI `context=...`.
- Policy: if analysts disagree, explain conflict; prefer **Hold** unless one side is clearly stronger with higher confidence.
- Output: Buy / Hold / Avoid + summaries + risks + horizon.

### Step D — UI presentation

Render orchestrator markdown + fixed educational disclaimer.

---

## 5. CrewAI Design in Detail

### 5.1 Why no YAML?

CrewAI supports YAML scaffolds (`agents.yaml` / `tasks.yaml`) **or** pure Python. This project uses **pure Python** so roles, tasks, tools, and Streamlit stay in one codebase without a separate config layer.

### 5.2 Agents

#### Orchestrator — `app/agents/orchestrator.py`

| Field | Content |
|-------|---------|
| **Role** | Stock Picker Orchestrator |
| **Goal** | Synthesize fundamental + technical analyses into Buy/Hold/Avoid with rationale and risks |
| **Backstory** | Lead manager; does not invent data; weighs specialists; educational disclaimer |
| **Tools** | None (synthesis only) |
| **Delegation** | `allow_delegation=False` |

#### Fundamental sub-agent — `app/agents/fundamental.py`

| Field | Content |
|-------|---------|
| **Role** | Fundamental Analyst |
| **Goal** | Assess quality/valuation of `{ticker}` using **only** tool data; never invent numbers |
| **Backstory** | Disciplined equity analyst; company info, ratios, financial summaries |
| **Tools** | `get_company_info`, `get_key_ratios`, `get_financial_summary` |
| **Delegation** | `allow_delegation=False` |

#### Technical sub-agent — `app/agents/technical.py`

| Field | Content |
|-------|---------|
| **Role** | Technical Analyst |
| **Goal** | Assess trend/momentum of `{ticker}` using **only** tool data; never invent prices |
| **Backstory** | Price history, SMA/EMA, RSI, MACD, support/resistance; no hype |
| **Tools** | `get_price_history`, `compute_indicators` |
| **Delegation** | `allow_delegation=False` |

### 5.3 Tasks and context handoff

| Order | Task | Agent | Context |
|-------|------|-------|---------|
| 1 | Fundamental analysis of `{ticker}` | Fundamental Analyst | — |
| 2 | Technical analysis of `{ticker}` | Technical Analyst | — |
| 3 | Final synthesis for chat | Orchestrator | Tasks 1 + 2 |

Process: `Process.sequential` (v1). Analysts finish before synthesis; synthesis task receives prior outputs through CrewAI `context`.

Kickoff inputs:

```python
crew.kickoff(inputs={"user_message": message, "ticker": ticker})
```

Placeholders like `{ticker}` / `{user_message}` in goals and task descriptions are filled from these inputs.

### 5.4 Shared “chain of thought” contract

Analysts are steered toward a common mental checklist (also mirrored in Pydantic schemas):

| Field | Meaning |
|-------|---------|
| `bias` | bullish / bearish / neutral |
| `score` | 0.0–1.0 stance strength |
| `confidence` | 0.0–1.0 trust in the call |
| `key_points` | Facts grounded in tools |
| `risks` | What could go wrong |
| `horizon` | short / medium / long |
| `narrative` | Short human-readable paragraph |

Orchestrator adds:

| Field | Meaning |
|-------|---------|
| `recommendation` | Buy / Hold / Avoid |
| `fundamental_summary` | Condensed fund report |
| `technical_summary` | Condensed tech report |
| `combined_rationale` | Why the final call |

Defined in `app/schemas/analysis.py` (design contract; v1 prompts ask for the same fields in markdown).

### 5.5 Disagreement policy (orchestration rule)

If fundamental and technical **disagree**, the Orchestrator should:

1. State the conflict explicitly.
2. Prefer **Hold**, unless one side is clearly stronger with higher confidence.

This is encoded in the synthesis task description in `app/agents/orchestrator.py`.

---

## 6. Research Tools (Data Layer)

Tools are CrewAI `@tool` functions returning **compact JSON strings** (token-efficient, less hallucination surface).

### Fundamental tools — `app/tools/fundamental_tools.py`

| Tool | Purpose |
|------|---------|
| `get_company_info` | Name, sector, industry, market cap, short business summary |
| `get_key_ratios` | PE, PB, ROE, margins, debt/equity, growth, beta, 52w range, etc. |
| `get_financial_summary` | Latest income & cash-flow highlights |

### Technical tools — `app/tools/technical_tools.py`

| Tool | Purpose |
|------|---------|
| `get_price_history` | Period return, last close, last ~10 OHLCV bars |
| `compute_indicators` | SMA20/50/200, RSI14, MACD, support/resistance, trend hint |

### Shared helpers — `app/tools/common.py`

| Helper | Purpose |
|--------|---------|
| `normalize_ticker` | Uppercase + regex validation |
| `extract_ticker` | Parse ticker from chat text |
| `get_ticker` / `get_history` | Cached yfinance access (`lru_cache`) |
| `to_compact_json` | Safe compact JSON serialization |

**Design principle:** tools are deterministic research; LLMs are interpreters/synthesizers.

---

## 7. Streamlit Usage

File: `app/main.py`

| Feature | Behavior |
|---------|----------|
| Chat history | `st.session_state.messages` |
| Input | Single `st.chat_input` |
| Progress | `st.spinner` during crew run |
| Output | Markdown reply + disclaimer |
| Errors | `ConfigError`, `StockPickerError`, generic catch |

**Correct launch command** (do not use plain `python main.py`):

```bash
cd HKUAgenticAIHomework
source .venv/bin/activate
streamlit run app/main.py
```

Plain `python app/main.py` will not open the chat UI; Streamlit requires `streamlit run`.

---

## 8. Package Highlights

Declared in `requirements.txt`:

| Package | Why it matters |
|---------|----------------|
| **crewai[tools,litellm]** | Multi-agent crew, tool decorator, LiteLLM/OpenRouter routing |
| **streamlit** | Fast chat demo UI |
| **yfinance** | Free market/fundamental data for tools |
| **python-dotenv** | Load secrets/config from `.env` (local dual-mode source) |
| **pydantic** | Typed analysis/recommendation schemas |
| **pandas / numpy** | Price series and indicator math |
| **pytest** | Tool + error-path tests |

**Runtime note:** Python **3.10+** required (CrewAI). Project was also tested with conda `stockpicker` (3.11) and a local `.venv` (3.12).

---

## 9. Configuration & Secrets (Dual Mode)

The app supports **two credential sources** so the same codebase works for local demos and Streamlit Community Cloud.

| Variable | Required | Meaning |
|----------|----------|---------|
| `OPENROUTER_API_KEY` | Yes | OpenRouter secret (`sk-or-...`) |
| `OPENROUTER_MODEL` | No | Default `deepseek/deepseek-v4-flash` |

### Dual-mode resolution (`app/config.py`)

Implemented by `load_openrouter_env()` / `get_openrouter_api_key()`:

1. **Load repo-root `.env`** if the file exists (local development via `python-dotenv`).
2. **Overlay Streamlit secrets** from `st.secrets` when available:
   - Streamlit Community Cloud **Secrets** UI (TOML), or
   - local `.streamlit/secrets.toml`
3. When both are present, **Streamlit secrets win**.
4. Missing `.env` is allowed (Cloud-friendly); the app does **not** require a physical `.env` on the server.
5. Validate key: present, not the example placeholder, starts with `sk-or-`.
6. Pass key into CrewAI `LLM(..., api_key=..., base_url=OpenRouter)` and set `os.environ["OPENROUTER_API_KEY"]` for libraries that read env.

Supported Streamlit TOML shapes:

```toml
# Flat (recommended)
OPENROUTER_API_KEY = "sk-or-v1-..."
OPENROUTER_MODEL = "deepseek/deepseek-v4-flash"

# Optional nested form also supported
# [openrouter]
# api_key = "sk-or-v1-..."
# model = "deepseek/deepseek-v4-flash"
```

### Local vs Cloud

| Environment | Typical source |
|-------------|----------------|
| Local laptop | Repo-root `.env` (or optional `.streamlit/secrets.toml`) |
| Streamlit Community Cloud | App **Settings → Secrets** TOML (`st.secrets`) — no `.env` on the server |

### Secrets hygiene

- Real keys must appear **only** in `.env` and/or Streamlit secrets (`st.secrets` / `.streamlit/secrets.toml`).
- `.env` and `.streamlit/secrets.toml` are **gitignored**.
- Templates only: `.env.example`, `.streamlit/secrets.toml.example` (placeholders, not real keys).
- Never commit real keys to GitHub.

---

## 10. Project Structure

```text
HKUAgenticAIHomework/
├── .env                 # local secrets (gitignored)
├── .env.example         # template only
├── .streamlit/
│   └── secrets.toml.example  # Streamlit / Cloud secrets template
├── .gitignore           # ignores .env and .streamlit/secrets.toml
├── README.md            # quick start
├── PROJECT_EXPLANATION.md  # this document
├── requirements.txt
├── pytest.ini
├── app/
│   ├── main.py          # Streamlit chat
│   ├── config.py        # OpenRouter dual-mode: .env + st.secrets
│   ├── agents/
│   │   ├── crew.py      # assemble + kickoff + errors
│   │   ├── orchestrator.py
│   │   ├── fundamental.py
│   │   └── technical.py
│   ├── tools/
│   │   ├── common.py
│   │   ├── fundamental_tools.py
│   │   └── technical_tools.py
│   └── schemas/
│       └── analysis.py
└── tests/
    ├── test_tools.py
    └── test_crew_errors.py
```

---

## 11. Runtime Sequence (Detailed)

```text
1. User types: "Analyze AAPL"
2. Streamlit appends user message; shows spinner
3. run_stock_crew("Analyze AAPL")
4. extract_ticker → "AAPL"
5. load_openrouter_env() → OPENROUTER_API_KEY + MODEL from .env and/or st.secrets
6. get_llm() → CrewAI LLM(OpenRouter)
7. Crew sequential:
   a. Fundamental Analyst calls yfinance tools → fund report
   b. Technical Analyst calls yfinance tools → tech report
   c. Orchestrator reads both contexts → Buy/Hold/Avoid markdown
8. UI shows result + disclaimer
```

---

## 12. Error Handling Highlights

| Situation | Handling |
|-----------|----------|
| Empty chat | Ask user to enter a message |
| No ticker found | Ask for `Analyze TICKER` form |
| Invalid ticker shape | `TickerError` → user-facing message |
| Missing / placeholder / bad key shape | `ConfigError` before or during LLM setup (checks `.env` and Streamlit secrets) |
| OpenRouter 401 / auth | Mapped to clear auth failure message |
| Rate limit 429 | Ask user to retry later |
| Empty LLM result | Explicit empty-result error |
| yfinance gaps | Tools raise; agents instructed to lower confidence |

---

## 13. How to Run

```bash
cd HKUAgenticAIHomework
source .venv/bin/activate          # or conda activate stockpicker
# local: ensure .env has a real OPENROUTER_API_KEY
# cloud: set the same keys in Streamlit Community Cloud Secrets (TOML)
streamlit run app/main.py
```

Example chat:

```text
Analyze AAPL
```

Tests:

```bash
pytest tests/ -q
```

---

## 14. Design Highlights (Summary)

1. **Supervisor-style orchestration:** one manager, two research specialists.
2. **Tool-grounded research:** yfinance JSON tools reduce numeric hallucination.
3. **Shared scorecard language:** bias / score / confidence / risks / horizon.
4. **Disagreement → Hold bias:** conservative synthesis rule for homework demos.
5. **Python-defined CrewAI:** no YAML; easier to read for a small coursework repo.
6. **Streamlit single chat box:** minimal UX matching the original product sketch.
7. **OpenRouter portability:** swap models by changing `OPENROUTER_MODEL` in `.env` or Streamlit secrets.
8. **Dual-mode secrets:** local `.env` **or** Streamlit `st.secrets` / Community Cloud TOML; secrets win when both exist.
9. **Secrets hygiene:** real keys only in `.env` and/or Streamlit secrets (both gitignored); examples stay placeholders.

---

## 15. Possible Future Extensions (Not in v1)

- Sector/theme stock picking (screen → shortlist → deep-dive)
- Parallel analyst tasks for latency
- Structured `output_pydantic` on tasks using `AnalystReport` / `FinalRecommendation`
- Chart widgets in Streamlit
- Conversation memory across tickers
- LangGraph rewrite if finer control graphs are required

---

## 16. Mapping: Planning Chat → Implementation

| Planning idea | Implementation |
|---------------|----------------|
| One chat box | Streamlit `st.chat_input` |
| One orchestrator + 2 sub-agents | `orchestrator.py`, `fundamental.py`, `technical.py` |
| Fundamental vs technical split | Separate tools + prompts |
| CrewAI | `Crew` + `Process.sequential` in `crew.py` |
| OpenRouter | `LLM(base_url=..., api_key from .env or st.secrets)` |
| Streamlit Cloud deploy | Dual-mode secrets in `app/config.py` (`.env` local, TOML secrets on Cloud) |
| Trustworthy data tools | yfinance wrappers in `app/tools/` |
| Educational safety | Disclaimer + “never invent numbers” prompts |

---

*Document generated to capture orchestration design and project highlights for coursework explanation and handoff.*
