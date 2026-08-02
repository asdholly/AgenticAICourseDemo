# Stock Picker Agent Orchestration

Streamlit chat app that analyzes a stock ticker with a CrewAI multi-agent crew:

1. **Orchestrator** — coordinates analysis and synthesizes a recommendation
2. **Fundamental Analyst** — valuation, financials, and key ratios via yfinance
3. **Technical Analyst** — price history and indicators (SMA, RSI, MACD) via yfinance

LLMs run through [OpenRouter](https://openrouter.ai/).

## Prerequisites

- Python 3.10+ (CrewAI does not support 3.9)
- An OpenRouter API key

This repo was developed with conda env `stockpicker` (`python=3.11`):

```bash
conda create -y -n stockpicker python=3.11 pip
conda activate stockpicker
```

## Setup

```bash
conda activate stockpicker
cd HKUAgenticAIHomework
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

## Run

```bash
streamlit run app/main.py
```

In the chat box, try:

```text
Analyze AAPL
```

## Configuration

Credentials are loaded from **either**:

1. Local repo-root `.env` (development), or
2. Streamlit secrets / Community Cloud TOML (`st.secrets`)

When both exist, **Streamlit secrets win**.

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | Yes | OpenRouter API key |
| `OPENROUTER_MODEL` | No | Model slug (default: `deepseek/deepseek-v4-flash`) |

### Local `.env`

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

### Streamlit Community Cloud secrets (TOML)

In the Cloud app: **Settings → Secrets**, paste:

```toml
OPENROUTER_API_KEY = "sk-or-v1-your-real-key"
OPENROUTER_MODEL = "deepseek/deepseek-v4-flash"
```

Local Streamlit secrets file (gitignored):

```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your real key
```

Do **not** commit `.env` or `.streamlit/secrets.toml`.

## Deploy notes (Streamlit Cloud)

- Entry point: `app/main.py`
- Python 3.10+
- Add secrets via the Cloud TOML UI (no `.env` on the server)
- Keep `.env` out of GitHub (already in `.gitignore`)

## Tests

```bash
pytest tests/ -q
```

## Disclaimer

Outputs are for educational purposes only and are **not** financial advice.
