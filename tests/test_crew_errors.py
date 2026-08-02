"""Tests for crew kickoff error handling and dual secret loading."""

from __future__ import annotations

import pytest

from app.agents.crew import StockPickerError, run_stock_crew
from app.config import ConfigError, get_openrouter_api_key, load_openrouter_env


def test_run_stock_crew_empty_message():
    with pytest.raises(StockPickerError, match="enter a message"):
        run_stock_crew("   ")


def test_run_stock_crew_missing_ticker():
    with pytest.raises(StockPickerError, match="could not find a ticker"):
        run_stock_crew("Hello, pick something good")


def test_run_stock_crew_missing_api_key(monkeypatch, tmp_path):
    from app import config

    empty_env = tmp_path / ".env"
    empty_env.write_text("OPENROUTER_MODEL=deepseek/deepseek-v4-flash\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", empty_env)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(config, "_read_streamlit_secret", lambda _name: None)
    config.get_openrouter_api_key.cache_clear()

    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        run_stock_crew("Analyze AAPL")

    config.get_openrouter_api_key.cache_clear()


def test_run_stock_crew_placeholder_api_key(monkeypatch, tmp_path):
    from app import config

    bad_env = tmp_path / ".env"
    bad_env.write_text(
        "OPENROUTER_API_KEY=sk-or-v1-your-key-here\n"
        "OPENROUTER_MODEL=deepseek/deepseek-v4-flash\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "ENV_PATH", bad_env)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(config, "_read_streamlit_secret", lambda _name: None)
    config.get_openrouter_api_key.cache_clear()

    with pytest.raises(ConfigError, match="placeholder"):
        run_stock_crew("Analyze AAPL")

    config.get_openrouter_api_key.cache_clear()


def test_load_openrouter_env_without_dotenv_file(monkeypatch, tmp_path):
    from app import config

    missing = tmp_path / "does-not-exist.env"
    monkeypatch.setattr(config, "ENV_PATH", missing)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-from-process-env-1234567890abcdef")
    monkeypatch.setattr(config, "_read_streamlit_secret", lambda _name: None)
    config.get_openrouter_api_key.cache_clear()

    path = load_openrouter_env(override=True)
    assert path is None
    assert get_openrouter_api_key().startswith("sk-or-v1-from-process-env")
    config.get_openrouter_api_key.cache_clear()


def test_streamlit_secrets_override_dotenv(monkeypatch, tmp_path):
    from app import config

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=sk-or-v1-from-dotenv-should-not-win-abcdef\n"
        "OPENROUTER_MODEL=openai/gpt-4o-mini\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "ENV_PATH", env_file)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def fake_secret(name: str):
        if name == "OPENROUTER_API_KEY":
            return "sk-or-v1-from-streamlit-secrets-abcdef0123456789"
        if name == "OPENROUTER_MODEL":
            return "deepseek/deepseek-v4-flash"
        return None

    monkeypatch.setattr(config, "_read_streamlit_secret", fake_secret)
    config.get_openrouter_api_key.cache_clear()

    load_openrouter_env(override=True)
    assert get_openrouter_api_key().startswith("sk-or-v1-from-streamlit-secrets")
    config.get_openrouter_api_key.cache_clear()
