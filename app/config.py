"""OpenRouter and app configuration.

Credentials are resolved from (highest priority last / wins when overlaid):

1. Repo-root ``.env`` (local development)
2. Streamlit secrets (``st.secrets`` / Community Cloud TOML / ``.streamlit/secrets.toml``)

All modules must obtain the OpenRouter API key via this module.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv

#This is for root folder
ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"

DEFAULT_MODEL = "deepseek/deepseek-v4-flash"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_SETTING_NAMES = ("OPENROUTER_API_KEY", "OPENROUTER_MODEL")
PLACEHOLDER_KEY_MARKERS = ("your-key-here", "sk-or-v1-your-key")
DISCLAIMER = (
    "_Disclaimer: Academic proof-of-concept for a course demo — a closed, "
    "non-public project, **not** a real brokerage and **not** real investment "
    "advice. Any Buy / Hold / Avoid output is illustrative only; market data may "
    "be delayed, rate-limited, or synthetic placeholder. Do your own research "
    "before making any investment decision._"
)


class ConfigError(Exception):
    """Raised when required configuration is missing."""


def _clean_secret(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().strip('"').strip("'")


def _read_streamlit_secret(name: str) -> str | None:
    """Return a secret from Streamlit if available; otherwise None.

    Supports flat keys::

        OPENROUTER_API_KEY = "..."

    and a nested table::

        [openrouter]
        OPENROUTER_API_KEY = "..."
        # or api_key = "..."
    """
    try:
        import streamlit as st

        secrets = st.secrets
    except Exception:
        return None

    try:
        if name in secrets:
            cleaned = _clean_secret(secrets[name])
            return cleaned or None

        # Nested [openrouter] section (optional convenience)
        nested = secrets.get("openrouter", None)
        if nested is not None:
            if name in nested:
                cleaned = _clean_secret(nested[name])
                return cleaned or None
            short = {
                "OPENROUTER_API_KEY": "api_key",
                "OPENROUTER_MODEL": "model",
            }.get(name)
            if short and short in nested:
                cleaned = _clean_secret(nested[short])
                return cleaned or None
    except Exception:
        return None

    return None


def _apply_streamlit_secrets_to_environ() -> bool:
    """Copy OpenRouter settings from st.secrets into os.environ. Return True if any applied."""
    applied = False
    for name in OPENROUTER_SETTING_NAMES:
        value = _read_streamlit_secret(name)
        if value:
            os.environ[name] = value
            applied = True
    return applied


def _apply_dotenv_file(*, override: bool) -> bool:
    """Load repo-root .env into os.environ if the file exists. Return True if loaded."""
    if not ENV_PATH.exists():
        return False

    load_dotenv(ENV_PATH, override=override)
    values = dotenv_values(ENV_PATH)
    for name in OPENROUTER_SETTING_NAMES:
        raw = values.get(name)
        cleaned = _clean_secret(raw)
        if cleaned and (override or not os.getenv(name)):
            os.environ[name] = cleaned
    return True


def load_openrouter_env(*, override: bool = True) -> Path | None:
    """Load OpenRouter settings from ``.env`` and/or Streamlit secrets.

    Priority when both are present:
    1. Load ``.env`` first (local defaults)
    2. Overlay ``st.secrets`` last so Streamlit Community Cloud secrets win

    Returns the ``.env`` path if the file exists, otherwise ``None``.
    Does **not** raise when ``.env`` is missing (Cloud-friendly).
    """
    _apply_dotenv_file(override=override)
    _apply_streamlit_secrets_to_environ()

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        os.environ["OPENROUTER_API_KEY"] = key

    clear = getattr(get_openrouter_api_key, "cache_clear", None)
    if callable(clear):
        clear()

    return ENV_PATH if ENV_PATH.exists() else None


def _validate_api_key(key: str) -> str:
    if not key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set. Provide it via repo-root `.env` "
            "(local) or Streamlit secrets / Community Cloud TOML "
            "(OPENROUTER_API_KEY)."
        )
    if any(marker in key for marker in PLACEHOLDER_KEY_MARKERS):
        raise ConfigError(
            "OPENROUTER_API_KEY is still the placeholder. "
            "Replace it with your real key from https://openrouter.ai/keys "
            "in `.env` or Streamlit secrets."
        )
    if not key.startswith("sk-or-"):
        raise ConfigError(
            "OPENROUTER_API_KEY does not look like an OpenRouter key "
            "(expected it to start with sk-or-)."
        )
    return key


@lru_cache(maxsize=1)
def get_openrouter_api_key() -> str:
    """Return OPENROUTER_API_KEY from Streamlit secrets and/or ``.env`` / env."""
    load_openrouter_env(override=True)

    # Prefer an explicit Streamlit secret when the runtime provides one.
    secret_key = _read_streamlit_secret("OPENROUTER_API_KEY")
    if secret_key:
        os.environ["OPENROUTER_API_KEY"] = secret_key
        return _validate_api_key(secret_key)

    key = _clean_secret(os.getenv("OPENROUTER_API_KEY", ""))
    return _validate_api_key(key)


# Load once on import for local `.env` (Streamlit secrets apply when available).
try:
    load_openrouter_env(override=True)
except ConfigError:
    pass


def get_model_name() -> str:
    """Return the OpenRouter model slug used by CrewAI/LiteLLM."""
    load_openrouter_env(override=True)

    secret_model = _read_streamlit_secret("OPENROUTER_MODEL")
    if secret_model:
        slug = secret_model
    else:
        slug = _clean_secret(os.getenv("OPENROUTER_MODEL", "")) or DEFAULT_MODEL

    if slug.startswith("openrouter/"):
        return slug
    return f"openrouter/{slug}"


def get_llm():
    """Build a CrewAI LLM pointed at OpenRouter using secrets / .env."""
    from crewai import LLM

    api_key = get_openrouter_api_key()
    os.environ["OPENROUTER_API_KEY"] = api_key

    return LLM(
        model=get_model_name(),
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        temperature=0.2,
    )
