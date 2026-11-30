"""
config.py
=========
Centralized environment-driven configuration for the EDXSO School Influencer
Discovery Tool. Loads optional `.env` files while allowing container/OS
environment variables to take precedence.
"""

import os
from typing import Any, Dict

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in bare unit environments
    load_dotenv = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)

if load_dotenv is not None:
    for _env_candidate in (
        os.path.join(BASE_DIR, ".env"),
        os.path.join(REPO_ROOT, ".env"),
    ):
        if os.path.exists(_env_candidate):
            load_dotenv(_env_candidate, override=False)


def resolve_path(env_var: str, default_rel_path: str) -> str:
    """
    Resolve a file path from an environment variable or default relative path.
    Relative paths resolve against the current working directory if already
    present there, otherwise against the application package directory.
    """
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return os.path.join(BASE_DIR, default_rel_path)
    if os.path.isabs(raw):
        return raw
    if os.path.exists(raw):
        return os.path.abspath(raw)
    return os.path.abspath(os.path.join(BASE_DIR, raw))


def _parse_positive_int(raw: str, default: int, minimum: int = 1, maximum: int = 100) -> int:
    try:
        val = int(raw.strip())
    except (ValueError, TypeError, AttributeError):
        return default
    return max(minimum, min(maximum, val))


def get_settings() -> Dict[str, Any]:
    """Return active runtime configuration resolved from environment variables."""
    return {
        "app_env": os.getenv("APP_ENV", "development").strip() or "development",
        "data_path": resolve_path("DATA_PATH", os.path.join("data", "profiles.csv")),
        "feedback_path": resolve_path("FEEDBACK_PATH", os.path.join("data", "feedback.csv")),
        "log_file_path": resolve_path("LOG_FILE_PATH", os.path.join("data", "system_activity.log")),
        "log_level": os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        "embedding_model": (
            os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
            or "sentence-transformers/all-MiniLM-L6-v2"
        ),
        "default_top_k": _parse_positive_int(os.getenv("DEFAULT_TOP_K", "20"), default=20),
        "app_access_code": os.getenv("APP_ACCESS_CODE", "").strip(),
    }
