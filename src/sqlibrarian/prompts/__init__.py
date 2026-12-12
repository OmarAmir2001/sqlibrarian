# src/sqlibrarian/prompts/__init__.py
"""What the model reads, as versioned files (prompts/loader.py)."""

from sqlibrarian.core.config import get_settings
from sqlibrarian.prompts.loader import (
    build_messages,
    build_retry_messages,
    extract_sql,
    load_prompt,
    sql_prompt,
)

PROMPT_VERSION = get_settings().SQL_PROMPT_VERSION  # recorded with every run (lineage, MLflow)

__all__ = [
    "PROMPT_VERSION",
    "build_messages",
    "build_retry_messages",
    "extract_sql",
    "load_prompt",
    "sql_prompt",
]
