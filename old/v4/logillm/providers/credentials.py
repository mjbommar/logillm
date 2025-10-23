"""
Lightweight .env credentials loader for providers.

This module implements a tiny regex-based parser (no dependencies) that reads
`.env` from the current working directory and sets known provider environment
variables if they are not already present in `os.environ`.

It is intended to be called early in provider initialization so that downstream
libraries (e.g., pydantic-ai provider shims) can pick up credentials via the
standard environment variable names.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

# Acceptable/known environment variable names across all providers.
_KNOWN_KEYS: tuple[str, ...] = (
    # OpenAI
    "OPENAI_API_KEY",
    # Anthropic
    "ANTHROPIC_API_KEY",
    # Google / Gemini
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    # Azure OpenAI (commonly used in some setups)
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
)


_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$")


def _parse_env_line(line: str) -> tuple[str, str] | None:
    """Parse a single .env line into (key, value) or None.

    Supports lines like:
      - FOO=bar
      - export FOO=bar
      - KEY="value with spaces"
      - KEY='single quoted value'
      - KEY=value # with comment

    Very basic parsing by design; sufficient for simple .env files.
    """
    m = _LINE_RE.match(line)
    if not m:
        return None
    key, raw_val = m.group(1), m.group(2)

    # Strip inline comments for unquoted values
    if (raw_val.startswith('"') and raw_val.endswith('"')) or (
        raw_val.startswith("'") and raw_val.endswith("'")
    ):
        # Quoted value: strip outer quotes only
        val = raw_val[1:-1]
    else:
        # Unquoted: drop trailing comments beginning with '#'
        hash_pos = raw_val.find("#")
        val = raw_val[:hash_pos] if hash_pos != -1 else raw_val
        val = val.strip()

    return key, val


def _iter_env_assignments(text: str) -> Iterable[tuple[str, str]]:
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        yield parsed


def load_dotenv_if_missing(accepted_keys: Iterable[str] | None = None) -> dict[str, str]:
    """Load .env from CWD and set missing env vars for known keys.

    - Does nothing if `.env` does not exist.
    - Never overwrites existing `os.environ` values.
    - Returns a dict of keys that were set and their values.
    """
    dotenv_path = Path.cwd() / ".env"
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return {}

    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except Exception:
        return {}

    accepted = tuple(accepted_keys) if accepted_keys is not None else _KNOWN_KEYS

    set_map: dict[str, str] = {}
    for key, val in _iter_env_assignments(content):
        if key not in accepted:
            continue
        if key in os.environ and os.environ.get(key):
            continue  # do not override existing env
        os.environ[key] = val
        set_map[key] = val

    return set_map


__all__ = [
    "load_dotenv_if_missing",
]
