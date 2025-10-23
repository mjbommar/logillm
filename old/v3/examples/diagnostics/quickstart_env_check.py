"""
Quick diagnostic to verify environment, .env loading, and provider construction.

Run:
    uv run python examples/diagnostics/quickstart_env_check.py
"""

from __future__ import annotations

import os
from pathlib import Path

from logillm.core.predict import Predict
from logillm.core.signatures import create_signature
from logillm.providers.credentials import load_dotenv_if_missing


def _mask(val: str | None) -> str:
    if not val:
        return "<missing>"
    return "***" + val[-4:]


def main() -> int:
    print("== LogiLLM Quickstart Environment Check ==")

    # 1) .env presence
    env_path = Path.cwd() / ".env"
    print(f".env present: {env_path.exists()} at {env_path}")

    # 2) Known keys before loading
    keys = [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ]
    print("Known keys (before load):")
    for k in keys:
        print(f"  {k}={_mask(os.getenv(k))}")

    # 3) Attempt to load from .env (no-op if not present)
    loaded = load_dotenv_if_missing()
    if loaded:
        print("Loaded from .env:")
        for k, v in loaded.items():
            print(f"  {k} (set) -> {_mask(v)}")
    else:
        print("Loaded from .env: <none or already present>")

    # 4) Try provider auto-detection via Predict (no network call)
    try:
        sig = create_signature("question: str -> answer: str")
        p = Predict(sig)
        provider = p._get_provider_with_defaults()  # intentionally internal for diagnostics
        prov_name = getattr(provider, "provider_type", None)
        model = getattr(provider, "model", None)
        print(f"Provider constructed: type={getattr(prov_name, 'value', prov_name)} model={model}")
        print("OK: environment and provider path look healthy.")
        return 0
    except Exception as e:  # noqa: BLE001
        print("ERROR constructing provider via Predict auto-detection:")
        print(repr(e))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

