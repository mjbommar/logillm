"""
Providers and Defaults

What it shows
- Creating a provider (OpenAI) and registering it as the default.
- Using a simple Predict module with the default provider.

Run
- uv run --with openai python examples/core_concepts/01_providers_and_defaults.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider, get_provider


async def main() -> None:
    # 1) OpenAI (default)
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    openai_provider = create_provider("openai", model=model)
    register_provider(openai_provider, set_default=True)

    mod = Predict("text -> sentiment: str")
    res = await mod(text="I love this")
    print("[openai] sentiment:", res.sentiment)

    current = get_provider()
    print("default:", current.name, current.model)

    # 2) Google Gemini (optional)
    # Requires google-generativeai extra and GOOGLE_API_KEY (or GEMINI_API_KEY)
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if google_key:
        try:
            gemini_provider = create_provider(
                "google",
                api_key=google_key,
                model=os.getenv("LOGILLM_GEMINI_MODEL", "gemini-2.5-flash"),
            )
            # Register under a distinct name (not default)
            register_provider(gemini_provider, name="google", set_default=False)
            mod_g = Predict("text -> sentiment: str", provider=gemini_provider)
            res_g = await mod_g(text="I love this")
            print("[google] sentiment:", res_g.sentiment)
        except ImportError as e:
            print("[google] missing dependency: pip install logillm[google]")
        except Exception as e:
            print("[google] error:", e)
    else:
        print("[google] GOOGLE_API_KEY/GEMINI_API_KEY not set; skipping")

    # 3) Anthropic Claude (optional)
    # Requires anthropic extra and ANTHROPIC_API_KEY
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            claude_provider = create_provider(
                "anthropic",
                model=os.getenv("LOGILLM_CLAUDE_MODEL", "claude-sonnet-4-20250514"),
            )
            register_provider(claude_provider, name="anthropic", set_default=False)
            mod_a = Predict("text -> sentiment: str", provider=claude_provider)
            res_a = await mod_a(text="I love this")
            print("[anthropic] sentiment:", res_a.sentiment)
        except ImportError:
            print("[anthropic] missing dependency: pip install logillm[anthropic]")
        except Exception as e:
            print("[anthropic] error:", e)
    else:
        print("[anthropic] ANTHROPIC_API_KEY not set; skipping")


if __name__ == "__main__":
    asyncio.run(main())
