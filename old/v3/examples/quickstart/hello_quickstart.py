"""
Hello Quickstart for LogiLLM — minimal end-to-end examples.

Run:
    uv run python examples/quickstart/hello_quickstart.py

Requires a valid provider API key in .env (OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY/GOOGLE_API_KEY).
"""

from __future__ import annotations

from dataclasses import dataclass

from logillm.llm import text, struct, classify, explain_last


def main() -> int:
    print("== LogiLLM Hello Quickstart ==")

    # 1) Text generation
    print("\n[1] Text generation (llm.text)")
    try:
        t = text("Say a friendly 5-word greeting.", max_tokens=18)
        print("->", t)
    except Exception as e:  # noqa: BLE001
        print("ERROR in llm.text:", repr(e))
        return 1

    # 2) Structured extraction (dataclass schema)
    print("\n[2] Structured extraction (llm.struct)")

    @dataclass
    class Person:
        name: str
        age: int

    try:
        s = struct(
            "John Doe is 34 years old and lives in Boston.",
            schema=Person,
            max_tokens=64,
        )
        print("->", s)
    except Exception as e:  # noqa: BLE001
        print("ERROR in llm.struct:", repr(e))
        return 1

    # 3) Classification
    print("\n[3] Classification (llm.classify)")
    try:
        c = classify("The weather is sunny and bright.", ["positive", "negative"], max_tokens=16)
        print("->", c)
    except Exception as e:  # noqa: BLE001
        print("ERROR in llm.classify:", repr(e))
        return 1

    # 4) Explain last call
    print("\n[4] Explain last prediction (llm.explain_last)")
    try:
        print(explain_last())
    except Exception as e:  # noqa: BLE001
        print("ERROR in explain_last:", repr(e))

    print("\nAll quickstart steps completed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

