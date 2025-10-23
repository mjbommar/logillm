"""
Minimal Learn demo: add a few examples, learn patterns, predict for a new input.

Usage:
  uv run python examples/learn_demo.py \
    --language Go --type compiled --typing static
"""

from __future__ import annotations

import argparse

from logillm.core.modules.learn import Learn


def seed_examples(learn: Learn) -> None:
    learn.add_example(
        {"language": "Python", "type": "interpreted", "typing": "dynamic"},
        "scripting",
    )
    learn.add_example(
        {"language": "JavaScript", "type": "interpreted", "typing": "dynamic"},
        "web",
    )
    learn.add_example(
        {"language": "C++", "type": "compiled", "typing": "static"},
        "systems",
    )
    learn.add_example(
        {"language": "Rust", "type": "compiled", "typing": "static"},
        "systems",
    )
    learn.add_example(
        {"language": "Ruby", "type": "interpreted", "typing": "dynamic"},
        "scripting",
    )
    learn.add_example(
        {"language": "TypeScript", "type": "transpiled", "typing": "static"},
        "web",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal Learn demo")
    ap.add_argument("--language", default="Go")
    ap.add_argument("--type", default="compiled")
    ap.add_argument("--typing", default="static")
    args = ap.parse_args()

    learn = Learn()
    seed_examples(learn)

    result = learn.learn_from_examples()
    print("Learned patterns:", result.get("patterns_learned", 0))
    print("Improvements:", ", ".join(result.get("improvements", [])) or "(none)")
    print("Accuracy +", f"{result.get('accuracy_improvement', 0)*100:.0f}%")

    new_input = {"language": args.language, "type": args.type, "typing": args.typing}
    prediction, confidence = learn.predict_with_examples(new_input)
    print("\nPredicting category for:", new_input)
    print("Prediction:", prediction)
    print("Confidence:", f"{confidence*100:.0f}%")

    similar = learn.find_similar_examples(new_input, top_k=3)
    if similar:
        print("\nSimilar examples:")
        for ex in similar:
            print(f"  - {ex.input_data['language']} -> {ex.expected_output}")
    else:
        print("\nSimilar examples: (none)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

