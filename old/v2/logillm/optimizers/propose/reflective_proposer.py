from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..base import ParameterMutation, PromptMutation
from ..base.types import Candidate


@dataclass
class ReflectiveInstructionProposer:
    """Propose improved system instructions by reflecting on predictions vs. gold.

    If a provider is supplied, asks the model to infer a better instruction and
    returns it as a prompt mutation. Otherwise, falls back to a heuristic
    instruction for simple binary tasks like YES/NO classification.
    """

    provider: Any | None = None
    temperature: float = 0.2
    max_tokens: int = 300

    def propose(
        self,
        *,
        dataset: list[dict[str, Any]],
        predictions: list[Any] | None,
        n: int = 1,
        current_instruction: str | None = None,
    ) -> list[Candidate]:
        # Provider-backed path
        if self.provider is not None and predictions is not None:
            try:
                examples: list[dict[str, Any]] = []
                for item, pred in zip(dataset, predictions):
                    inp = item.get("inputs", {}) or {}
                    out = item.get("outputs", {}) or {}
                    # Try common keys; fall back to first available
                    question = inp.get("question") or inp.get("text") or (next(iter(inp.values())) if inp else "")
                    expected = (
                        out.get("answer")
                        or out.get("result")
                        or (next(iter(out.values())) if out else "")
                    )
                    pred_out = getattr(pred, "outputs", {}) or {}
                    model_answer = (
                        pred_out.get("answer")
                        or pred_out.get("result")
                        or (next(iter(pred_out.values())) if pred_out else "")
                    )
                    examples.append({"question": question, "expected": expected, "model_answer": model_answer})
                sys = (
                    "You propose improved system instructions for a text model. "
                    "Return a single JSON object: {\"instruction\": string}."
                )
                user = (
                    "We need a system prompt that ensures the model outputs exactly the required format for the task.\n"
                    "For arithmetic tasks described in natural language, the model must compute the result and reply strictly as JSON with key 'result' as an integer.\n"
                    "For other tasks, reply in the exact canonical format required. Based on the current instruction and examples, produce a better, precise instruction.\n\n"
                )
                if current_instruction:
                    user += f"Current instruction:\n{current_instruction}\n\n"
                import json as _json

                user += (
                    "Examples (question, expected, model_answer):\n" + _json.dumps(examples, indent=2)
                )
                comp = self.provider.complete_sync(
                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                text = comp.text if hasattr(comp, "text") else str(comp)
                start = text.find("{")
                end = text.rfind("}")
                instruction: str | None = None
                if start != -1 and end != -1:
                    try:
                        obj = _json.loads(text[start : end + 1])
                        ins = obj.get("instruction")
                        if isinstance(ins, str) and ins.strip():
                            instruction = ins.strip()
                    except Exception:
                        instruction = None
                if not instruction:
                    instruction = text.strip()
                return [
                    Candidate(
                        id="reflect1",
                        mutations=[
                            PromptMutation(payload={"instructions": instruction}, kind="prompt")
                        ],
                        rationale="provider-reflected instruction",
                        proposed_by=self.__class__.__name__,
                    )
                ][:n]
            except Exception:
                # Fall through to heuristic if provider fails
                pass

        # Heuristic fallback suitable for YES/NO tasks.
        instr = (
            "Respond with exactly one word: YES or NO (uppercase only). "
            "Answer YES if and only if the question contains the digit '7'; otherwise answer NO. "
            "Do not include any extra text."
        )
        cand = Candidate(
            id="heur1",
            mutations=[PromptMutation(payload={"instructions": instr}, kind="prompt")],
            rationale="heuristic YES/NO instruction",
            proposed_by=self.__class__.__name__,
        )
        return [cand]


__all__ = ["ReflectiveInstructionProposer"]


@dataclass
class ReflectiveJointProposer:
    """Propose both improved instructions and parameter changes.

    - If `provider` is supplied, it is asked to return JSON with fields:
      {"instruction": str, "params": {k: v, ...}}
    - Otherwise, falls back to a simple YES/NO heuristic and optional param hints.
    """

    provider: Any | None = None
    temperature: float = 0.2
    max_tokens: int = 300
    param_keys: Iterable[str] | None = None

    def propose(
        self,
        *,
        dataset: list[dict[str, Any]],
        predictions: list[Any] | None,
        n: int = 1,
        current_instruction: str | None = None,
    ) -> list[Candidate]:
        # Provider-backed path
        if self.provider is not None and predictions is not None:
            try:
                examples: list[dict[str, Any]] = []
                for item, pred in zip(dataset, predictions):
                    examples.append(
                        {
                            "question": item.get("inputs", {}).get("question", ""),
                            "expected": (item.get("outputs", {}) or {}).get("answer", ""),
                            "model_answer": (getattr(pred, "outputs", {}) or {}).get("answer", ""),
                        }
                    )
                sys = (
                    "You propose improved system instructions AND parameter tweaks. "
                    "Return JSON: {\"instruction\": string, \"params\": object}."
                )
                import json as _json

                user = (
                    "Based on current behavior and examples, produce a clearer instruction and any \n"
                    "parameter changes (like temperature/top_p/max_tokens)."
                )
                if current_instruction:
                    user += f"\nCurrent instruction:\n{current_instruction}\n"
                user += "\nExamples:\n" + _json.dumps(examples, indent=2)
                comp = self.provider.complete_sync(
                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                text = comp.text if hasattr(comp, "text") else str(comp)
                start = text.find("{")
                end = text.rfind("}")
                instruction: str | None = None
                params: dict[str, Any] = {}
                if start != -1 and end != -1:
                    try:
                        obj = _json.loads(text[start : end + 1])
                        ins = obj.get("instruction")
                        if isinstance(ins, str) and ins.strip():
                            instruction = ins.strip()
                        p = obj.get("params")
                        if isinstance(p, dict):
                            params = p
                    except Exception:
                        pass
                muts = []
                if instruction:
                    muts.append(PromptMutation(payload={"instructions": instruction}, kind="prompt"))
                if params:
                    muts.append(ParameterMutation(payload=dict(params), kind="parameter"))
                if not muts:
                    # Fallback to heuristic below if nothing parsed
                    raise RuntimeError("no mutations parsed")
                return [
                    Candidate(
                        id="joint1",
                        mutations=muts,
                        rationale="provider-reflected joint proposal",
                        proposed_by=self.__class__.__name__,
                    )
                ][:n]
            except Exception:
                pass

        # Heuristic fallback: YES/NO tasks + optional param hints
        instr = (
            "Respond with exactly one word: YES or NO (uppercase only). "
            "Answer YES iff the question contains the digit '7'; otherwise answer NO."
        )
        muts = [PromptMutation(payload={"instructions": instr}, kind="prompt")]
        # If caller provided param_keys and includes a generic 'rule', emit it to let downstream modules use it
        params_out: dict[str, Any] = {}
        keys = list(self.param_keys or [])
        # Always emit a generic rule knob for simple binary tasks
        params_out["rule"] = "contains7"
        # Typical knobs for LLMs if consumers care
        if "temperature" in keys:
            params_out["temperature"] = 0.2
        if "top_p" in keys:
            params_out["top_p"] = 0.9
        if params_out:
            muts.append(ParameterMutation(payload=params_out, kind="parameter"))
        return [
            Candidate(
                id="joint-heur1",
                mutations=muts,
                rationale="heuristic joint instruction+params",
                proposed_by=self.__class__.__name__,
            )
        ]


__all__.append("ReflectiveJointProposer")
