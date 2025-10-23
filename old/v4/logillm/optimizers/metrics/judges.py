from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ...core.signatures.base import Signature
from ...core.signatures.fields import Input, Output
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider


class JudgeSignature(Signature):
    """Signature for LLM-as-judge scoring.

    Inputs:
    - answer: model answer to be judged
    - reference: reference or rubric answer
    - rubric: short rubric/instructions for judging (optional)

    Outputs:
    - score: float in [0,1]
    - justification: brief justification of the score
    """

    answer: str = Input(description="The model answer to be judged")
    reference: str = Input(description="Reference answer to compare against")
    rubric: Optional[str] = Input(default=None, description="Scoring rubric or instructions")

    score: float = Output(0.0, description="Judge score in [0,1]")
    justification: str = Output("", description="Brief justification for the score")


DEFAULT_RUBRIC = (
    "You are a fair judge. Score the model's answer against the reference on a 0..1 scale.\n"
    "Return higher scores for closer matches in meaning, correctness, and completeness.\n"
    "Respond as JSON with fields: score (float in [0,1]) and justification (short)."
)


@dataclass
class JudgeResult:
    score: float
    justification: str
    usage: dict[str, Any]


class LLMJudge:
    """Minimal LLM-as-judge helper using provider + JudgeSignature."""

    def __init__(
        self,
        provider: BaseProvider,
        *,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        generation_params: dict[str, Any] | None = None,
        rubric: str | None = None,
    ) -> None:
        self.provider = provider
        self.adapter_format = adapter_format
        self.generation_params = generation_params or {}
        self.rubric = rubric or DEFAULT_RUBRIC

    async def judge(self, answer: str, reference: str, rubric: str | None = None) -> JudgeResult:
        rb = rubric or self.rubric
        pred = await self.provider.predict(
            JudgeSignature,
            inputs={"answer": answer, "reference": reference, "rubric": rb},
            adapter_format=self.adapter_format,
            generation_params=self.generation_params,
        )
        out = pred.outputs or {}
        score = float(out.get("score", 0.0)) if isinstance(out, dict) else 0.0
        justification = str(out.get("justification", "")) if isinstance(out, dict) else ""
        usage = {
            "prompt_tokens": getattr(pred.usage, "prompt_tokens", 0) if pred.usage else 0,
            "completion_tokens": getattr(pred.usage, "completion_tokens", 0) if pred.usage else 0,
            "total_tokens": getattr(pred.usage, "total_tokens", 0) if pred.usage else 0,
            "prompt_cost": getattr(pred.usage, "prompt_cost", 0.0) if pred.usage else 0.0,
            "completion_cost": getattr(pred.usage, "completion_cost", 0.0) if pred.usage else 0.0,
            "total_cost": getattr(pred.usage, "total_cost", 0.0) if pred.usage else 0.0,
        }
        return JudgeResult(score=score, justification=justification, usage=usage)


__all__ = ["LLMJudge", "JudgeSignature", "JudgeResult"]
