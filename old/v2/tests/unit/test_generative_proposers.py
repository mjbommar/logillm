from __future__ import annotations

from logillm.optimizers.propose.instruction_proposer import InstructionProposer
from logillm.optimizers.propose.prompt_proposer import PromptProposer
from logillm.optimizers.propose.example_proposer import ExampleProposer


def test_instruction_proposer_creates_candidates():
    ds = [{"inputs": {}, "outputs": {"answer": "yes"}}]
    prop = InstructionProposer()
    cands = prop.propose(2, dataset=ds)
    assert cands and any("YES" in m.payload.get("instructions", "").upper() for c in cands for m in c.mutations)


def test_prompt_proposer_wraps_catalog():
    prop = PromptProposer(["say hello", "say goodbye"])
    cands = prop.propose(2, dataset=[])
    assert len(cands) == 2
    assert all(c.mutations and c.mutations[0].kind == "prompt" for c in cands)


def test_example_proposer_selects_demos():
    ds = [{"inputs": {"x": 1}, "outputs": {"y": 2}} for _ in range(5)]
    prop = ExampleProposer(k=3)
    cands = prop.propose(1, dataset=ds)
    demos = cands[0].mutations[0].payload.get("selected")
    assert len(demos) == 3

