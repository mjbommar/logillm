from __future__ import annotations

from logillm.optimizers.propose.reflective_proposer import ReflectiveJointProposer


class _Pred:
    def __init__(self, ans: str) -> None:
        self.outputs = {"answer": ans}


def test_reflective_joint_proposer_heuristic_emits_prompt_and_param():
    ds = [
        {"inputs": {"question": "Has 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "No 7 here"}, "outputs": {"answer": "NO"}},
    ]
    preds = [_Pred("NO"), _Pred("NO")]  # wrong first answer forces heuristic
    prop = ReflectiveJointProposer(provider=None, param_keys=("rule",))
    cands = prop.propose(dataset=ds, predictions=preds, n=1, current_instruction="")
    assert cands and len(cands[0].mutations) >= 1
    kinds = {m.kind for m in cands[0].mutations}
    assert "prompt" in kinds
    assert "parameter" in kinds

