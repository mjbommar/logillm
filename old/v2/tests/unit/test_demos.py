from __future__ import annotations

import pytest

from logillm.core.demos import Demo, DemoManager

pytestmark = pytest.mark.unit


def test_demo_to_from_dict_and_str():
    d = Demo(inputs={"q": "hi"}, outputs={"a": "ok"}, score=0.8, source="bootstrap")
    as_dict = d.to_dict()
    d2 = Demo.from_dict(as_dict)
    assert d2.inputs == {"q": "hi"} and d2.outputs == {"a": "ok"}
    assert "Demo(" in str(d2)


def test_demo_manager_add_get_clear_and_selection():
    mgr = DemoManager(max_demos=3, selection_strategy="best")

    # Add demos via dict and Demo
    mgr.add({"inputs": {"q": "1"}, "outputs": {"a": "1"}, "score": 0.2, "source": "manual"})
    mgr.add(Demo(inputs={"q": "2"}, outputs={"a": "2"}, score=0.5, source="bootstrap"))
    mgr.add(Demo(inputs={"q": "3"}, outputs={"a": "3"}, score=0.9, source="bootstrap"))
    mgr.add(Demo(inputs={"q": "4"}, outputs={"a": "4"}, score=0.1, source="manual"))  # pruned

    assert len(mgr) == 3
    best = mgr.get_best()
    assert best[0].score >= best[-1].score
    assert len(mgr.filter_by_source("bootstrap")) >= 1

    # Serialization roundtrip
    lst = mgr.to_list()
    mgr2 = DemoManager()
    mgr2.from_list(lst)
    assert len(mgr2) == len(mgr)

    # Teacher demos and diverse selection
    mgr.add_teacher_demo({"inputs": {"q": "T"}, "outputs": {"a": "T"}})
    # Teacher strategy prioritizes teacher demos
    mgr.selection_strategy = "teacher"
    sel = mgr.get_diverse(2)
    assert any(d.source == "teacher" for d in sel)
    # Diverse mixes sources
    mgr.selection_strategy = "diverse"
    div = mgr.get_diverse(2)
    assert len(div) == 2
    # Recent returns reversed order
    mgr.selection_strategy = "recent"
    rec = mgr.get_diverse(2)
    assert len(rec) == 2
    # Default best
    mgr.selection_strategy = "best"
    bst = mgr.select_for_prompt(2)
    assert len(bst) == 2
    # __repr__ doesn't crash
    assert "DemoManager(" in repr(mgr)

