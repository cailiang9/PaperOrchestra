"""Test refinement accept/revert logic (no LLM calls)."""
from paper_orchestra.agents.refinement import _total_score, _no_axis_regressed


def test_total_score():
    assert _total_score({"clarity": 7, "soundness": 6, "presentation": 5}) == 18
    assert _total_score({}) == 0
    assert _total_score({"clarity": 10, "soundness": 10, "presentation": 10}) == 30


def test_no_axis_regressed_all_improved():
    old = {"clarity": 5, "soundness": 5, "presentation": 5}
    new = {"clarity": 6, "soundness": 6, "presentation": 6}
    assert _no_axis_regressed(old, new) is True


def test_no_axis_regressed_one_dropped():
    old = {"clarity": 7, "soundness": 5, "presentation": 5}
    new = {"clarity": 6, "soundness": 6, "presentation": 6}
    assert _no_axis_regressed(old, new) is False


def test_no_axis_regressed_equal():
    scores = {"clarity": 7, "soundness": 7, "presentation": 7}
    assert _no_axis_regressed(scores, scores) is True
