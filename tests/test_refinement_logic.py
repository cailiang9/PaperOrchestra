"""Test refinement accept/revert logic (no LLM calls)."""
from paper_orchestra.agents.refinement import _total_score, _no_axis_regressed, _AXES

PO_AXES = _AXES["paperorchestra"]  # ("clarity", "presentation", "soundness")
AR_AXES = _AXES["agentreview"]     # ("overall",)


# ── PaperOrchestra style (3-axis) ──

def test_total_score_po():
    assert _total_score({"clarity": 7, "soundness": 6, "presentation": 5}, PO_AXES) == 18
    assert _total_score({}, PO_AXES) == 0
    assert _total_score({"clarity": 10, "soundness": 10, "presentation": 10}, PO_AXES) == 30


def test_no_axis_regressed_all_improved():
    old = {"clarity": 5, "soundness": 5, "presentation": 5}
    new = {"clarity": 6, "soundness": 6, "presentation": 6}
    assert _no_axis_regressed(old, new, PO_AXES) is True


def test_no_axis_regressed_one_dropped():
    old = {"clarity": 7, "soundness": 5, "presentation": 5}
    new = {"clarity": 6, "soundness": 6, "presentation": 6}
    assert _no_axis_regressed(old, new, PO_AXES) is False


def test_no_axis_regressed_equal():
    scores = {"clarity": 7, "soundness": 7, "presentation": 7}
    assert _no_axis_regressed(scores, scores, PO_AXES) is True


# ── AgentReview style (single axis) ──

def test_total_score_ar():
    assert _total_score({"overall": 8}, AR_AXES) == 8
    assert _total_score({}, AR_AXES) == 0


def test_no_axis_regressed_ar():
    assert _no_axis_regressed({"overall": 6}, {"overall": 7}, AR_AXES) is True
    assert _no_axis_regressed({"overall": 7}, {"overall": 6}, AR_AXES) is False
    assert _no_axis_regressed({"overall": 6}, {"overall": 6}, AR_AXES) is True
