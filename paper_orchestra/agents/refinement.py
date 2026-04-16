"""Content Refinement Agent — configurable review style + feasibility gate."""
import json
import logging
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.claude import claude_generate
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)

# ── Scoring axes per style ────────────────────────────────────────

_AXES = {
    "paperorchestra": ("clarity", "presentation", "soundness"),
    "agentreview": ("overall",),
}

# ── PaperOrchestra style (3-axis) ─────────────────────────────────

_SYSTEM_PO = """You are a senior reviewer for a top ML conference (NeurIPS/ICML/ICLR). You evaluate papers on three axes — clarity, presentation, and scientific soundness — then produce a revised LaTeX manuscript that addresses your critique."""

_PROMPT_PO = """Review the following LaTeX manuscript and produce a critique + a revised version.

Output a single JSON object (no markdown, no commentary):
{{
  "scores": {{"clarity": <1-10>, "presentation": <1-10>, "soundness": <1-10>}},
  "suggestions": ["<bullet>", "..."],
  "revised_tex": "<full revised LaTeX manuscript>"
}}

Constraints for revised_tex:
- Preserve all \\cite{{...}} and \\ref{{...}} keys; do not invent new ones.
- Preserve the document structure (\\documentclass, \\begin{{document}}, \\end{{document}}, \\bibliography{{refs}}).
- Improve clarity, fix awkward phrasing, tighten redundant text.

# Original manuscript

{tex}
"""

# ── AgentReview style (single rating + 4 sections) ───────────────

_SYSTEM_AR = """You are a reviewer for a top ML conference. You write peer reviews evaluating technical quality, originality, and clarity. You also revise the manuscript to address your own critique."""

_PROMPT_AR = """Review the following LaTeX manuscript. Provide a structured peer review AND a revised version.

Output a single JSON object (no markdown, no commentary):
{{
  "scores": {{"overall": <1-10>}},
  "significance_and_novelty": "<assessment of originality and importance>",
  "reasons_for_acceptance": ["<reason1>", "<reason2>", "<reason3>", "<reason4>"],
  "reasons_for_rejection": ["<reason1 with sub-points>", "<reason2>", "<reason3>", "<reason4>"],
  "suggestions": ["<suggestion1>", "<suggestion2>", "<suggestion3>", "<suggestion4>"],
  "revised_tex": "<full revised LaTeX manuscript>"
}}

Rating rubric:
- 10: top 2%, changed my thinking on this topic
- 8: top 10%, highly original, deepens understanding
- 6: borderline accept, moderately original
- 5: borderline reject, some claims unsupported
- 3: marginal contributions
- 1: not sufficient for publication

Constraints for revised_tex:
- Preserve all \\cite{{...}} and \\ref{{...}} keys; do not invent new ones.
- Preserve the document structure (\\documentclass, \\begin{{document}}, \\end{{document}}, \\bibliography{{refs}}).
- Address the issues raised in your review.

# Original manuscript

{tex}
"""

# ── Feasibility check prompt ─────────────────────────────────────

_FEASIBILITY_SYSTEM = """You are a meta-reviewer evaluating whether review suggestions should be applied to a manuscript revision. Your job is to filter out suggestions that are infeasible, unnecessary, or potentially harmful to the paper's quality."""

_FEASIBILITY_PROMPT = """A reviewer provided the following suggestions for improving a manuscript. Evaluate each suggestion for feasibility and necessity.

Context: This is round {round_num} of iterative refinement. The manuscript has already been revised {prev_rounds} time(s). At this stage, only high-value, clearly feasible improvements should be applied.

Suggestions from the reviewer:
{suggestions}

For each suggestion, decide:
- APPLY: The suggestion is feasible, clearly improves the paper, and won't introduce new problems.
- SKIP: The suggestion is infeasible (requires new experiments/data), unnecessary (marginal improvement), contradicts earlier accepted revisions, or risks degrading other aspects.

Output a JSON object (no markdown, no commentary):
{{
  "decisions": [
    {{"suggestion": "<original suggestion text>", "decision": "APPLY|SKIP", "reason": "<brief justification>"}}
  ],
  "filtered_suggestions": ["<only APPLY suggestions>"]
}}
"""


# ── Scoring helpers ───────────────────────────────────────────────

def _total_score(scores: dict, axes: tuple[str, ...]) -> int:
    return sum(scores.get(k, 0) for k in axes)


def _no_axis_regressed(old: dict, new: dict, axes: tuple[str, ...]) -> bool:
    for k in axes:
        if new.get(k, 0) < old.get(k, 0):
            return False
    return True


# ── JSON extraction ───────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start:end + 1]
    return json.loads(s)


# ── Main node ─────────────────────────────────────────────────────

async def refinement_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    max_rounds = config.limits.refinement_rounds
    style = config.limits.refinement_style
    feasibility_from = config.limits.refinement_feasibility_check_from_round
    axes = _AXES[style]

    system = _SYSTEM_PO if style == "paperorchestra" else _SYSTEM_AR
    prompt_tpl = _PROMPT_PO if style == "paperorchestra" else _PROMPT_AR

    tex = state["final_tex"]
    best_tex = tex
    best_scores: dict = {}
    all_suggestions: list[str] = []
    all_feasibility_logs: list[dict] = []

    for round_num in range(1, max_rounds + 1):
        prompt = prompt_tpl.format(tex=tex)
        logger.info("[refinement] round %d/%d (%s), sending %d chars to Claude...",
                    round_num, max_rounds, style, len(tex))

        raw = await claude_generate(
            model=config.models.claude,
            system=system,
            prompt=prompt,
            max_tokens=16384,
            temperature=0.4,
        )
        parsed = _extract_json(raw)
        new_scores = parsed.get("scores", {})
        suggestions = parsed.get("suggestions", [])
        revised = parsed.get("revised_tex", tex)

        logger.info("[refinement] round %d: scores=%s, %d suggestions, revised_len=%d",
                    round_num, new_scores, len(suggestions), len(revised))

        # ── Feasibility gate (round >= threshold) ──
        if feasibility_from > 0 and round_num >= feasibility_from and suggestions:
            logger.info("[refinement] round %d: running feasibility check on %d suggestions...",
                        round_num, len(suggestions))
            feasibility = await _check_feasibility(
                suggestions, round_num, config,
            )
            filtered = feasibility.get("filtered_suggestions", suggestions)
            decisions = feasibility.get("decisions", [])
            skipped = [d for d in decisions if d.get("decision") == "SKIP"]
            all_feasibility_logs.append({
                "round": round_num,
                "original_count": len(suggestions),
                "filtered_count": len(filtered),
                "skipped": [d.get("suggestion", "")[:80] for d in skipped],
            })
            logger.info("[refinement] round %d: %d/%d suggestions passed feasibility (%d skipped)",
                        round_num, len(filtered), len(suggestions), len(skipped))

            if not filtered:
                logger.info("[refinement] round %d: all suggestions filtered out, stopping", round_num)
                break

            # Re-generate revision with only feasible suggestions
            if len(filtered) < len(suggestions):
                revised = await _apply_filtered_suggestions(tex, filtered, config)

        all_suggestions.extend(suggestions)

        # ── Accept/revert logic ──
        if round_num == 1:
            best_scores = new_scores
            best_tex = revised
            tex = revised
            continue

        new_total = _total_score(new_scores, axes)
        old_total = _total_score(best_scores, axes)

        if new_total > old_total or (new_total == old_total and _no_axis_regressed(best_scores, new_scores, axes)):
            logger.info("[refinement] round %d accepted (score %d -> %d)", round_num, old_total, new_total)
            best_scores = new_scores
            best_tex = revised
            tex = revised
        else:
            logger.info("[refinement] round %d rejected (score %d -> %d), reverting", round_num, old_total, new_total)
            tex = best_tex
            break

    feedback: dict[str, Any] = {
        "scores": best_scores,
        "suggestions": all_suggestions,
        "rounds_completed": min(round_num, max_rounds),
        "style": style,
    }
    if all_feasibility_logs:
        feedback["feasibility_logs"] = all_feasibility_logs

    return {"review_feedback": feedback, "final_tex": best_tex}


# ── Feasibility check ─────────────────────────────────────────────

async def _check_feasibility(
    suggestions: list[str],
    round_num: int,
    config: Config,
) -> dict:
    prompt = _FEASIBILITY_PROMPT.format(
        round_num=round_num,
        prev_rounds=round_num - 1,
        suggestions="\n".join(f"- {s}" for s in suggestions),
    )
    raw = await claude_generate(
        model=config.models.claude,
        system=_FEASIBILITY_SYSTEM,
        prompt=prompt,
        max_tokens=4096,
        temperature=0.2,
    )
    try:
        return _extract_json(raw)
    except Exception as e:
        logger.warning("[refinement] feasibility check parse failed: %s", e)
        return {"filtered_suggestions": suggestions, "decisions": []}


async def _apply_filtered_suggestions(
    tex: str,
    filtered_suggestions: list[str],
    config: Config,
) -> str:
    """Re-revise the manuscript applying only the filtered suggestions."""
    prompt = f"""Revise the following LaTeX manuscript by applying ONLY these specific improvements:

{chr(10).join(f"- {s}" for s in filtered_suggestions)}

Do NOT make any other changes. Output ONLY the revised LaTeX manuscript (no JSON, no markdown fences, no commentary).

# Manuscript

{tex}
"""
    raw = await claude_generate(
        model=config.models.claude,
        system="You are a careful manuscript editor. Apply only the specified changes, nothing else.",
        prompt=prompt,
        max_tokens=16384,
        temperature=0.3,
    )
    # Strip markdown fences if present
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    return s.strip() if s.strip() else tex
