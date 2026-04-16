"""Content Refinement Agent — Claude critiques and revises (1 round in MVP)."""
import json
import logging
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.claude import claude_generate
from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)

_SYSTEM = """You are a senior reviewer for a top ML conference (NeurIPS/ICML/ICLR). You evaluate papers on three axes — clarity, presentation, and scientific soundness — then produce a revised LaTeX manuscript that addresses your critique."""

_PROMPT = """Review the following LaTeX manuscript and produce a critique + a revised version.

Output a single JSON object (no markdown, no commentary):
{{
  "scores": {{"clarity": <1-10>, "soundness": <1-10>, "presentation": <1-10>}},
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


def _total_score(scores: dict) -> int:
    """Sum of clarity + soundness + presentation."""
    return sum(scores.get(k, 0) for k in ("clarity", "soundness", "presentation"))


def _no_axis_regressed(old: dict, new: dict) -> bool:
    """True if no individual axis decreased."""
    for k in ("clarity", "soundness", "presentation"):
        if new.get(k, 0) < old.get(k, 0):
            return False
    return True


async def refinement_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    max_rounds = config.limits.refinement_rounds
    tex = state["final_tex"]
    best_tex = tex
    best_scores: dict = {}
    all_suggestions: list[str] = []

    for round_num in range(1, max_rounds + 1):
        prompt = _PROMPT.format(tex=tex)
        logger.info("[refinement] round %d/%d, sending %d chars to Claude...", round_num, max_rounds, len(tex))

        raw = await claude_generate(
            model=config.models.claude,
            system=_SYSTEM,
            prompt=prompt,
            max_tokens=16384,
            temperature=0.4,
        )
        parsed = _extract_json(raw)
        new_scores = parsed.get("scores", {})
        suggestions = parsed.get("suggestions", [])
        revised = parsed.get("revised_tex", tex)

        logger.info(
            "[refinement] round %d: scores=%s, %d suggestions, revised_len=%d",
            round_num, new_scores, len(suggestions), len(revised),
        )
        all_suggestions.extend(suggestions)

        # First round: always accept
        if round_num == 1:
            best_scores = new_scores
            best_tex = revised
            tex = revised
            continue

        # Subsequent rounds: accept if total improves or ties with no axis regression
        new_total = _total_score(new_scores)
        old_total = _total_score(best_scores)

        if new_total > old_total or (new_total == old_total and _no_axis_regressed(best_scores, new_scores)):
            logger.info("[refinement] round %d accepted (score %d -> %d)", round_num, old_total, new_total)
            best_scores = new_scores
            best_tex = revised
            tex = revised
        else:
            logger.info("[refinement] round %d rejected (score %d -> %d), reverting", round_num, old_total, new_total)
            tex = best_tex  # revert for next round's input
            break

    return {
        "review_feedback": {
            "scores": best_scores,
            "suggestions": all_suggestions,
            "rounds_completed": min(round_num, max_rounds),
        },
        "final_tex": best_tex,
    }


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
