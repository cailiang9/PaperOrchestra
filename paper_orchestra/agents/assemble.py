"""Assemble step — pure Python, no LLM. Glue intro/related/sections/bib into final tex."""
import json
import logging
from pathlib import Path
from typing import Any

from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)


_PREAMBLE = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{cite}
\title{%TITLE%}
\author{Anonymous}
\date{}
\begin{document}
\maketitle
"""

_POSTAMBLE = r"""
\bibliographystyle{plain}
\bibliography{refs}
\end{document}
"""


def assemble_tex(state: dict[str, Any]) -> str:
    title = state.get("title", "Untitled").replace("{", "").replace("}", "")
    sections = state.get("sections", {})
    parts = [
        _PREAMBLE.replace("%TITLE%", title),
        sections.get("abstract", ""),
        state.get("intro_section", ""),
        state.get("related_work_section", ""),
        sections.get("method", ""),
        sections.get("experiments", ""),
        sections.get("conclusion", ""),
        _POSTAMBLE,
    ]
    return "\n\n".join(p for p in parts if p)


async def assemble_node(state: PaperState, *, config) -> dict[str, Any]:
    """LangGraph node: build final_tex from current state."""
    tex = assemble_tex(dict(state))
    return {"final_tex": tex}


def write_outputs(state: PaperState) -> Path:
    """Persist all artifacts to output_dir. Returns the output_dir Path."""
    out = Path(state["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(state.get("final_tex", ""), encoding="utf-8")
    (out / "refs.bib").write_text(state.get("bibtex", ""), encoding="utf-8")
    (out / "outline.json").write_text(
        json.dumps(state.get("outline", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "reviews.json").write_text(
        json.dumps(state.get("review_feedback", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("[assemble] wrote outputs to %s", out)
    return out
