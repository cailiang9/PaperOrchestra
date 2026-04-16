"""Assemble step — pure Python, no LLM. Glue intro/related/sections/bib into final tex."""
import json
import logging
import re
from pathlib import Path
from typing import Any

from paper_orchestra.state import PaperState

logger = logging.getLogger(__name__)


_PREAMBLE = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage[numbers]{natbib}
\usepackage{hyperref}
\title{%TITLE%}
\author{Anonymous}
\date{}
\begin{document}
\maketitle
"""

_POSTAMBLE = r"""
\bibliographystyle{plainnat}
\bibliography{refs}
\end{document}
"""


def _figures_tex(state: dict[str, Any]) -> str:
    """Generate LaTeX figure environments for all figures."""
    figures = state.get("figures", [])
    if not figures:
        return ""
    parts = []
    for fig in figures:
        # fig is FigureArtifact or dict
        name = fig.name if hasattr(fig, "name") else fig.get("name", "")
        path = fig.path if hasattr(fig, "path") else fig.get("path", "")
        caption = fig.caption if hasattr(fig, "caption") else fig.get("caption", "")
        # Escape LaTeX special chars in caption
        caption = caption.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
        parts.append(
            f"\\begin{{figure}}[htbp]\n"
            f"\\centering\n"
            f"\\includegraphics[width=0.8\\textwidth]{{{path}}}\n"
            f"\\caption{{{caption}}}\n"
            f"\\label{{fig:{name}}}\n"
            f"\\end{{figure}}"
        )
    return "\n\n".join(parts)


def assemble_tex(state: dict[str, Any]) -> str:
    title = state.get("title", "Untitled").replace("{", "").replace("}", "")
    sections = state.get("sections", {})
    parts = [
        _PREAMBLE.replace("%TITLE%", title),
        sections.get("abstract", ""),
        state.get("intro_section", ""),
        state.get("related_work_section", ""),
        sections.get("method", ""),
        _figures_tex(state),
        sections.get("experiments", ""),
        sections.get("conclusion", ""),
        _POSTAMBLE,
    ]
    return "\n\n".join(p for p in parts if p)


def _sanitize_tex(tex: str) -> str:
    """Fix common LLM-generated LaTeX issues that break compilation."""
    # \citet{...} → \cite{...} (natbib supports \citet but only with author-year styles)
    tex = re.sub(r"\\citet\b", r"\\cite", tex)
    # \citep{...} → \cite{...}
    tex = re.sub(r"\\citep\b", r"\\cite", tex)
    # Remove stray markdown bold **text** that LLMs sometimes leave
    tex = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", tex)
    # Fix double backslash before cite/ref that LLM refinement sometimes produces
    tex = re.sub(r"\\\\(cite|ref|label)\b", r"\\\1", tex)
    return tex


async def assemble_node(state: PaperState, *, config) -> dict[str, Any]:
    """LangGraph node: build final_tex from current state."""
    tex = assemble_tex(dict(state))
    return {"final_tex": tex}


def write_outputs(state: PaperState) -> Path:
    """Persist all artifacts to output_dir. Returns the output_dir Path."""
    out = Path(state["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(_sanitize_tex(state.get("final_tex", "")), encoding="utf-8")
    (out / "refs.bib").write_text(state.get("bibtex", ""), encoding="utf-8")
    (out / "outline.json").write_text(
        json.dumps(state.get("outline", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "reviews.json").write_text(
        json.dumps(state.get("review_feedback", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("[assemble] wrote outputs to %s", out)
    return out


def compile_pdf(output_dir: Path) -> Path | None:
    """Run latexmk to compile main.tex → main.pdf. Returns PDF path or None."""
    import shutil
    import subprocess

    if not shutil.which("latexmk"):
        logger.warning("[assemble] latexmk not found — skipping PDF compilation. Install with: apt install texlive-full")
        return None

    tex_path = output_dir / "main.tex"
    if not tex_path.exists():
        logger.error("[assemble] main.tex not found in %s", output_dir)
        return None

    logger.info("[assemble] compiling PDF with latexmk...")
    proc = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"],
        cwd=str(output_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )

    pdf_path = output_dir / "main.pdf"
    if proc.returncode == 0 and pdf_path.exists():
        logger.info("[assemble] PDF compiled: %s (%d bytes)", pdf_path, pdf_path.stat().st_size)
        return pdf_path

    if pdf_path.exists():
        logger.warning("[assemble] latexmk exited %d but PDF exists, using it", proc.returncode)
        return pdf_path

    logger.error("[assemble] PDF compilation failed (exit %d): %s", proc.returncode, proc.stderr[-500:])
    return None
