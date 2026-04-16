import json
from pathlib import Path

from paper_orchestra.agents.assemble import assemble_tex
from paper_orchestra.state import Citation, FigureArtifact


def test_assemble_minimal(tmp_path: Path):
    state = {
        "title": "Test Paper",
        "venue": "neurips",
        "intro_section": "\\section{Introduction}\nIntro text \\cite{a2024}.",
        "related_work_section": "\\section{Related Work}\nRelated.",
        "sections": {
            "abstract": "\\begin{abstract}\nAbs.\n\\end{abstract}",
            "method": "\\section{Method}\nMethod text.",
            "experiments": "\\section{Experiments}\nExp text.",
            "conclusion": "\\section{Conclusion}\nConc.",
        },
        "figures": [FigureArtifact(name="fig1", path="figures/fig1.png", caption="cap")],
        "citations": [Citation(key="a2024", title="X", authors=["A"], year=2024)],
        "bibtex": "@article{a2024, title={X}, author={A}, year={2024}}",
    }
    tex = assemble_tex(state)
    assert "\\documentclass" in tex
    assert "\\begin{abstract}" in tex
    assert "\\section{Introduction}" in tex
    assert "\\section{Method}" in tex
    assert "\\bibliography{refs}" in tex
    assert "Test Paper" in tex
    assert r"\includegraphics" in tex
    assert r"\label{fig:fig1}" in tex
    assert r"\caption{cap}" in tex
