"""Test compile_pdf fallback behavior (no actual latexmk needed)."""
from pathlib import Path
from unittest.mock import patch

from paper_orchestra.agents.assemble import compile_pdf


def test_compile_pdf_no_latexmk(tmp_path: Path):
    """Should return None and warn if latexmk not found."""
    (tmp_path / "main.tex").write_text(r"\documentclass{article}\begin{document}Hi\end{document}")
    with patch("shutil.which", return_value=None):
        result = compile_pdf(tmp_path)
    assert result is None


def test_compile_pdf_no_tex(tmp_path: Path):
    """Should return None if main.tex missing."""
    with patch("shutil.which", return_value="/usr/bin/latexmk"):
        result = compile_pdf(tmp_path)
    assert result is None
