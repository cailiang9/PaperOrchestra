"""End-to-end smoke test. Requires real GEMINI_API_KEY and ANTHROPIC_API_KEY in env.

Skipped if either key is missing.
"""
import os
import shutil
from pathlib import Path

import pytest

from paper_orchestra.__main__ import _run

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") and os.environ.get("ANTHROPIC_API_KEY")),
    reason="requires GEMINI_API_KEY and ANTHROPIC_API_KEY",
)


@pytest.mark.asyncio
async def test_smoke_full_pipeline(tmp_path: Path):
    out_dir = tmp_path / "out"
    await _run(REPO / "examples" / "input.md", out_dir, None)

    # main.tex generated and non-trivial
    main_tex = out_dir / "main.tex"
    assert main_tex.exists(), "main.tex missing"
    tex = main_tex.read_text(encoding="utf-8")
    assert len(tex) > 1000, f"main.tex too short ({len(tex)} chars)"
    assert r"\documentclass" in tex
    assert r"\begin{document}" in tex

    # bib has at least 5 entries
    bib = (out_dir / "refs.bib").read_text(encoding="utf-8")
    assert bib.count("@article") >= 5, f"only {bib.count('@article')} bib entries"

    # at least 1 figure produced
    fig_dir = out_dir / "figures"
    pngs = list(fig_dir.glob("*.png")) if fig_dir.exists() else []
    assert len(pngs) >= 1, "no figures generated"
