"""Plotting Agent — generate matplotlib code per figure → execute → PNG."""
import asyncio
import logging
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.gemini import gemini_generate
from paper_orchestra.state import FigureArtifact, PaperState

logger = logging.getLogger(__name__)

_PROMPT = """You are the Plotting Agent. Generate a self-contained Python script that produces ONE figure and saves it to '{out_path}' using matplotlib (and seaborn if helpful).

Constraints:
- Do NOT import unavailable packages. Use only: matplotlib, seaborn, pandas, numpy.
- Encode any data from the experimental log directly in the script (no external file reads).
- Use plt.tight_layout() and savefig with dpi=150.
- For "conceptual" figures (architecture diagrams etc.), use matplotlib patches/text/arrows to draw schematically — no networkx.
- Output ONLY the Python code, no markdown fences, no commentary.

Figure spec:
- name: {name}
- type: {fig_type}
- description: {description}
- data_source reference: {data_source}

Relevant experimental log:
{experimental_log}
"""

_FIX_PROMPT = """Your previous plotting script failed. Here was the script:
```python
{code}
```

Stderr:
```
{stderr}
```

Fix the script and output ONLY the corrected Python code. No commentary, no markdown fences."""


async def _generate_one(
    fig_spec: dict,
    experimental_log: str,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    name = fig_spec["name"]
    out_path = out_dir / f"{name}.png"
    prompt = _PROMPT.format(
        out_path=str(out_path),
        name=name,
        fig_type=fig_spec.get("type", "plot"),
        description=fig_spec.get("description", ""),
        data_source=fig_spec.get("data_source", ""),
        experimental_log=experimental_log,
    )

    code = await gemini_generate(model=config.models.gemini, prompt=prompt, temperature=0.3)
    code = _strip_fences(code)

    for attempt in range(config.limits.max_plot_retries + 1):
        script_path = out_dir / f"{name}.py"
        script_path.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and out_path.exists():
            return FigureArtifact(
                name=name,
                path=str(out_path.relative_to(out_dir.parent)),
                caption=fig_spec.get("description", ""),
            )
        logger.warning(
            "[plotting] %s attempt %d failed: %s",
            name, attempt + 1, proc.stderr[:300],
        )
        if attempt < config.limits.max_plot_retries:
            fix_prompt = _FIX_PROMPT.format(code=code, stderr=proc.stderr[-2000:])
            code = await gemini_generate(model=config.models.gemini, prompt=fix_prompt, temperature=0.2)
            code = _strip_fences(code)

    logger.error("[plotting] giving up on %s", name)
    return None


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        # drop first fence line and last fence line if present
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines)
    return s.strip()


async def plotting_node(state: PaperState, *, config: Config) -> dict[str, Any]:
    out_dir = Path(state["output_dir"]) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan: list[dict] = state["outline"]["visualization_plan"]
    logger.info("[plotting] generating %d figures", len(plan))
    results = await asyncio.gather(
        *[_generate_one(spec, state["experimental_log"], out_dir, config) for spec in plan]
    )
    figures = [r for r in results if r is not None]
    logger.info("[plotting] %d/%d figures succeeded", len(figures), len(plan))
    return {"figures": figures}
