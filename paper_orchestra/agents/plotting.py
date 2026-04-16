"""Plotting Agent — matplotlib for data plots, Nano Banana 2 Pro for conceptual diagrams."""
import asyncio
import base64
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from paper_orchestra.config import Config
from paper_orchestra.llm.gemini import gemini_generate, _direct_client, _proxy_client
from paper_orchestra.state import FigureArtifact, PaperState

logger = logging.getLogger(__name__)

# ── Matplotlib code-gen prompts (for data plots) ──────────────────

_CODE_PROMPT = """You are the Plotting Agent. Generate a self-contained Python script that produces ONE figure and saves it to '{out_path}' using matplotlib (and seaborn if helpful).

Constraints:
- Do NOT import unavailable packages. Use only: matplotlib, seaborn, pandas, numpy.
- Encode any data from the experimental log directly in the script (no external file reads).
- Use plt.tight_layout() and savefig with dpi=150.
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

# ── Nano Banana prompt (for conceptual diagrams) ──────────────────

_IMAGE_PROMPT = """Generate a clean, professional academic figure for a research paper.

Figure: {name}
Description: {description}

Style requirements:
- Clean, minimal academic style suitable for a top ML conference paper (NeurIPS/ICML/ICLR).
- Use a white background.
- Use clear labels, arrows, and boxes for architecture/flow diagrams.
- No decorative elements, no watermarks, no photorealistic elements.
- The image should be self-explanatory with clear text labels.
"""


async def _generate_via_code(
    fig_spec: dict,
    experimental_log: str,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    """Generate a data-driven plot via Gemini code-gen + subprocess."""
    name = fig_spec["name"]
    out_path = out_dir / f"{name}.png"
    prompt = _CODE_PROMPT.format(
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
        logger.warning("[plotting] %s code attempt %d failed: %s", name, attempt + 1, proc.stderr[:300])
        if attempt < config.limits.max_plot_retries:
            fix_prompt = _FIX_PROMPT.format(code=code, stderr=proc.stderr[-2000:])
            code = await gemini_generate(model=config.models.gemini, prompt=fix_prompt, temperature=0.2)
            code = _strip_fences(code)

    logger.error("[plotting] giving up on %s (code-gen)", name)
    return None


async def _generate_via_image_model(
    fig_spec: dict,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    """Generate a conceptual diagram via Nano Banana 2 Pro (gemini-3-pro-image-preview)."""
    from google.genai import types

    name = fig_spec["name"]
    out_path = out_dir / f"{name}.png"
    prompt = _IMAGE_PROMPT.format(
        name=name,
        description=fig_spec.get("description", ""),
    )

    logger.info("[plotting] generating %s via Nano Banana (%s)", name, config.models.gemini_image)

    # Try direct client first, fall back to proxy
    for label, client_fn in [("direct", _direct_client), ("proxy", _proxy_client)]:
        try:
            client = client_fn()
            resp = await client.aio.models.generate_content(
                model=config.models.gemini_image,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            # Extract image from response parts
            for part in resp.candidates[0].content.parts:
                if part.inline_data is not None:
                    img_bytes = part.inline_data.data
                    if isinstance(img_bytes, str):
                        img_bytes = base64.b64decode(img_bytes)
                    out_path.write_bytes(img_bytes)
                    logger.info("[plotting] %s generated via Nano Banana (%s), %d bytes", name, label, len(img_bytes))
                    return FigureArtifact(
                        name=name,
                        path=str(out_path.relative_to(out_dir.parent)),
                        caption=fig_spec.get("description", ""),
                    )
            logger.warning("[plotting] %s: Nano Banana (%s) returned no image data", name, label)
        except Exception as e:
            logger.warning("[plotting] %s: Nano Banana (%s) failed: %s", name, label, e)

    logger.error("[plotting] giving up on %s (image-model)", name)
    return None


async def _generate_one(
    fig_spec: dict,
    experimental_log: str,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    """Route: conceptual → Nano Banana, plot → matplotlib code-gen."""
    fig_type = fig_spec.get("type", "plot").lower()

    if fig_type == "conceptual":
        # Try Nano Banana first; fall back to matplotlib if image model fails
        result = await _generate_via_image_model(fig_spec, out_dir, config)
        if result is not None:
            return result
        logger.info("[plotting] %s: image model failed, falling back to code-gen", fig_spec["name"])

    return await _generate_via_code(fig_spec, experimental_log, out_dir, config)


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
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
