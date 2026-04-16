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

_VLM_CRITIQUE_PROMPT = """You are a figure quality reviewer for a top ML conference paper.

Evaluate this figure for an academic paper:

Figure name: {name}
Expected content: {description}

Score each aspect 1-5:
- correctness: Does the figure match the description? Are labels/data accurate?
- clarity: Is the figure easy to read? Are axes labeled, legends clear?
- aesthetics: Is the style professional and suitable for a conference paper?

Output a JSON object (no markdown, no commentary):
{{
  "correctness": <1-5>,
  "clarity": <1-5>,
  "aesthetics": <1-5>,
  "issues": ["<issue1>", "..."],
  "pass": <true if all scores >= 3, false otherwise>
}}
"""

_VLM_FIX_PROMPT = """A visual quality reviewer found issues with your plotting script's output.

Your script:
```python
{code}
```

Issues found by the reviewer:
{issues}

Fix the script to address these issues. Output ONLY the corrected Python code. No commentary, no markdown fences."""


async def _vlm_critique(
    fig_path: Path,
    fig_spec: dict,
    config: Config,
) -> dict:
    """Send a figure to Gemini Vision for quality critique. Returns parsed JSON."""
    from google.genai import types
    import json as _json

    prompt = _VLM_CRITIQUE_PROMPT.format(
        name=fig_spec.get("name", ""),
        description=fig_spec.get("description", ""),
    )

    img_bytes = fig_path.read_bytes()
    image_part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")

    client = _direct_client()
    try:
        resp = await client.aio.models.generate_content(
            model=config.models.gemini,
            contents=[prompt, image_part],
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        return _json.loads(resp.text)
    except Exception as e:
        logger.warning("[plotting] VLM critique failed: %s", e)
        return {"pass": True, "issues": [], "correctness": 3, "clarity": 3, "aesthetics": 3}


async def _generate_via_code(
    fig_spec: dict,
    experimental_log: str,
    out_dir: Path,
    config: Config,
) -> FigureArtifact | None:
    """Generate a data-driven plot via Gemini code-gen + subprocess, with optional VLM critique."""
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

    vlm_attempts = 0
    max_vlm = config.limits.vlm_critique_retries

    for attempt in range(config.limits.max_plot_retries + 1 + max_vlm):
        script_path = out_dir / f"{name}.py"
        script_path.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not out_path.exists():
            logger.warning("[plotting] %s code attempt %d failed: %s", name, attempt + 1, proc.stderr[:300])
            if attempt < config.limits.max_plot_retries:
                fix_prompt = _FIX_PROMPT.format(code=code, stderr=proc.stderr[-2000:])
                code = await gemini_generate(model=config.models.gemini, prompt=fix_prompt, temperature=0.2)
                code = _strip_fences(code)
                continue
            break

        # PNG exists — run VLM critique if retries remain
        if vlm_attempts < max_vlm:
            critique = await _vlm_critique(out_path, fig_spec, config)
            if not critique.get("pass", True):
                vlm_attempts += 1
                issues = critique.get("issues", [])
                logger.info("[plotting] %s VLM critique failed (attempt %d): %s", name, vlm_attempts, issues)
                fix_prompt = _VLM_FIX_PROMPT.format(
                    code=code,
                    issues="\n".join(f"- {i}" for i in issues),
                )
                code = await gemini_generate(model=config.models.gemini, prompt=fix_prompt, temperature=0.3)
                code = _strip_fences(code)
                continue

        return FigureArtifact(
            name=name,
            path=str(out_path.relative_to(out_dir.parent)),
            caption=fig_spec.get("description", ""),
        )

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
    """Route: conceptual → Nano Banana (with VLM check), plot → matplotlib code-gen (with VLM loop)."""
    fig_type = fig_spec.get("type", "plot").lower()

    if fig_type == "conceptual":
        result = await _generate_via_image_model(fig_spec, out_dir, config)
        if result is not None:
            # VLM critique on Nano Banana output
            if config.limits.vlm_critique_retries > 0:
                img_path = out_dir.parent / result.path
                critique = await _vlm_critique(img_path, fig_spec, config)
                if not critique.get("pass", True):
                    logger.warning("[plotting] %s: Nano Banana image failed VLM critique (%s), falling back to code-gen",
                                   fig_spec["name"], critique.get("issues", []))
                else:
                    return result
            else:
                return result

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
