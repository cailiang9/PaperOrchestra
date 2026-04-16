# Iteration B: Multi-round Refinement + PDF Compilation + VLM Critic

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add three features — iterative AgentReview-style refinement, automatic PDF compilation via latexmk, and VLM-based figure quality critic — upgrading PaperOrchestra from MVP to standard version.

**Architecture:** (A) Refinement node loops internally up to N rounds, accepting revisions only when scores improve. (B) A `compile_pdf` step runs `latexmk` after write_outputs. (C) Plotting agent sends generated PNGs to Gemini multimodal for quality critique, feeding issues back for a re-generation attempt.

**Tech Stack:** Existing stack + `latexmk` (system binary), Gemini multimodal vision for VLM critic.

**Working dir:** `/home/fat/caill/PaperOrchestra/`

**Codebase state:** 21 commits on main. MVP fully working. Key files:
- `paper_orchestra/agents/refinement.py` — single-round critique (to be extended)
- `paper_orchestra/agents/plotting.py` — code-gen + Nano Banana (to add VLM loop)
- `paper_orchestra/agents/assemble.py` — `write_outputs()` (to add PDF compilation)
- `paper_orchestra/__main__.py` — CLI entry
- `paper_orchestra/config.py` — `Config` with `Limits.refinement_rounds=1`
- `paper_orchestra/llm/gemini.py` — `gemini_generate()` + `_direct_client()` / `_proxy_client()`
- `config.yaml` — current limits

---

## Task 0: Update config for new features

**Files:**
- Modify: `/home/fat/caill/PaperOrchestra/paper_orchestra/config.py`
- Modify: `/home/fat/caill/PaperOrchestra/config.yaml`

**Step 1: Update `config.py` — add new limit fields**

In `class Limits`, add:

```python
class Limits(_StrictBase):
    max_citations: int = 50
    max_plot_retries: int = 1
    refinement_rounds: int = 3          # NEW: max refinement iterations
    vlm_critique_retries: int = 1       # NEW: max VLM critique loops per figure
    semantic_scholar_timeout: int = 30
    llm_max_retries: int = 3
    compile_pdf: bool = True            # NEW: auto-compile PDF after output
```

**Step 2: Update `config.yaml`**

```yaml
limits:
  max_citations: 50
  max_plot_retries: 1
  refinement_rounds: 3
  vlm_critique_retries: 1
  semantic_scholar_timeout: 30
  llm_max_retries: 3
  compile_pdf: true
```

**Step 3: Run tests**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest tests/test_config.py -v
```
Expected: 2 passed.

**Step 4: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(config): add refinement_rounds, vlm_critique_retries, compile_pdf"
```

---

## Task 1: Multi-round Refinement (Feature A)

**Files:**
- Modify: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/refinement.py`

**Step 1: Rewrite `refinement_node` with iteration loop**

Replace the entire `refinement_node` function (keep `_SYSTEM`, `_PROMPT`, `_extract_json` unchanged):

```python
def _total_score(scores: dict) -> int:
    """Sum of clarity + soundness + novelty."""
    return sum(scores.get(k, 0) for k in ("clarity", "soundness", "novelty"))


def _no_axis_regressed(old: dict, new: dict) -> bool:
    """True if no individual axis decreased."""
    for k in ("clarity", "soundness", "novelty"):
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
            # If rejected, stop early — further rounds unlikely to improve
            break

    return {
        "review_feedback": {
            "scores": best_scores,
            "suggestions": all_suggestions,
            "rounds_completed": min(round_num, max_rounds),
        },
        "final_tex": best_tex,
    }
```

**Step 2: Verify import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.refinement import refinement_node; print('ok')"
```

**Step 3: Run all tests**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest -v
```
Expected: 5 passed, 1 skipped.

**Step 4: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(refinement): multi-round AgentReview loop with accept/revert logic"
```

---

## Task 2: PDF Auto-Compilation (Feature B)

**Files:**
- Modify: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/assemble.py`
- Modify: `/home/fat/caill/PaperOrchestra/paper_orchestra/__main__.py`

**Step 1: Add `compile_pdf` function to `assemble.py`**

Append after `write_outputs`:

```python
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
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        cwd=str(output_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )

    pdf_path = output_dir / "main.pdf"
    if proc.returncode == 0 and pdf_path.exists():
        logger.info("[assemble] PDF compiled: %s (%d bytes)", pdf_path, pdf_path.stat().st_size)
        return pdf_path

    # latexmk often returns non-zero but still produces a usable PDF
    if pdf_path.exists():
        logger.warning("[assemble] latexmk exited %d but PDF exists, using it", proc.returncode)
        return pdf_path

    logger.error("[assemble] PDF compilation failed (exit %d): %s", proc.returncode, proc.stderr[-500:])
    return None
```

**Step 2: Update CLI `__main__.py`**

After `out = write_outputs(final_state)`, add PDF compilation:

```python
async def _run(input_path: Path, output_dir: Path, config_path: Path | None):
    cfg = load_config(config_path) if config_path else load_config()
    _setup_logging(cfg.verbose)
    md = input_path.read_text(encoding="utf-8")
    parsed = parse_input(md)
    output_dir.mkdir(parents=True, exist_ok=True)

    init_state = {
        "title": parsed.title,
        "venue": parsed.venue,
        "idea_summary": parsed.idea_summary,
        "experimental_log": parsed.experimental_log,
        "figures_info": parsed.figures_info,
        "output_dir": str(output_dir),
    }
    graph = build_graph(cfg)
    final_state = await graph.ainvoke(init_state, config={"recursion_limit": 50})
    out = write_outputs(final_state)

    # PDF compilation
    if cfg.limits.compile_pdf:
        from paper_orchestra.agents.assemble import compile_pdf
        pdf = compile_pdf(out)
        if pdf:
            print(f"\nDone. PDF: {pdf}")
        else:
            print(f"\nDone. Output: {out} (PDF compilation skipped or failed)")
    else:
        print(f"\nDone. Output: {out}")
```

**Step 3: Verify**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.assemble import compile_pdf; print('ok')"
```

**Step 4: Run all tests**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest -v
```
Expected: 5 passed, 1 skipped.

**Step 5: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(assemble): auto-compile PDF via latexmk + CLI integration"
```

---

## Task 3: VLM Critic for Figures (Feature C)

**Files:**
- Modify: `/home/fat/caill/PaperOrchestra/paper_orchestra/agents/plotting.py`

**Step 1: Add VLM critique function**

Add after the `_IMAGE_PROMPT` definition, before `_generate_via_code`:

```python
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
        # On VLM failure, pass the figure through (don't block on critique)
        return {"pass": True, "issues": [], "correctness": 3, "clarity": 3, "aesthetics": 3}
```

**Step 2: Update `_generate_via_code` to include VLM loop**

Replace the current `_generate_via_code` with a version that adds a VLM critique loop after successful PNG generation:

```python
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
```

**Step 3: Add the VLM fix prompt constant**

Add after `_FIX_PROMPT`:

```python
_VLM_FIX_PROMPT = """A visual quality reviewer found issues with your plotting script's output.

Your script:
```python
{code}
```

Issues found by the reviewer:
{issues}

Fix the script to address these issues. Output ONLY the corrected Python code. No commentary, no markdown fences."""
```

**Step 4: Also add VLM critique for Nano Banana images**

Update `_generate_one` to run VLM critique on Nano Banana output too:

```python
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
            # VLM critique on Nano Banana output (informational only — no re-generation for image model)
            if config.limits.vlm_critique_retries > 0:
                img_path = out_dir.parent / result.path
                critique = await _vlm_critique(img_path, fig_spec, config)
                if not critique.get("pass", True):
                    logger.warning("[plotting] %s: Nano Banana image failed VLM critique (%s), falling back to code-gen",
                                   fig_spec["name"], critique.get("issues", []))
                    # Fall through to code-gen
                else:
                    return result
            else:
                return result

    return await _generate_via_code(fig_spec, experimental_log, out_dir, config)
```

**Step 5: Verify import**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/python -c "from paper_orchestra.agents.plotting import plotting_node, _vlm_critique; print('ok')"
```

**Step 6: Run all tests**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest -v
```
Expected: 5 passed, 1 skipped.

**Step 7: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "feat(plotting): VLM critic loop for code-gen + Nano Banana quality check"
```

---

## Task 4: Update spec + final verification

**Files:**
- Modify: `/home/fat/caill/PaperOrchestra/docs/plans/paperorchestra-2026-04-16.spec.md`

**Step 1: Append new features to spec**

Append to the spec file:

```markdown

## 6. Multi-round Refinement (AgentReview-style) ✅

**来源**: 论文 PaperOrchestra Content Refinement Agent 的完整实现
**变更**:
- `refinement.py`: 循环最多 `refinement_rounds` 轮（默认 3）
- 每轮 critique → revise → 与上轮 score 比较
- 接受条件：total score 提升，或持平且无单轴回退
- 被拒绝时 revert 到 best_tex 并提前退出
- `review_feedback` 增加 `rounds_completed` 字段

## 7. PDF 自动编译 ✅

**来源**: MVP 产物只有 .tex，用户需手动 latexmk
**变更**:
- `assemble.py`: 新增 `compile_pdf(output_dir)` 函数，调用 `latexmk -pdf`
- `__main__.py`: write_outputs 后自动编译（受 `config.limits.compile_pdf` 控制）
- latexmk 不存在时 warning 跳过，不阻塞流程
- latexmk 非零退出但 PDF 存在时仍采用（常见于引用 warning）

## 8. VLM Critic 图质量闭环 ✅

**来源**: 论文 PaperOrchestra Plotting Agent 的 VLM critic 设计
**变更**:
- `plotting.py`: 新增 `_vlm_critique()` — 送 PNG + description 给 Gemini Vision 打分
- matplotlib code-gen: 生成 PNG 后调 VLM critique，不通过则把 issues 回喂 Gemini 重新生成代码
- Nano Banana: VLM critique 不通过则 fallback 到 code-gen
- 受 `config.limits.vlm_critique_retries` 控制（默认 1）
```

**Step 2: Run full test suite**

```bash
cd /home/fat/caill/PaperOrchestra && .venv/bin/pytest -v
```
Expected: 5 passed, 1 skipped.

**Step 3: Commit**

```bash
cd /home/fat/caill/PaperOrchestra && git add -A && git commit -m "docs: update spec with refinement/pdf/vlm features"
```

---

## Risks

1. **Multi-round refinement cost**: 3 rounds × ~16K output tokens × Claude = ~$1.5 extra per paper. Monitor with `rounds_completed` in reviews.json.
2. **VLM critique false negatives**: Gemini Vision might flag acceptable figures. The `pass` threshold (all axes ≥ 3) is conservative. Tune if needed.
3. **latexmk availability**: Not installed by default on all systems. The fallback (skip + warning) is safe. Could add `apt install texlive-latex-extra latexmk` to README.
4. **VLM critique on Nano Banana → fallback to code-gen**: If VLM rejects the AI-generated image, it falls back to matplotlib which may produce worse conceptual diagrams. Consider making this configurable.
