"""CLI: python -m paper_orchestra run --input INPUT.md --out OUTDIR"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from paper_orchestra.agents.assemble import write_outputs
from paper_orchestra.config import load_config
from paper_orchestra.graph import build_graph
from paper_orchestra.parser import parse_input


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        stream=sys.stderr,
    )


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


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(prog="paper_orchestra")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run the full pipeline")
    run_p.add_argument("--input", type=Path, required=True)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--config", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "run":
        asyncio.run(_run(args.input, args.out, args.config))


if __name__ == "__main__":
    main()
