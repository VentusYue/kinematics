#!/usr/bin/env python3
"""
One-click runner for preparing ALL images under `selected/`.

This is a thin wrapper around `prepare_selected_panels.py` with defaults tuned
for your latest requested figure style:
- Re-render phase portraits (axis arrowheads + minimal ticks + "0,0" inside)
- For each (arch, env), pick 3 seeds and generate a dense 2x3 panel:
    row 1: env
    row 2: phase (limit cycle)
- Inset legend image at top.

Usage (recommended):
  conda run -n ede python run_prepare_selected_all.py

Optional:
  --work_name NAME
  --work_root DIR
  --panel_font_path /path/to/Calibri.ttf
  --panel_seeds_per_group 3

Anything after `--` is forwarded to `prepare_selected_panels.py` unchanged:
  conda run -n ede python run_prepare_selected_all.py -- --panel_dpi 300
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", type=str, default="selected_work")
    ap.add_argument("--work_name", type=str, default="")
    ap.add_argument("--panel_font_path", type=str, default="")
    ap.add_argument("--panel_seeds_per_group", type=int, default=3)
    ap.add_argument(
        "--legend_png",
        type=str,
        default="limit_cycle_runs/gru/coinrun/2026-01-28_152554_step/legend.png",
    )
    ap.add_argument(
        "forward",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to prepare_selected_panels.py (prefix with `--`).",
    )
    args = ap.parse_args(argv)

    # Import here so running `-h` is fast.
    from prepare_selected_panels import main as prepare_main  # type: ignore

    work_name = str(args.work_name).strip() or datetime.now().strftime("%Y-%m-%d_%H%M%S_selected_all")

    forwarded = list(args.forward or [])
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    cmd = [
        "--selected_dir",
        "selected",
        "--limit_cycle_runs",
        "limit_cycle_runs",
        "--work_root",
        str(args.work_root),
        "--work_name",
        work_name,
        "--panel_seeds_per_group",
        str(int(args.panel_seeds_per_group)),
        "--panel_legend_png",
        str(args.legend_png),
    ]
    if str(args.panel_font_path).strip():
        cmd += ["--panel_font_path", str(args.panel_font_path)]

    cmd += forwarded

    # Ensure we run from this folder so relative paths work as intended.
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    return int(prepare_main(cmd))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

