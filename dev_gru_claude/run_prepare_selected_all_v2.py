#!/usr/bin/env python3
"""
Convenience wrapper to run `prepare_selected_panels_v2.py` with sane defaults.

Usage (ede env):
  python run_prepare_selected_all_v2.py --work_name 2026-01-28_selected_all_full_v7
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_name", type=str, default="", help="Name under selected_work/")
    ap.add_argument("--ede", action="store_true", help="Run through: conda run -n ede")
    args, rest = ap.parse_known_args()

    root = Path(__file__).resolve().parent
    cmd = [sys.executable, str(root / "prepare_selected_panels_v2.py")]
    if str(args.work_name).strip():
        cmd += ["--work_name", str(args.work_name)]
    cmd += rest

    if bool(args.ede):
        cmd = ["conda", "run", "-n", "ede"] + cmd

    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

