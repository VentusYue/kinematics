"""
Thin wrapper: run limit-cycle pipeline with Mamba recurrent core by default.

This script intentionally reuses the shared implementation in
`plot_gru_limit_cycle_claude.py` to keep behavior identical across GRU/Mamba.
"""

import sys


def _ensure_flag(flag: str, value: str) -> None:
    if flag in sys.argv:
        return
    sys.argv.extend([flag, value])


def main() -> None:
    # Default to Mamba unless explicitly overridden.
    _ensure_flag("--recurrent_type", "mamba")
    # Keep the shared behavior (including reading ckpt args to override when present).
    from plot_gru_limit_cycle_claude import main as _main

    _main()


if __name__ == "__main__":
    main()

