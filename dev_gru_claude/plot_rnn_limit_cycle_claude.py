"""
Thin wrapper: run limit-cycle pipeline with vanilla RNN recurrent core by default.

This script reuses the shared implementation in `plot_gru_limit_cycle_claude.py`.
"""

import sys


def _ensure_flag(flag: str, value: str) -> None:
    if flag in sys.argv:
        return
    sys.argv.extend([flag, value])


def main() -> None:
    _ensure_flag("--recurrent_type", "rnn")
    from plot_gru_limit_cycle_claude import main as _main

    _main()


if __name__ == "__main__":
    main()

