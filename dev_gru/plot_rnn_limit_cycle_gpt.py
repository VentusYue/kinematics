"""
Thin convenience wrapper for running the limit-cycle pipeline on vanilla RNN checkpoints.

Defaults (can be overridden by CLI flags):
- env_name: coinrun
- ckpt_path: coinrun rnn checkpoint (provided by user)
- run_root: dev_gru/limit_cycle_runs_rnn
- arch_color_key: rnn (dark magenta #A23B72)
  Alternative: rnn_green (sea green #2E8B57)

All flags are forwarded to `plot_gru_limit_cycle_gpt.py`'s argparse `main()`.
"""

import sys


DEFAULT_ENV = "coinrun"
DEFAULT_CKPT = "/root/logs/ppo/meta-rl-coinrun-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_193331200.tar"
DEFAULT_RUN_ROOT = "/root/backup/kinematics/dev_gru/limit_cycle_runs_rnn"
DEFAULT_ARCH_COLOR = "rnn"  # dark magenta #A23B72 (or use "rnn_green" for #2E8B57)


def _ensure_flag(flag: str, value: str) -> None:
    if flag not in sys.argv:
        sys.argv += [flag, value]


def main() -> None:
    _ensure_flag("--env_name", DEFAULT_ENV)
    _ensure_flag("--ckpt_path", DEFAULT_CKPT)
    _ensure_flag("--run_root", DEFAULT_RUN_ROOT)
    _ensure_flag("--arch_color_key", DEFAULT_ARCH_COLOR)

    from plot_gru_limit_cycle_gpt import main as _main  # local import

    _main()


if __name__ == "__main__":
    main()

