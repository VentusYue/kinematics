"""
Thin convenience wrapper for running the limit-cycle pipeline on Mamba checkpoints.

Defaults (can be overridden by CLI flags):
- env_name: coinrun
- ckpt_path: coinrun mamba checkpoint (provided by user)
- run_root: dev_gru/limit_cycle_runs_mamba
- arch_color_key: mamba (vivid orange #F18F01)

All flags are forwarded to `plot_gru_limit_cycle_gpt.py`'s argparse `main()`.
"""

import sys


DEFAULT_ENV = "coinrun"
DEFAULT_CKPT = "/root/logs/ppo/meta-rl-coinrun-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_121372672.tar"
DEFAULT_RUN_ROOT = "/root/backup/kinematics/dev_gru/limit_cycle_runs_mamba"
DEFAULT_ARCH_COLOR = "mamba"  # vivid orange #F18F01


def _ensure_flag(flag: str, value: str) -> None:
    if flag not in sys.argv:
        sys.argv += [flag, value]


def _ensure_bool_flag(flag: str) -> None:
    if flag not in sys.argv:
        sys.argv.append(flag)


def main() -> None:
    _ensure_flag("--env_name", DEFAULT_ENV)
    _ensure_flag("--ckpt_path", DEFAULT_CKPT)
    _ensure_flag("--run_root", DEFAULT_RUN_ROOT)
    _ensure_flag("--arch_color_key", DEFAULT_ARCH_COLOR)

    from plot_gru_limit_cycle_gpt import main as _main  # local import

    _main()


if __name__ == "__main__":
    main()

