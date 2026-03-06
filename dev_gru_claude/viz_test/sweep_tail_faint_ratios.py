"""
Sweep faint/tail rendering ratios for phase portraits.

Usage (recommended):
  conda run -n ede python viz_test/sweep_tail_faint_ratios.py \
    --task_dir /path/to/.../tasks/seed_416 \
    --task_dir /path/to/.../tasks/seed_149 \
    --out_root viz_test/tail_faint_sweep
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np


def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


@dataclass(frozen=True)
class SweepCfg:
    lw_faint: float
    alpha_faint: float


def _load_task_npz(task_dir: str) -> tuple[dict, dict]:
    tail_p = os.path.join(task_dir, "trace_tail.npz")
    full_p = os.path.join(task_dir, "trace_full.npz")
    if not os.path.exists(tail_p):
        raise FileNotFoundError(f"Missing trace_tail.npz in {task_dir}")
    if not os.path.exists(full_p):
        raise FileNotFoundError(f"Missing trace_full.npz in {task_dir}")
    tail = dict(np.load(tail_p, allow_pickle=True))
    full = dict(np.load(full_p, allow_pickle=True))
    return tail, full


def _make_grid(
    *,
    out_png: str,
    Z2: np.ndarray,
    trial_boundaries: np.ndarray,
    tail_start: int,
    total_steps: int,
    seed: int,
    tail_color: str,
    cycle_color: str,
    scheme_name: str,
    combos: list[SweepCfg],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_gru_limit_cycle_claude import draw_phase_portrait

    n = len(combos)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.6, nrow * 3.2))
    axes = np.asarray(axes).reshape(-1)

    for ax in axes[n:]:
        ax.axis("off")

    for i, cfg in enumerate(combos):
        ax = axes[i]
        draw_phase_portrait(
            ax,
            Z2,
            trial_boundaries=trial_boundaries,
            tail_start=int(tail_start),
            total_steps=int(total_steps),
            seed=int(seed),
            lw_faint=float(cfg.lw_faint),
            alpha_faint=float(cfg.alpha_faint),
            lw_ring=1.6,
            alpha_ring=0.9,
            jitter_frac=0.015,
            show_labels=False,
            title="",
            color_tail=tail_color,
            color_cycle=cycle_color,
        )
        ax.text(
            0.02,
            0.98,
            f"{scheme_name}\nα={cfg.alpha_faint:.2f}, lw={cfg.lw_faint:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"),
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    # Make sure we can import `plot_gru_limit_cycle_claude.py` when executed from anywhere.
    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    p = argparse.ArgumentParser()
    p.add_argument("--task_dir", action="append", required=True, help="Path to tasks/seed_xxx directory.")
    p.add_argument("--out_root", type=str, default="viz_test/tail_faint_sweep", help="Output root directory.")
    args = p.parse_args()

    # A small sweep that gives visibly different results.
    combos = [
        SweepCfg(lw_faint=0.45, alpha_faint=0.35),
        SweepCfg(lw_faint=0.50, alpha_faint=0.40),
        SweepCfg(lw_faint=0.55, alpha_faint=0.45),
        SweepCfg(lw_faint=0.50, alpha_faint=0.50),
        SweepCfg(lw_faint=0.60, alpha_faint=0.55),
        SweepCfg(lw_faint=0.70, alpha_faint=0.55),
        SweepCfg(lw_faint=0.60, alpha_faint=0.60),
        SweepCfg(lw_faint=0.75, alpha_faint=0.60),
        SweepCfg(lw_faint=0.80, alpha_faint=0.65),
    ]

    from sklearn.decomposition import PCA

    from plot_gru_limit_cycle_claude import get_color_scheme

    out_root = _ensure_dir(str(args.out_root))

    for task_dir in args.task_dir:
        tail, full = _load_task_npz(task_dir)
        env_name = str(tail.get("env_name", full.get("env_name", "unknown")))
        seed = int(tail.get("level_seed", full.get("level_seed", -1)))

        H_tail = np.asarray(tail["hidden_tail"], dtype=np.float32)
        H_full = np.asarray(full["hidden"], dtype=np.float32)
        trial_boundaries = np.asarray(full.get("trial_boundaries", []), dtype=np.int64)

        tail_start = int(H_full.shape[0] - H_tail.shape[0])
        total_steps = int(H_full.shape[0])

        pca = PCA(n_components=2)
        Z2 = pca.fit_transform(H_tail).astype(np.float32, copy=False)

        out_dir = _ensure_dir(os.path.join(out_root, env_name, f"seed_{seed}"))

        # Four schemes (you can compare cross-model palette choices on the same geometry).
        schemes = [
            ("gru", "default"),
            ("mamba", "default"),
            ("rnn", "default"),
            ("rnn", "green"),
        ]

        for rtype, variant in schemes:
            tail_c, cycle_c, scheme_name = get_color_scheme(rtype, variant=variant)
            out_png = os.path.join(out_dir, f"sweep_{scheme_name}.png")
            _make_grid(
                out_png=out_png,
                Z2=Z2,
                trial_boundaries=trial_boundaries,
                tail_start=tail_start,
                total_steps=total_steps,
                seed=seed,
                tail_color=tail_c,
                cycle_color=cycle_c,
                scheme_name=scheme_name,
                combos=combos,
            )

        # Also dump a tiny readme for quick reference.
        with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(f"env={env_name}\nseed={seed}\n")
            f.write(f"task_dir={os.path.abspath(task_dir)}\n")
            f.write("Generated sweep PNGs:\n")
            f.write("- sweep_steelblue.png (gru)\n")
            f.write("- sweep_orange.png (mamba)\n")
            f.write("- sweep_magenta.png (rnn default)\n")
            f.write("- sweep_green.png (rnn green)\n")


if __name__ == "__main__":
    main()

