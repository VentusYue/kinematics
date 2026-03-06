import os
import sys
import json
import argparse
from typing import Any
from datetime import datetime

import numpy as np
import torch
import matplotlib

# Headless-safe backend (servers/CI)
matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

# Allow imports like `from level_replay...` when running from this folder.
sys.path.append("/root/backup/kinematics")

from plot_gru_limit_cycle_gpt import (  # noqa: E402
    rollout_collect_trial_hiddens,
    detect_limit_cycle,
    draw_trajectory_overlap,
)


def _parse_task_seeds(task_seeds: str | None, seed_start: int, seed_end: int) -> list[int]:
    if task_seeds is not None and str(task_seeds).strip() != "":
        parts = [p.strip() for p in str(task_seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if len(seeds) == 0:
            raise ValueError("--task_seeds provided but parsed empty list")
        return seeds
    if int(seed_end) <= int(seed_start):
        raise ValueError("Require seed_end > seed_start when using range mode")
    return list(range(int(seed_start), int(seed_end)))


def _default_out_root(*, ckpt_path: str, env_name: str) -> str:
    ckpt_stem = os.path.basename(ckpt_path).replace(".tar", "")
    run_stem = os.path.basename(os.path.dirname(ckpt_path)) or "run"
    return os.path.join(
        os.path.dirname(__file__),
        "gru_limit_cycle_tasks",
        str(env_name),
        str(run_stem),
        str(ckpt_stem),
    )


def plot_one_task_gru(
    *,
    ckpt_path: str,
    env_name: str,
    device: str,
    task_seed: int,
    meta_trials_per_task: int,
    meta_attach_task_id: bool,
    target_trial: int,
    max_env_steps: int,
    deterministic: bool,
    collect_all_trials: bool,
    pca_dim: int,
    min_period: int,
    max_period: int,
    close_factor: float,
    tail_steps: int,
    min_trial_steps: int,
    plot_alpha: float,
    output_root: str,
) -> dict[str, Any]:
    dev = torch.device(device)

    # Infer meta settings from ckpt if present (match plot_gru_limit_cycle_gpt.py)
    ckpt = torch.load(ckpt_path, map_location=dev)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if "meta_trials_per_task" in saved_args:
        meta_trials_per_task = int(saved_args["meta_trials_per_task"])
    if "meta_attach_task_id" in saved_args:
        meta_attach_task_id = bool(saved_args["meta_attach_task_id"])

    if int(target_trial) < 0:
        target_trial = int(meta_trials_per_task - 1)

    data = rollout_collect_trial_hiddens(
        ckpt_path=str(ckpt_path),
        env_name=str(env_name),
        device=dev,
        meta_trials_per_task=int(meta_trials_per_task),
        meta_attach_task_id=bool(meta_attach_task_id),
        task_seed=int(task_seed),
        target_trial=int(target_trial),
        max_env_steps=int(max_env_steps),
        deterministic=bool(deterministic),
        collect_all_trials=bool(collect_all_trials),
    )

    H = data["hidden"]
    steps_here = int(data.get("target_steps", H.shape[0]))

    det = detect_limit_cycle(
        H,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        tail_steps=int(tail_steps),
    )
    score = float(det.score) if np.isfinite(det.score) else float("inf")

    # Plot: handle very short rollouts gracefully (e.g., 0-1 steps).
    os.makedirs(output_root, exist_ok=True)
    ckpt_stem = os.path.basename(str(ckpt_path)).replace(".tar", "")
    suffix = "alltrials" if bool(collect_all_trials) else f"trial{int(target_trial)}"
    stem = f"limit_cycle_{env_name}_gru_task{int(task_seed)}_{suffix}_{ckpt_stem}_score{score:.3f}"
    out_png = os.path.join(output_root, f"{stem}.png")

    if H.ndim != 2 or H.shape[0] < 2 or H.shape[1] < 1:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.axis("off")
        ax.set_title(f"GRU limit cycle (env={env_name}, task={task_seed})")
        ax.text(
            0.01,
            0.65,
            f"Too few steps to plot trajectory.\nsteps={int(H.shape[0])}, hidden_dim={int(H.shape[1]) if H.ndim == 2 else '??'}",
            transform=ax.transAxes,
            fontsize=11,
            va="top",
        )
        ax.text(
            0.01,
            0.25,
            f"cycle_is_cycle={bool(det.is_cycle)}  period={det.period}  score={score:.3f}",
            transform=ax.transAxes,
            fontsize=11,
            va="top",
        )
        plt.tight_layout()
        plt.savefig(out_png, dpi=300)
        plt.close(fig)

        short = bool(steps_here < int(min_trial_steps))
        return {
            "env_name": str(env_name),
            "task_seed": int(task_seed),
            "ckpt_path": str(ckpt_path),
            "output_png": str(out_png),
            "pca_dim": int(pca_dim),
            "pca_dim_effective": 0,
            "plot_status": "too_few_steps",
            "collect_all_trials": bool(collect_all_trials),
            "meta_trials_per_task": int(meta_trials_per_task),
            "meta_attach_task_id": bool(meta_attach_task_id),
            "target_trial": int(target_trial),
            "steps": int(H.shape[0]) if hasattr(H, "shape") else 0,
            "target_steps": int(steps_here),
            "short_under_min_trial_steps": short,
            "min_trial_steps": int(min_trial_steps),
            "cycle_is_cycle": bool(det.is_cycle),
            "cycle_period": (-1 if det.period is None else int(det.period)),
            "cycle_score": float(score),
            "cycle_tail_steps": int(tail_steps),
            "cycle_min_period": int(min_period),
            "cycle_max_period": int(max_period),
            "cycle_close_factor": float(close_factor),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

    # PCA projection for plotting (auto-downgrade dim if not enough samples)
    requested_pca_dim = int(pca_dim)
    pca_dim_effective = int(min(requested_pca_dim, int(H.shape[0]), int(H.shape[1])))
    if pca_dim_effective < 2:
        pca_dim_effective = 2 if int(H.shape[0]) >= 2 and int(H.shape[1]) >= 2 else 1
    pca = PCA(n_components=int(min(max(pca_dim_effective, 1), int(H.shape[0]), int(H.shape[1]))))
    Z = pca.fit_transform(H)
    evr = pca.explained_variance_ratio_

    # Plot
    if int(pca.n_components_) == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        draw_trajectory_overlap(ax, Z[:, :2], color="blue", lw=1.0, alpha=float(plot_alpha))
        ax.scatter(Z[0, 0], Z[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
        ax.scatter(Z[-1, 0], Z[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
        ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
        ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"GRU limit cycle (env={env_name}, task={task_seed})")
        plt.tight_layout()
    else:
        fig = plt.figure(figsize=(15, 5))
        colors = ["blue", "red", "green"]
        pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
        for i, ((a, b), name) in enumerate(pairs, start=1):
            ax = fig.add_subplot(1, 3, i)
            draw_trajectory_overlap(ax, Z[:, [a, b]], color=colors[i - 1], lw=1.0, alpha=float(plot_alpha))
            ax.scatter(Z[0, a], Z[0, b], s=25, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
            ax.scatter(Z[-1, a], Z[-1, b], s=25, c="red", edgecolors="k", linewidths=0.5, zorder=3)
            ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
            ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"GRU limit cycle (env={env_name}, task={task_seed})", y=1.02)
        plt.tight_layout()

    plt.savefig(out_png, dpi=300)
    plt.close(fig)

    # Optional skip note (still saved, but logged as "short")
    short = bool(steps_here < int(min_trial_steps))

    metrics: dict[str, Any] = {
        "env_name": str(env_name),
        "task_seed": int(task_seed),
        "ckpt_path": str(ckpt_path),
        "output_png": str(out_png),
        "pca_dim": int(requested_pca_dim),
        "pca_dim_effective": int(pca.n_components_),
        "plot_status": "ok",
        "collect_all_trials": bool(collect_all_trials),
        "meta_trials_per_task": int(meta_trials_per_task),
        "meta_attach_task_id": bool(meta_attach_task_id),
        "target_trial": int(target_trial),
        "steps": int(H.shape[0]),
        "target_steps": int(steps_here),
        "short_under_min_trial_steps": short,
        "min_trial_steps": int(min_trial_steps),
        "cycle_is_cycle": bool(det.is_cycle),
        "cycle_period": (-1 if det.period is None else int(det.period)),
        "cycle_score": float(score),
        "cycle_tail_steps": int(tail_steps),
        "cycle_min_period": int(min_period),
        "cycle_max_period": int(max_period),
        "cycle_close_factor": float(close_factor),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch plot GRU limit cycles across multiple Procgen tasks (level seeds)."
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--meta_trials_per_task", type=int, default=10)
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True)
    parser.add_argument("--target_trial", type=int, default=-1, help="-1 means last trial.")
    parser.add_argument(
        "--collect_all_trials",
        action="store_true",
        default=False,
        help="If set, collect hidden states from ALL steps (all trials), not just target_trial.",
    )

    parser.add_argument("--task_seeds", type=str, default=None, help="Comma-separated list e.g. '0,1,2'.")
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=5)

    parser.add_argument("--max_env_steps", type=int, default=20000)
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--min_trial_steps", type=int, default=0, help="Only used for flagging in metrics (not skipping).")

    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300)
    parser.add_argument("--plot_alpha", type=float, default=0.15)

    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="If omitted, uses plot/gru_limit_cycle_tasks/<env>/<run>/<ckpt_stem>/",
    )
    args = parser.parse_args()

    out_root = str(args.output_root) if args.output_root is not None else _default_out_root(
        ckpt_path=str(args.ckpt_path),
        env_name=str(args.env_name),
    )
    os.makedirs(out_root, exist_ok=True)

    seeds = _parse_task_seeds(args.task_seeds, int(args.seed_start), int(args.seed_end))
    print(f"Output folder: {out_root}")
    print(f"Running {len(seeds)} tasks for env={args.env_name}: {seeds}")

    out_jsonl = os.path.join(out_root, "metrics.jsonl")
    with open(out_jsonl, "a") as f:
        for s in seeds:
            metrics = plot_one_task_gru(
                ckpt_path=str(args.ckpt_path),
                env_name=str(args.env_name),
                device=str(args.device),
                task_seed=int(s),
                meta_trials_per_task=int(args.meta_trials_per_task),
                meta_attach_task_id=bool(args.meta_attach_task_id),
                target_trial=int(args.target_trial),
                max_env_steps=int(args.max_env_steps),
                deterministic=bool(args.deterministic),
                collect_all_trials=bool(args.collect_all_trials),
                pca_dim=int(args.pca_dim),
                min_period=int(args.min_period),
                max_period=int(args.max_period),
                close_factor=float(args.close_factor),
                tail_steps=int(args.tail_steps),
                min_trial_steps=int(args.min_trial_steps),
                plot_alpha=float(args.plot_alpha),
                output_root=str(out_root),
            )
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"task={metrics['task_seed']} cycle={int(metrics['cycle_is_cycle'])} "
                f"period={metrics['cycle_period']} score={metrics['cycle_score']:.3f} -> {metrics['output_png']}"
            )

    print(f"Done. Metrics saved to: {out_jsonl}")


if __name__ == "__main__":
    main()

