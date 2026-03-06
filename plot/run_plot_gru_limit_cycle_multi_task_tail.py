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

# Optional progress bar (tqdm). If unavailable, we fall back to plain iteration.
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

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
        "gru_limit_cycle_tail_tasks",
        str(env_name),
        str(run_stem),
        str(ckpt_stem),
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )


def _parse_env_seeds(env_seeds: str | None, env_seed_start: int, env_seed_end: int) -> list[int]:
    if env_seeds is not None and str(env_seeds).strip() != "":
        parts = [p.strip() for p in str(env_seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if len(seeds) == 0:
            raise ValueError("--env_seeds provided but parsed empty list")
        return seeds
    if int(env_seed_end) <= int(env_seed_start):
        raise ValueError("Require env_seed_end > env_seed_start when using range mode")
    return list(range(int(env_seed_start), int(env_seed_end)))


def _action_stats(actions: np.ndarray) -> dict[str, Any]:
    if actions.ndim != 1 or actions.size == 0:
        return {
            "action_count": int(actions.size),
            "action_unique": 0,
            "action_entropy_nats": float("nan"),
        }
    vals, cnts = np.unique(actions, return_counts=True)
    p = cnts.astype(np.float64) / float(actions.size)
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    return {
        "action_count": int(actions.size),
        "action_unique": int(vals.size),
        "action_entropy_nats": ent,
        "action_hist": {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())},
    }


def _tail_slice(T: int, *, tail_frac: float, tail_steps: int | None) -> tuple[int, int]:
    if T <= 0:
        return 0, 0
    if tail_steps is not None and int(tail_steps) > 0:
        n = int(min(T, int(tail_steps)))
        return int(T - n), int(T)
    frac = float(tail_frac)
    frac = max(0.0, min(1.0, frac))
    n = int(max(1, int(np.ceil(frac * T))))
    n = int(min(T, n))
    return int(T - n), int(T)


def plot_one_task_gru_tail(
    *,
    ckpt_path: str,
    env_name: str,
    device: str,
    task_seed: int,
    env_seed: int,
    meta_trials_per_task: int,
    meta_attach_task_id: bool,
    target_trial: int,
    max_env_steps: int,
    deterministic: bool,
    collect_all_trials: bool,
    pca_dim: int,
    pca_fit: str,
    tail_frac: float,
    tail_steps_plot: int | None,
    min_period: int,
    max_period: int,
    close_factor: float,
    tail_steps_score: int,
    plot_alpha: float,
    output_root: str,
    save_npz: bool,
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
        env_seed=int(env_seed),
        target_trial=int(target_trial),
        max_env_steps=int(max_env_steps),
        deterministic=bool(deterministic),
        collect_all_trials=bool(collect_all_trials),
    )

    H = data["hidden"]
    actions = data.get("actions", np.asarray([], dtype=np.int64))
    steps_total = int(H.shape[0]) if isinstance(H, np.ndarray) and H.ndim == 2 else 0

    # Cycle detection (full + tail-only)
    det_full = detect_limit_cycle(
        H,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        tail_steps=int(tail_steps_score),
    )
    score_full = float(det_full.score) if np.isfinite(det_full.score) else float("inf")

    tail_start, tail_end = _tail_slice(steps_total, tail_frac=float(tail_frac), tail_steps=tail_steps_plot)
    H_tail = H[tail_start:tail_end] if steps_total > 0 else H
    det_tail = detect_limit_cycle(
        H_tail,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        tail_steps=int(min(int(tail_steps_score), max(10, int(H_tail.shape[0]) - 1))) if H_tail.ndim == 2 else int(tail_steps_score),
    )
    score_tail = float(det_tail.score) if np.isfinite(det_tail.score) else float("inf")

    # Output paths
    os.makedirs(output_root, exist_ok=True)
    ckpt_stem = os.path.basename(str(ckpt_path)).replace(".tar", "")
    suffix = "alltrials" if bool(collect_all_trials) else f"trial{int(target_trial)}"
    tail_tag = f"tail{int(round(100.0 * float(tail_end - tail_start) / max(1, steps_total)))}pct"
    stem = f"limit_cycle_{env_name}_gru_envseed{int(env_seed)}_task{int(task_seed)}_{suffix}_{tail_tag}_{ckpt_stem}"
    out_png = os.path.join(output_root, f"{stem}.png")
    out_npz = os.path.join(output_root, f"{stem}.npz")

    # Handle very short rollouts gracefully
    if not (isinstance(H, np.ndarray) and H.ndim == 2) or steps_total < 2 or int(H.shape[1]) < 1:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.axis("off")
        ax.set_title(f"GRU tail plot (env={env_name}, task={task_seed})")
        ax.text(
            0.01,
            0.65,
            f"Too few steps to plot trajectory.\nsteps={steps_total}, hidden_dim={int(H.shape[1]) if isinstance(H, np.ndarray) and H.ndim == 2 else '??'}",
            transform=ax.transAxes,
            fontsize=11,
            va="top",
        )
        ax.text(
            0.01,
            0.25,
            f"score_full={score_full:.3f}  score_tail={score_tail:.3f}",
            transform=ax.transAxes,
            fontsize=11,
            va="top",
        )
        plt.tight_layout()
        plt.savefig(out_png, dpi=300)
        plt.close(fig)

        metrics: dict[str, Any] = {
            "env_name": str(env_name),
            "task_seed": int(task_seed),
            "env_seed": int(env_seed),
            "ckpt_path": str(ckpt_path),
            "output_png": str(out_png),
            "plot_status": "too_few_steps",
            "collect_all_trials": bool(collect_all_trials),
            "meta_trials_per_task": int(meta_trials_per_task),
            "meta_attach_task_id": bool(meta_attach_task_id),
            "target_trial": int(target_trial),
            "steps_total": int(steps_total),
            "tail_start": int(tail_start),
            "tail_end": int(tail_end),
            "tail_frac": float(tail_frac),
            "tail_steps_plot": (None if tail_steps_plot is None else int(tail_steps_plot)),
            "score_full": float(score_full),
            "score_tail": float(score_tail),
            "cycle_full": {
                "is_cycle": bool(det_full.is_cycle),
                "period": (-1 if det_full.period is None else int(det_full.period)),
                "min_dist": float(det_full.min_dist),
                "step_scale": float(det_full.step_scale),
            },
            "cycle_tail": {
                "is_cycle": bool(det_tail.is_cycle),
                "period": (-1 if det_tail.period is None else int(det_tail.period)),
                "min_dist": float(det_tail.min_dist),
                "step_scale": float(det_tail.step_scale),
            },
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        metrics.update(_action_stats(np.asarray(actions, dtype=np.int64)))
        return metrics

    # PCA: fit on tail (default) or on full trajectory
    fit_on = str(pca_fit).lower().strip()
    fit_X = H_tail if fit_on == "tail" else H
    requested_pca_dim = int(pca_dim)
    pca_dim_effective = int(min(requested_pca_dim, int(fit_X.shape[0]), int(fit_X.shape[1])))
    if pca_dim_effective < 2:
        pca_dim_effective = 2 if int(fit_X.shape[0]) >= 2 and int(fit_X.shape[1]) >= 2 else 1
    pca = PCA(n_components=int(min(max(pca_dim_effective, 1), int(fit_X.shape[0]), int(fit_X.shape[1]))))
    pca.fit(fit_X)

    Z_tail = pca.transform(H_tail)
    evr = pca.explained_variance_ratio_

    # Plot only tail segment
    if int(pca.n_components_) == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        draw_trajectory_overlap(ax, Z_tail[:, :2], color="blue", lw=1.0, alpha=float(plot_alpha))
        ax.scatter(
            Z_tail[0, 0],
            Z_tail[0, 1],
            s=30,
            c="lime",
            edgecolors="k",
            linewidths=0.5,
            zorder=3,
            label="tail-start",
        )
        ax.scatter(
            Z_tail[-1, 0],
            Z_tail[-1, 1],
            s=30,
            c="red",
            edgecolors="k",
            linewidths=0.5,
            zorder=3,
            label="tail-end",
        )
        ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
        ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(
            f"GRU tail ({tail_tag}, env={env_name}, task={task_seed})\n"
            f"score_tail={score_tail:.3f} (full={score_full:.3f})"
        )
        plt.tight_layout()
    else:
        fig = plt.figure(figsize=(15, 5))
        colors = ["blue", "red", "green"]
        pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
        for i, ((a, b), name) in enumerate(pairs, start=1):
            ax = fig.add_subplot(1, 3, i)
            draw_trajectory_overlap(ax, Z_tail[:, [a, b]], color=colors[i - 1], lw=1.0, alpha=float(plot_alpha))
            ax.scatter(Z_tail[0, a], Z_tail[0, b], s=25, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
            ax.scatter(Z_tail[-1, a], Z_tail[-1, b], s=25, c="red", edgecolors="k", linewidths=0.5, zorder=3)
            ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
            ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)
        fig.suptitle(
            f"GRU tail ({tail_tag}, env={env_name}, task={task_seed})  score_tail={score_tail:.3f} (full={score_full:.3f})",
            y=1.02,
        )
        plt.tight_layout()

    plt.savefig(out_png, dpi=300)
    plt.close(fig)

    # Extra debug stats on tail dynamics
    diffs_full = np.diff(H, axis=0)
    diffs_tail = np.diff(H_tail, axis=0) if int(H_tail.shape[0]) >= 2 else np.zeros((0, H.shape[1]), dtype=H.dtype)
    step_norms_full = np.linalg.norm(diffs_full, axis=1) if diffs_full.size else np.asarray([], dtype=np.float64)
    step_norms_tail = np.linalg.norm(diffs_tail, axis=1) if diffs_tail.size else np.asarray([], dtype=np.float64)
    tail_std = float(np.mean(np.std(H_tail, axis=0))) if int(H_tail.shape[0]) > 1 else 0.0

    metrics = {
        "env_name": str(env_name),
        "task_seed": int(task_seed),
        "env_seed": int(env_seed),
        "ckpt_path": str(ckpt_path),
        "output_png": str(out_png),
        "output_npz": (str(out_npz) if bool(save_npz) else None),
        "plot_status": "ok",
        "collect_all_trials": bool(collect_all_trials),
        "meta_trials_per_task": int(meta_trials_per_task),
        "meta_attach_task_id": bool(meta_attach_task_id),
        "target_trial": int(target_trial),
        "steps_total": int(steps_total),
        "tail_start": int(tail_start),
        "tail_end": int(tail_end),
        "tail_len": int(tail_end - tail_start),
        "tail_frac": float(tail_frac),
        "tail_steps_plot": (None if tail_steps_plot is None else int(tail_steps_plot)),
        "tail_steps_score": int(tail_steps_score),
        "pca_fit": str(fit_on),
        "pca_dim": int(requested_pca_dim),
        "pca_dim_effective": int(pca.n_components_),
        "pca_evr": [float(x) for x in evr.tolist()],
        "score_full": float(score_full),
        "score_tail": float(score_tail),
        "cycle_full": {
            "is_cycle": bool(det_full.is_cycle),
            "period": (-1 if det_full.period is None else int(det_full.period)),
            "min_dist": float(det_full.min_dist),
            "step_scale": float(det_full.step_scale),
        },
        "cycle_tail": {
            "is_cycle": bool(det_tail.is_cycle),
            "period": (-1 if det_tail.period is None else int(det_tail.period)),
            "min_dist": float(det_tail.min_dist),
            "step_scale": float(det_tail.step_scale),
        },
        "debug": {
            "tail_std_mean": float(tail_std),
            "step_norm_full_median": float(np.median(step_norms_full)) if step_norms_full.size else float("nan"),
            "step_norm_full_mean": float(np.mean(step_norms_full)) if step_norms_full.size else float("nan"),
            "step_norm_tail_median": float(np.median(step_norms_tail)) if step_norms_tail.size else float("nan"),
            "step_norm_tail_mean": float(np.mean(step_norms_tail)) if step_norms_tail.size else float("nan"),
        },
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    metrics.update(_action_stats(np.asarray(actions, dtype=np.int64)))

    if bool(save_npz):
        np.savez_compressed(
            out_npz,
            hidden=H,
            hidden_tail=H_tail,
            pca_components=pca.components_,
            pca_explained_variance_ratio=evr,
            pca_mean=pca.mean_,
            z_tail=Z_tail,
            env_name=str(env_name),
            task_seed=int(task_seed),
            env_seed=int(env_seed),
            target_trial=int(target_trial),
            tail_start=int(tail_start),
            tail_end=int(tail_end),
            score_full=float(score_full),
            score_tail=float(score_tail),
            cycle_full_is_cycle=bool(det_full.is_cycle),
            cycle_full_period=(-1 if det_full.period is None else int(det_full.period)),
            cycle_full_score=float(score_full),
            cycle_tail_is_cycle=bool(det_tail.is_cycle),
            cycle_tail_period=(-1 if det_tail.period is None else int(det_tail.period)),
            cycle_tail_score=float(score_tail),
            actions=np.asarray(actions, dtype=np.int64),
            trial_boundaries=np.asarray(data.get("trial_boundaries", []), dtype=np.int64),
            collect_all_trials=bool(collect_all_trials),
        )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch plot GRU limit cycles: only plot the last tail segment per task.")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--meta_trials_per_task", type=int, default=10)
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True)
    parser.add_argument("--target_trial", type=int, default=-1, help="-1 means last trial.")
    parser.add_argument("--collect_all_trials", action="store_true", default=False)

    parser.add_argument("--task_seeds", type=str, default=None)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=10)

    parser.add_argument("--max_env_steps", type=int, default=20000)
    parser.add_argument("--deterministic", action="store_true", default=True)

    # Env RNG seed(s): keep task fixed, vary env RNG.
    parser.add_argument("--env_seeds", type=str, default=None, help="Comma-separated env RNG seeds, e.g. '0,1,2'.")
    parser.add_argument("--env_seed_start", type=int, default=0)
    parser.add_argument("--env_seed_end", type=int, default=1)

    # Tail plotting controls
    parser.add_argument("--tail_frac", type=float, default=0.2, help="Plot last tail_frac of the trajectory.")
    parser.add_argument(
        "--tail_steps_plot",
        type=int,
        default=0,
        help="If >0, overrides tail_frac and plots last N steps.",
    )

    # PCA and cycle scoring
    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--pca_fit", type=str, default="tail", choices=["tail", "full"])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps_score", type=int, default=300, help="Tail window size for cycle scoring.")

    # Plot style / outputs
    parser.add_argument("--plot_alpha", type=float, default=0.15)
    parser.add_argument("--save_npz", type=int, default=1)
    parser.add_argument("--progress", type=int, default=1)
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="If omitted, uses plot/gru_limit_cycle_tail_tasks/<env>/<run>/<ckpt_stem>/<timestamp>/",
    )

    args = parser.parse_args()

    out_root = (
        str(args.output_root)
        if args.output_root is not None
        else _default_out_root(ckpt_path=str(args.ckpt_path), env_name=str(args.env_name))
    )
    os.makedirs(out_root, exist_ok=True)

    seeds = _parse_task_seeds(args.task_seeds, int(args.seed_start), int(args.seed_end))
    env_seeds = _parse_env_seeds(args.env_seeds, int(args.env_seed_start), int(args.env_seed_end))
    print(f"Output folder: {out_root}")
    print(f"Running {len(seeds)} tasks × {len(env_seeds)} env_seeds for env={args.env_name}")

    use_pbar = bool(int(getattr(args, "progress", 1)) != 0 and tqdm is not None)
    pbar = None
    if use_pbar:
        pbar = tqdm(total=len(env_seeds) * len(seeds), desc="plot tail tasks", unit="job")  # type: ignore[assignment]

    tail_steps_plot = None if int(args.tail_steps_plot) <= 0 else int(args.tail_steps_plot)
    for env_seed in env_seeds:
        subdir = os.path.join(out_root, f"env_seed_{int(env_seed)}")
        os.makedirs(subdir, exist_ok=True)
        out_jsonl = os.path.join(subdir, "metrics.jsonl")
        with open(out_jsonl, "a") as f:
            for task_seed in seeds:
                metrics = plot_one_task_gru_tail(
                    ckpt_path=str(args.ckpt_path),
                    env_name=str(args.env_name),
                    device=str(args.device),
                    task_seed=int(task_seed),
                    env_seed=int(env_seed),
                    meta_trials_per_task=int(args.meta_trials_per_task),
                    meta_attach_task_id=bool(args.meta_attach_task_id),
                    target_trial=int(args.target_trial),
                    max_env_steps=int(args.max_env_steps),
                    deterministic=bool(args.deterministic),
                    collect_all_trials=bool(args.collect_all_trials),
                    pca_dim=int(args.pca_dim),
                    pca_fit=str(args.pca_fit),
                    tail_frac=float(args.tail_frac),
                    tail_steps_plot=tail_steps_plot,
                    min_period=int(args.min_period),
                    max_period=int(args.max_period),
                    close_factor=float(args.close_factor),
                    tail_steps_score=int(args.tail_steps_score),
                    plot_alpha=float(args.plot_alpha),
                    output_root=str(subdir),
                    save_npz=bool(int(args.save_npz) != 0),
                )
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                f.flush()

                msg = (
                    f"env_seed={metrics['env_seed']} task={metrics['task_seed']} "
                    f"tail_len={metrics.get('tail_len', None)} "
                    f"score_tail={metrics.get('score_tail', float('nan')):.3f} "
                    f"(full={metrics.get('score_full', float('nan')):.3f})"
                )
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix_str(msg)
                else:
                    print(msg + f" -> {metrics['output_png']}")

    if pbar is not None:
        pbar.close()

    print(f"Done. Metrics saved under: {out_root}")


if __name__ == "__main__":
    main()

