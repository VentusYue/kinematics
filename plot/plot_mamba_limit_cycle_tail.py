import os
import sys
import json
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

# Allow imports like `from level_replay...`
sys.path.append("/root/backup/kinematics")

from level_replay.model import Policy
from level_replay.envs import make_lr_venv


def build_recurrent_policy(args, envs, device):
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n

    recurrent_type = getattr(args, "recurrent_type", "gru")
    base_kwargs = dict(
        recurrent=True,
        hidden_size=args.hidden_size,
        recurrent_type=recurrent_type,
    )

    if recurrent_type == "mamba":
        base_kwargs.update(
            mamba_d_state=getattr(args, "mamba_d_state", 4),
            mamba_d_conv=getattr(args, "mamba_d_conv", 4),
            mamba_n_layers=getattr(args, "mamba_n_layers", 1),
            mamba_dt_min=getattr(args, "mamba_dt_min", 1e-3),
            mamba_dt_max=getattr(args, "mamba_dt_max", 1e-1),
        )

    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs=base_kwargs,
    )
    actor_critic.to(device)
    return actor_critic


def draw_trajectory_overlap(ax, XY: np.ndarray, *, color: str, alpha: float = 0.15, lw: float = 1.0):
    """
    Draw with fixed color and low alpha; overlaps become darker.
    """
    if XY.shape[0] < 2:
        return
    for i in range(XY.shape[0] - 1):
        ax.plot(
            [XY[i, 0], XY[i + 1, 0]],
            [XY[i, 1], XY[i + 1, 1]],
            color=color,
            alpha=float(alpha),
            linewidth=float(lw),
            solid_capstyle="round",
        )
    ax.autoscale()


def draw_trajectory_time_colored(
    ax,
    XY: np.ndarray,
    *,
    cmap: str = "viridis",
    lw: float = 1.25,
    alpha: float = 0.9,
):
    """
    Draw a 2D trajectory colored by time (later steps are warmer).
    Useful for tail-only trajectories where direction matters.
    """
    if XY.shape[0] < 2:
        return
    segments = np.stack([XY[:-1], XY[1:]], axis=1)  # (T-1, 2, 2)
    t = np.linspace(0.0, 1.0, num=segments.shape[0], dtype=np.float32)
    lc = LineCollection(segments, cmap=str(cmap))
    lc.set_array(t)
    lc.set_linewidth(float(lw))
    lc.set_alpha(float(alpha))
    ax.add_collection(lc)
    ax.autoscale()


@dataclass(frozen=True)
class CycleDebug:
    best_period: int | None
    best_mean_dist: float
    step_scale: float
    score: float
    is_cycle: bool


def _tail_slice(X: np.ndarray, *, tail_frac: float, tail_steps: int | None) -> Tuple[np.ndarray, int]:
    T = int(X.shape[0])
    if tail_steps is not None and int(tail_steps) > 0:
        k = int(min(T, int(tail_steps)))
    else:
        frac = float(tail_frac)
        frac = max(0.0, min(1.0, frac))
        k = int(max(1, round(T * frac)))
    return X[-k:], k


def compute_cycle_debug(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
    min_tail_step_scale: float = 1e-3,
    min_tail_std: float = 1e-3,
) -> CycleDebug:
    """
    Simple periodicity heuristic on X (tail segment already applied):
    score(lag) = mean(||x_t - x_{t-lag}||) / step_scale
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 3):
        return CycleDebug(None, float("inf"), float("nan"), float("inf"), False)

    # Compute dynamics scale and reject degenerate "fixed point" tails
    diffs = np.diff(X, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1) if diffs.size else np.asarray([])
    step_scale = float(np.median(step_norms)) if step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale) or step_scale <= 0:
        step_scale = float(np.mean(step_norms)) if step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale):
        step_scale = 0.0

    tail_std_mean = float(np.mean(np.std(X, axis=0))) if X.shape[0] > 1 else 0.0
    if float(step_scale) < float(min_tail_step_scale) or float(tail_std_mean) < float(min_tail_std):
        return CycleDebug(None, float("inf"), float(step_scale), float("inf"), False)

    T = int(X.shape[0])
    max_period = int(min(int(max_period), T - 2))
    min_period = int(max(1, int(min_period)))
    if max_period <= min_period:
        return CycleDebug(None, float("inf"), step_scale, float("inf"), False)

    best_lag: int | None = None
    best_mean = float("inf")
    for lag in range(min_period, max_period + 1):
        a = X[lag:]
        b = X[:-lag]
        if a.shape[0] < 3:
            continue
        mean_dist = float(np.mean(np.linalg.norm(a - b, axis=1)))
        if mean_dist < best_mean:
            best_mean = mean_dist
            best_lag = int(lag)

    if best_lag is None or not np.isfinite(best_mean):
        return CycleDebug(None, float("inf"), step_scale, float("inf"), False)

    denom = float(step_scale) if np.isfinite(step_scale) and step_scale > 0 else 1e-8
    score = float(best_mean / denom)
    is_cycle = bool(np.isfinite(score) and score <= float(close_factor))
    return CycleDebug(best_lag, float(best_mean), float(step_scale), float(score), bool(is_cycle))


def plot_one_task_tail(
    *,
    model_path: str,
    env_name: str,
    num_steps: int,
    device: str,
    task_seed: int,
    env_seed: int,
    distribution_mode: str,
    paint_vel_info: bool,
    use_sequential_levels: bool,
    no_ret_normalization: bool,
    output_root: str,
    tail_frac: float = 0.2,
    tail_steps: int | None = None,
    tail_after_last_done: bool = True,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
    plot_alpha: float = 0.15,
    plot_mode: str = "time",
    plot_cmap: str = "viridis",
    save_npz: bool = True,
    min_tail_step_scale: float = 1e-3,
    min_tail_std: float = 1e-3,
) -> Dict[str, Any]:
    """
    Collect full hidden trajectory (num_steps), but ONLY plot/debug the tail segment
    (last tail_frac or last tail_steps).
    """
    os.makedirs(output_root, exist_ok=True)
    dev = torch.device(device)

    ckpt = torch.load(model_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    class _Args:
        pass

    args = _Args()
    args.env_name = env_name
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    args.recurrent_type = str(saved_args.get("recurrent_type", "mamba"))
    args.mamba_d_state = int(saved_args.get("mamba_d_state", 16))
    args.mamba_d_conv = int(saved_args.get("mamba_d_conv", 4))
    args.mamba_n_layers = int(saved_args.get("mamba_n_layers", 1))
    args.mamba_dt_min = float(saved_args.get("mamba_dt_min", 1e-3))
    args.mamba_dt_max = float(saved_args.get("mamba_dt_max", 1e-1))
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[int(env_seed)],
        device=dev,
        num_levels=1,
        start_level=int(task_seed),
        no_ret_normalization=bool(no_ret_normalization),
        distribution_mode=str(distribution_mode),
        paint_vel_info=bool(paint_vel_info),
        use_sequential_levels=bool(use_sequential_levels),
        level_sampler_args=None,
    )

    actor_critic = build_recurrent_policy(args, envs, dev)
    actor_critic.load_state_dict(ckpt["model_state_dict"])
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=dev)
    masks = torch.zeros(1, 1, device=dev)

    hidden: List[np.ndarray] = []
    dones: List[bool] = []
    for _ in range(int(num_steps)):
        with torch.no_grad():
            _v, action, _lp, rnn_h = actor_critic.act(obs, rnn_h, masks, deterministic=True)
        hidden.append(rnn_h[0].detach().cpu().numpy())
        obs, _r, done, _info = envs.step(action)
        dones.append(bool(done[0]))
        masks = torch.tensor([[0.0] if done[0] else [1.0]], device=dev, dtype=torch.float32)

    try:
        envs.close()
    except Exception:
        pass

    H_full = np.asarray(hidden, dtype=np.float32)
    done_full = np.asarray(dones, dtype=np.int64)  # (T,)

    # Select tail window
    H_tail0, used_tail0 = _tail_slice(H_full, tail_frac=float(tail_frac), tail_steps=tail_steps)
    start0 = int(H_full.shape[0] - used_tail0)
    done_tail0 = done_full[start0:]

    # Optionally cut to a continuous segment AFTER the last done in the tail window
    if bool(tail_after_last_done) and done_tail0.size > 0 and int(np.any(done_tail0 != 0)):
        last_done_rel = int(np.max(np.nonzero(done_tail0 != 0)[0]))
        cut = int(last_done_rel + 1)
        H_tail = H_tail0[cut:]
        done_tail = done_tail0[cut:]
    else:
        H_tail = H_tail0
        done_tail = done_tail0
    used_tail = int(H_tail.shape[0])

    # Basic stats
    full_step = np.linalg.norm(np.diff(H_full, axis=0), axis=1) if H_full.shape[0] > 1 else np.asarray([])
    tail_step = np.linalg.norm(np.diff(H_tail, axis=0), axis=1) if H_tail.shape[0] > 1 else np.asarray([])

    cycle = compute_cycle_debug(
        H_tail,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        min_tail_step_scale=float(min_tail_step_scale),
        min_tail_std=float(min_tail_std),
    )

    # PCA on tail only
    pca = PCA(n_components=3)
    Z = pca.fit_transform(H_tail)
    evr = pca.explained_variance_ratio_

    # Plot tail only
    fig = plt.figure(figsize=(15, 5))
    colors = ["blue", "red", "green"]
    pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
    for i, ((a, b), title) in enumerate(pairs, start=1):
        ax = fig.add_subplot(1, 3, i)
        XY = Z[:, [a, b]]
        if str(plot_mode) == "time":
            draw_trajectory_time_colored(ax, XY, cmap=str(plot_cmap), lw=1.25, alpha=0.9)
        else:
            draw_trajectory_overlap(ax, XY, color=colors[i - 1], alpha=float(plot_alpha), lw=1.0)
        ax.scatter(XY[0, 0], XY[0, 1], s=28, c="white", edgecolors="k", linewidths=0.8, zorder=3)
        ax.scatter(XY[-1, 0], XY[-1, 1], s=34, c="red", edgecolors="k", linewidths=0.8, zorder=3)
        ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
        ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(
        f"mamba tail traj (env={env_name}, task={task_seed}, steps={num_steps}, tail={used_tail})",
        y=1.02,
    )
    plt.tight_layout()

    ckpt_stem = os.path.basename(model_path).replace(".tar", "")
    run_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
    tail_tag = f"tail{used_tail}"
    stem = f"limit_cycle_tail_{env_name}_{args.recurrent_type}_task{task_seed}_{tail_tag}_{run_name}"
    out_png = os.path.join(output_root, f"{stem}.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Extra PCA-space stats for selection
    z_d = np.linalg.norm(np.diff(Z, axis=0), axis=1) if Z.shape[0] > 1 else np.asarray([])
    radius_01 = np.linalg.norm(Z[:, :2], axis=1)

    metrics: Dict[str, Any] = dict(
        env_name=str(env_name),
        task_seed=int(task_seed),
        env_seed=int(env_seed),
        model_path=str(model_path),
        ckpt_stem=str(ckpt_stem),
        run_name=str(run_name),
        recurrent_type=str(args.recurrent_type),
        num_steps=int(num_steps),
        tail_frac=float(tail_frac),
        tail_steps=int(tail_steps) if tail_steps is not None else None,
        used_tail_steps=int(used_tail),
        tail_after_last_done=bool(tail_after_last_done),
        # done stats
        num_dones_total=int(np.sum(done_full != 0)),
        tail_num_dones=int(np.sum(done_tail0 != 0)),
        hidden_dim=int(H_full.shape[1]),
        out_png=str(out_png),
        pca_explained_variance_ratio=[float(x) for x in evr.tolist()],
        # Full hidden step stats
        full_step_median=float(np.median(full_step)) if full_step.size else float("nan"),
        full_step_mean=float(np.mean(full_step)) if full_step.size else float("nan"),
        full_step_std=float(np.std(full_step)) if full_step.size else float("nan"),
        # Tail hidden step stats
        tail_step_median=float(np.median(tail_step)) if tail_step.size else float("nan"),
        tail_step_mean=float(np.mean(tail_step)) if tail_step.size else float("nan"),
        tail_step_std=float(np.std(tail_step)) if tail_step.size else float("nan"),
        tail_hidden_std_mean=float(np.mean(np.std(H_tail, axis=0))) if H_tail.shape[0] > 1 else float("nan"),
        # PCA-space dynamics stats (tail)
        tail_pca_step_median=float(np.median(z_d)) if z_d.size else float("nan"),
        tail_pca_step_mean=float(np.mean(z_d)) if z_d.size else float("nan"),
        tail_pca_step_std=float(np.std(z_d)) if z_d.size else float("nan"),
        tail_radius01_median=float(np.median(radius_01)) if radius_01.size else float("nan"),
        tail_radius01_mean=float(np.mean(radius_01)) if radius_01.size else float("nan"),
        tail_radius01_std=float(np.std(radius_01)) if radius_01.size else float("nan"),
        # Cycle heuristic
        cycle_best_period=int(cycle.best_period) if cycle.best_period is not None else None,
        cycle_best_mean_dist=float(cycle.best_mean_dist),
        cycle_step_scale=float(cycle.step_scale),
        cycle_score=float(cycle.score),
        cycle_is_cycle=bool(cycle.is_cycle),
        cycle_close_factor=float(close_factor),
        cycle_min_period=int(min_period),
        cycle_max_period=int(max_period),
        cycle_min_tail_step_scale=float(min_tail_step_scale),
        cycle_min_tail_std=float(min_tail_std),
    )

    if bool(save_npz):
        out_npz = os.path.join(output_root, f"{stem}.npz")
        np.savez_compressed(
            out_npz,
            hidden_tail=H_tail,
            pca_states=Z,
            explained_variance_ratio=evr,
            pca_mean=pca.mean_,
            pca_components=pca.components_,
            **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str)) or v is None},
        )
        metrics["out_npz"] = str(out_npz)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--task_seed", type=int, default=0)
    parser.add_argument("--env_seed", type=int, default=123)
    parser.add_argument("--distribution_mode", type=str, default="hard")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False)

    parser.add_argument("--tail_frac", type=float, default=0.2, help="Only plot the last fraction of steps.")
    parser.add_argument("--tail_steps", type=int, default=0, help="If >0, overrides tail_frac (e.g. 400).")
    parser.add_argument(
        "--tail_after_last_done",
        type=int,
        default=1,
        help="If 1, cut the tail window to only include steps AFTER the last done in that window (avoid jumps).",
    )
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--plot_alpha", type=float, default=0.15)
    parser.add_argument("--plot_mode", type=str, default="time", choices=["time", "overlap"])
    parser.add_argument("--plot_cmap", type=str, default="viridis")
    parser.add_argument("--save_npz", type=int, default=1)
    parser.add_argument("--min_tail_step_scale", type=float, default=1e-3)
    parser.add_argument("--min_tail_std", type=float, default=1e-3)

    parser.add_argument("--output_root", type=str, default=".")
    parser.add_argument("--save_json", type=int, default=1, help="Write per-run metrics json next to png/npz.")
    args = parser.parse_args()

    tail_steps = int(args.tail_steps)
    tail_steps = None if tail_steps <= 0 else tail_steps

    metrics = plot_one_task_tail(
        model_path=args.model_path,
        env_name=args.env_name,
        num_steps=int(args.num_steps),
        device=str(args.device),
        task_seed=int(args.task_seed),
        env_seed=int(args.env_seed),
        distribution_mode=str(args.distribution_mode),
        paint_vel_info=bool(args.paint_vel_info),
        use_sequential_levels=bool(args.use_sequential_levels),
        no_ret_normalization=bool(args.no_ret_normalization),
        output_root=str(args.output_root),
        tail_frac=float(args.tail_frac),
        tail_steps=tail_steps,
        tail_after_last_done=bool(int(args.tail_after_last_done) != 0),
        min_period=int(args.min_period),
        max_period=int(args.max_period),
        close_factor=float(args.close_factor),
        plot_alpha=float(args.plot_alpha),
        plot_mode=str(args.plot_mode),
        plot_cmap=str(args.plot_cmap),
        save_npz=bool(int(args.save_npz) != 0),
        min_tail_step_scale=float(args.min_tail_step_scale),
        min_tail_std=float(args.min_tail_std),
    )

    if bool(int(args.save_json) != 0):
        out_png = str(metrics["out_png"])
        out_json = out_png.replace(".png", ".json")
        with open(out_json, "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Saved metrics json to {out_json}")

    print(
        "Done. cycle_score={:.3f} period={} -> {}".format(
            float(metrics["cycle_score"]),
            metrics.get("cycle_best_period", None),
            metrics["out_png"],
        )
    )


if __name__ == "__main__":
    main()

