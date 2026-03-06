import os
import sys
import json
import argparse
from dataclasses import dataclass, asdict

import numpy as np
import torch

# Optional progress bar (tqdm). If unavailable, we fall back to plain iteration.
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

# headless-safe plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

# Allow imports like `from level_replay...` when running from this folder.
sys.path.append("/root/backup/kinematics")

from level_replay.model import Policy
from level_replay.envs import make_lr_venv


@dataclass
class CycleDetectionResult:
    is_cycle: bool
    start_idx: int | None
    period: int | None
    min_dist: float
    step_scale: float
    score: float


def build_recurrent_policy(args, obs_shape, num_actions, device):
    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs={
            "recurrent": True,
            "hidden_size": args.hidden_size,
            # vanilla RNN (not GRU)
            "recurrent_type": str(getattr(args, "recurrent_type", "rnn")),
        },
    )
    actor_critic.to(device)
    return actor_critic


def _as_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def detect_limit_cycle(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
    tail_steps: int = 300,
    min_tail_step_scale: float = 1e-3,
    min_tail_std: float = 1e-3,
) -> CycleDetectionResult:
    """
    Periodicity / limit-cycle heuristic over tail window:
    - score(lag) = mean(||x_t - x_{t-lag}||) over t in tail
    - normalize by typical one-step movement scale on the SAME tail window
    - declare "cycle-like" if normalized score <= close_factor
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 2):
        return CycleDetectionResult(False, None, None, float("inf"), float("nan"), float("inf"))

    T = X.shape[0]
    max_period = int(min(max_period, T - 2))
    min_period = int(max(1, min_period))
    if max_period <= min_period:
        return CycleDetectionResult(False, None, None, float("inf"), float("nan"), float("inf"))

    tail_steps = int(max(10, tail_steps))
    tail_start = max(0, T - tail_steps)
    tail = X[tail_start:]

    tail_diffs = np.diff(tail, axis=0)
    tail_step_norms = np.linalg.norm(tail_diffs, axis=1)
    step_scale = float(np.median(tail_step_norms)) if tail_step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale) or step_scale <= 0:
        step_scale = float(np.mean(tail_step_norms)) if tail_step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale):
        step_scale = 0.0

    tail_std = float(np.mean(np.std(tail, axis=0))) if tail.shape[0] > 1 else 0.0
    if step_scale < float(min_tail_step_scale) or tail_std < float(min_tail_std):
        return CycleDetectionResult(False, None, None, float("inf"), float(step_scale), float("inf"))

    best_lag = None
    best_mean = float("inf")
    for lag in range(min_period, max_period + 1):
        if tail.shape[0] <= lag + 2:
            continue
        a = tail[lag:]
        b = tail[:-lag]
        mean_dist = float(np.mean(np.linalg.norm(a - b, axis=1)))
        if mean_dist < best_mean:
            best_mean = mean_dist
            best_lag = lag

    if best_lag is None or not np.isfinite(best_mean):
        return CycleDetectionResult(False, None, None, float("inf"), step_scale, float("inf"))

    score = best_mean / max(1e-8, step_scale)
    is_cycle = bool(score <= float(close_factor))
    return CycleDetectionResult(
        is_cycle=is_cycle,
        start_idx=None,
        period=int(best_lag),
        min_dist=float(best_mean),
        step_scale=float(step_scale),
        score=float(score),
    )


def draw_trajectory_overlap(ax, XY: np.ndarray, *, color="blue", lw=1.0, alpha=0.15):
    """Draw a 2D trajectory with fixed color and low alpha."""
    if XY.shape[0] < 2:
        return
    for i in range(len(XY) - 1):
        ax.plot(
            [XY[i, 0], XY[i + 1, 0]],
            [XY[i, 1], XY[i + 1, 1]],
            color=color,
            alpha=alpha,
            linewidth=lw,
            solid_capstyle="round",
        )
    ax.autoscale()


def rollout_collect_trial_hiddens(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    meta_trials_per_task: int,
    meta_attach_task_id: bool,
    env_seed: int | None,
    task_seed: int,
    target_trial: int,
    max_env_steps: int,
    deterministic: bool,
):
    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    class _Args:
        pass

    args = _Args()
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    args.recurrent_type = str(saved_args.get("recurrent_type", "rnn"))

    # Reward/env args needed by make_lr_venv (mirror training/eval defaults)
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.distribution_mode = str(saved_args.get("distribution_mode", "easy"))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))
    args.reward_mode = str(saved_args.get("reward_mode", "env"))
    args.reward_step_penalty = float(saved_args.get("reward_step_penalty", 0.01))
    args.reward_success_speed_bonus = float(saved_args.get("reward_success_speed_bonus", 0.0))
    args.reward_success_speed_max_steps = int(saved_args.get("reward_success_speed_max_steps", 500))
    args.reward_success_threshold = float(saved_args.get("reward_success_threshold", 0.0))

    env_seed_final = int(task_seed) if env_seed is None else int(env_seed)
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[env_seed_final],
        device=device,
        num_levels=1,
        start_level=int(task_seed),
        no_ret_normalization=args.no_ret_normalization,
        distribution_mode=args.distribution_mode,
        paint_vel_info=args.paint_vel_info,
        use_sequential_levels=args.use_sequential_levels,
        reward_mode=args.reward_mode,
        reward_step_penalty=args.reward_step_penalty,
        reward_success_speed_bonus=args.reward_success_speed_bonus,
        reward_success_speed_max_steps=args.reward_success_speed_max_steps,
        reward_success_threshold=args.reward_success_threshold,
        attach_task_id=False,  # attach manually below to match meta-RL training
    )

    num_actions = envs.action_space.n
    base_obs_shape = envs.observation_space.shape  # (3,64,64) before attach
    if bool(meta_attach_task_id):
        obs_shape = (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2])
    else:
        obs_shape = base_obs_shape

    actor_critic = build_recurrent_policy(args, obs_shape, num_actions, device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)

    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        if not bool(meta_attach_task_id):
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)

    trial_h = []
    trial_actions = []

    cur_trial = 0
    saw_target_trial = False
    target_steps = 0

    for _step in range(int(max_env_steps)):
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(task_seed))
            _, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=deterministic)

        obs, _, done, _infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]

        if cur_trial == target_trial:
            saw_target_trial = True
            trial_h.append(_as_numpy(rnn_h[0]))
            trial_actions.append(int(action.item()) if hasattr(action, "item") else int(action[0]))
            target_steps += 1

        masks = torch.ones(1, 1, device=device)

        if bool(done[0]):
            if saw_target_trial:
                break
            cur_trial += 1
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
            masks = torch.ones(1, 1, device=device)

    envs.close()

    H = np.asarray(trial_h, dtype=np.float32)
    return {
        "hidden": H,
        "level_seed": int(task_seed),
        "env_seed": int(env_seed_final),
        "target_trial": int(target_trial),
        "meta_trials_per_task": int(meta_trials_per_task),
        "meta_attach_task_id": bool(meta_attach_task_id),
        "actions": np.asarray(trial_actions, dtype=np.int64),
        "target_steps": int(target_steps),
        "saved_args": saved_args,
    }


def _ckpt_stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in [".pt", ".pth", ".ckpt", ".tar"]:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def _summary_stats(X: np.ndarray) -> dict:
    if X.size == 0:
        return {"n": 0}
    X = np.asarray(X)
    flat = X.reshape(-1)
    out = {
        "n": int(flat.size),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "p01": float(np.percentile(flat, 1.0)),
        "p10": float(np.percentile(flat, 10.0)),
        "p50": float(np.percentile(flat, 50.0)),
        "p90": float(np.percentile(flat, 90.0)),
        "p99": float(np.percentile(flat, 99.0)),
        "max": float(np.max(flat)),
    }
    return out


def main():
    parser = argparse.ArgumentParser(
        description="RNN limit-cycle plotter: ONLY plot last 20% tail + save debug metrics (json/npz)."
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--env_seed",
        type=int,
        default=None,
        help="Environment RNG seed (separate from task/level seed). If omitted, defaults to task_seed.",
    )

    parser.add_argument("--meta_trials_per_task", type=int, default=10)
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True)
    parser.add_argument("--target_trial", type=int, default=-1, help="Which trial_id to plot (-1 = last).")

    # task seed selection (kept for compatibility; runner usually sets a single seed)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=500)
    parser.add_argument("--max_tasks_to_try", type=int, default=50)
    parser.add_argument("--seed_mode", type=str, default="random", choices=["random", "sequential"])
    parser.add_argument("--seed_rng_seed", type=int, default=0)
    parser.add_argument("--progress", type=int, default=1)

    # rollout
    parser.add_argument("--max_env_steps", type=int, default=50000)
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--min_trial_steps", type=int, default=400)

    # cycle detection (on full hidden or tail? We keep same heuristic on full H, tail-window inside it)
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300)
    parser.add_argument("--min_tail_step_scale", type=float, default=1e-3)
    parser.add_argument("--min_tail_std", type=float, default=1e-3)

    # plotting tail slice (this is the main difference vs gpt script)
    parser.add_argument("--plot_tail_frac", type=float, default=0.2, help="Fraction of trajectory to plot from end.")
    parser.add_argument(
        "--plot_tail_steps",
        type=int,
        default=0,
        help="If >0, override plot_tail_frac with fixed number of steps from end.",
    )
    parser.add_argument("--pca_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--pca_fit_on", type=str, default="tail", choices=["tail", "full"])
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--lw", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=300)

    # output
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--save_debug", type=int, default=1, help="1=save debug json/npz next to png.")
    parser.add_argument("--debug_json", type=str, default="debug.json")
    parser.add_argument("--debug_npz", type=str, default="debug.npz")
    parser.add_argument("--save_full_hidden", type=int, default=0, help="1=also store full hidden in npz (large).")

    args = parser.parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if "meta_trials_per_task" in saved_args:
        args.meta_trials_per_task = int(saved_args["meta_trials_per_task"])
    if "meta_attach_task_id" in saved_args:
        args.meta_attach_task_id = bool(saved_args["meta_attach_task_id"])

    target_trial = int(args.target_trial)
    if target_trial < 0:
        target_trial = int(args.meta_trials_per_task - 1)

    seeds_all = np.arange(int(args.seed_start), int(args.seed_end), dtype=np.int64)
    if seeds_all.size == 0:
        raise ValueError("Empty seed range: require seed_end > seed_start.")
    k = int(min(int(args.max_tasks_to_try), int(seeds_all.size)))
    if str(args.seed_mode) == "sequential":
        seeds_to_try = list(map(int, seeds_all[:k].tolist()))
    else:
        rng = np.random.default_rng(int(args.seed_rng_seed))
        seeds_to_try = list(map(int, rng.choice(seeds_all, size=k, replace=False).tolist()))

    iterator = seeds_to_try
    use_pbar = bool(int(getattr(args, "progress", 1)) != 0 and tqdm is not None)
    if use_pbar:
        iterator = tqdm(seeds_to_try, desc="search tasks", unit="task")  # type: ignore[assignment]

    best = None
    best_score = float("inf")
    fallback_longest = None
    fallback_longest_steps = -1

    for task_seed in iterator:
        data = rollout_collect_trial_hiddens(
            ckpt_path=args.ckpt_path,
            env_name=args.env_name,
            device=device,
            meta_trials_per_task=int(args.meta_trials_per_task),
            meta_attach_task_id=bool(args.meta_attach_task_id),
            env_seed=args.env_seed,
            task_seed=int(task_seed),
            target_trial=int(target_trial),
            max_env_steps=int(args.max_env_steps),
            deterministic=bool(args.deterministic),
        )
        H = data["hidden"]
        steps_here = int(data.get("target_steps", H.shape[0]))

        if steps_here > fallback_longest_steps:
            fallback_longest = (task_seed, data, steps_here)
            fallback_longest_steps = int(steps_here)

        if steps_here < int(args.min_trial_steps):
            if use_pbar:
                iterator.set_postfix(best=f"{best_score:.3f}", steps=steps_here, skip="short")  # type: ignore[attr-defined]
            continue

        det = detect_limit_cycle(
            H,
            min_period=int(args.min_period),
            max_period=int(args.max_period),
            close_factor=float(args.close_factor),
            tail_steps=int(args.tail_steps),
            min_tail_step_scale=float(args.min_tail_step_scale),
            min_tail_std=float(args.min_tail_std),
        )
        score = float(det.score)
        if np.isfinite(score) and score < best_score:
            best_score = float(score)
            best = (task_seed, data, det)

        if use_pbar:
            iterator.set_postfix(best=f"{best_score:.3f}", score=f"{score:.3f}", cyc=int(det.is_cycle), steps=steps_here, per=det.period)  # type: ignore[attr-defined]

    if best is None:
        if fallback_longest is None:
            raise RuntimeError("Failed to collect any trajectory. Try increasing --max_env_steps.")
        task_seed, data, _steps = fallback_longest
        H = data["hidden"]
        det = detect_limit_cycle(
            H,
            min_period=int(args.min_period),
            max_period=int(args.max_period),
            close_factor=float(args.close_factor),
            tail_steps=int(min(int(args.tail_steps), max(10, H.shape[0] - 1))),
            min_tail_step_scale=float(args.min_tail_step_scale),
            min_tail_std=float(args.min_tail_std),
        )
        best = (task_seed, data, det)
        best_score = float(det.score) if np.isfinite(det.score) else float("inf")

    task_seed, data, det = best
    H_full = np.asarray(data["hidden"], dtype=np.float32)
    actions_full = np.asarray(data.get("actions", np.zeros((H_full.shape[0],), dtype=np.int64)), dtype=np.int64)

    # Choose tail slice to PLOT (not necessarily same as cycle detection tail_steps)
    T = int(H_full.shape[0])
    if int(getattr(args, "plot_tail_steps", 0)) > 0:
        k_plot = int(min(T, int(args.plot_tail_steps)))
    else:
        frac = float(args.plot_tail_frac)
        frac = max(0.0, min(1.0, frac))
        k_plot = int(max(2, round(T * frac))) if T > 0 else 0
        k_plot = int(min(T, k_plot))
    plot_start = int(max(0, T - k_plot))
    H_plot = H_full[plot_start:]
    actions_plot = actions_full[plot_start:] if actions_full.size == H_full.shape[0] else actions_full

    # PCA fit space (tail or full)
    H_fit = H_plot if str(args.pca_fit_on) == "tail" else H_full

    # Robust PCA
    n_samples = int(H_fit.shape[0]) if H_fit.ndim == 2 else 0
    n_features = int(H_fit.shape[1]) if H_fit.ndim == 2 else 0
    pca_dim_req = int(args.pca_dim)
    pca_dim_used = int(min(pca_dim_req, n_samples, n_features))

    Z_plot = None
    evr = None
    used_mode = "pca"
    if n_samples < 2 or n_features < 2 or pca_dim_used < 2:
        used_mode = "raw_hidden_2d"
        # Use raw first two dims (best-effort)
        if H_plot.ndim == 2 and H_plot.shape[1] >= 2 and H_plot.shape[0] >= 1:
            Z_plot = H_plot[:, :2].astype(np.float32)
        else:
            Z_plot = np.zeros((max(1, int(H_plot.shape[0])), 2), dtype=np.float32)
        evr = np.asarray([float("nan"), float("nan")], dtype=np.float32)
        pca_dim_used = 2
    else:
        pca = PCA(n_components=int(pca_dim_used))
        Z_fit = pca.fit_transform(H_fit)
        # Project plot tail through same PCA if fit_on=full
        if str(args.pca_fit_on) == "full":
            Z_plot = pca.transform(H_plot)
        else:
            # tail fit already, Z_fit corresponds to H_plot only
            Z_plot = Z_fit[-int(H_plot.shape[0]) :]
        evr = np.asarray(pca.explained_variance_ratio_, dtype=np.float32)

    # Plot only tail
    if int(pca_dim_used) == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        draw_trajectory_overlap(ax, Z_plot[:, :2], color="blue", lw=float(args.lw), alpha=float(args.alpha))
        ax.scatter(Z_plot[0, 0], Z_plot[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
        ax.scatter(Z_plot[-1, 0], Z_plot[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
        ax.set_xlabel(f"PC1 ({float(evr[0]):.3f})" if used_mode == "pca" else "hidden[0]")
        ax.set_ylabel(f"PC2 ({float(evr[1]):.3f})" if used_mode == "pca" else "hidden[1]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(
            f"RNN tail-only ({int(round(100*float(args.plot_tail_frac)))}%): env={args.env_name} env_seed={data['env_seed']}\n"
            f"task_seed={task_seed} trial={target_trial} cyc={int(det.is_cycle)} per={det.period} score={best_score:.3f} ({used_mode})"
        )
        plt.tight_layout()
    else:
        fig = plt.figure(figsize=(15, 5))
        colors = ["blue", "red", "green"]
        pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
        for i, ((a, b), name) in enumerate(pairs, start=1):
            ax = fig.add_subplot(1, 3, i)
            draw_trajectory_overlap(ax, Z_plot[:, [a, b]], color=colors[i - 1], lw=float(args.lw), alpha=float(args.alpha))
            ax.scatter(Z_plot[0, a], Z_plot[0, b], s=25, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
            ax.scatter(Z_plot[-1, a], Z_plot[-1, b], s=25, c="red", edgecolors="k", linewidths=0.5, zorder=3)
            ax.set_xlabel(f"PC{a+1} ({float(evr[a]):.3f})")
            ax.set_ylabel(f"PC{b+1} ({float(evr[b]):.3f})")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)
        fig.suptitle(
            f"RNN tail-only ({int(round(100*float(args.plot_tail_frac)))}%): env={args.env_name} env_seed={data['env_seed']} "
            f"seed={task_seed} trial={target_trial} score={best_score:.3f} ({used_mode})",
            y=1.02,
        )
        plt.tight_layout()

    stem = (
        f"tail20_{args.env_name}_rnn_seed{task_seed}_envseed{data['env_seed']}_trial{target_trial}"
        f"_cyc{int(det.is_cycle)}_per{det.period}_score{best_score:.3f}"
    )
    out_png = os.path.join(args.out_dir, f"{stem}.png")
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    if int(getattr(args, "save_debug", 1)) != 0:
        # Debug metrics (json)
        diffs_full = np.diff(H_full, axis=0) if H_full.shape[0] >= 2 else np.zeros((0, H_full.shape[1]), dtype=np.float32)
        step_norms_full = np.linalg.norm(diffs_full, axis=1) if diffs_full.size else np.asarray([], dtype=np.float32)
        diffs_plot = np.diff(H_plot, axis=0) if H_plot.shape[0] >= 2 else np.zeros((0, H_plot.shape[1]), dtype=np.float32)
        step_norms_plot = np.linalg.norm(diffs_plot, axis=1) if diffs_plot.size else np.asarray([], dtype=np.float32)

        action_hist = None
        if actions_full.size > 0:
            uniq, cnt = np.unique(actions_full, return_counts=True)
            action_hist = {int(k): int(v) for k, v in zip(uniq.tolist(), cnt.tolist())}

        dbg = {
            "script": os.path.basename(__file__),
            "ckpt_path": str(args.ckpt_path),
            "ckpt_stem": _ckpt_stem(str(args.ckpt_path)),
            "env_name": str(args.env_name),
            "env_seed": int(data["env_seed"]),
            "task_seed": int(task_seed),
            "target_trial": int(target_trial),
            "target_steps": int(data.get("target_steps", int(H_full.shape[0]))),
            "meta_trials_per_task": int(data.get("meta_trials_per_task", int(args.meta_trials_per_task))),
            "meta_attach_task_id": bool(data.get("meta_attach_task_id", bool(args.meta_attach_task_id))),
            "selection": {
                "seed_start": int(args.seed_start),
                "seed_end": int(args.seed_end),
                "seed_mode": str(args.seed_mode),
                "max_tasks_to_try": int(args.max_tasks_to_try),
                "min_trial_steps": int(args.min_trial_steps),
            },
            "cycle": asdict(det),
            "plot": {
                "plot_tail_frac": float(args.plot_tail_frac),
                "plot_tail_steps": int(args.plot_tail_steps),
                "plot_start": int(plot_start),
                "plot_len": int(H_plot.shape[0]),
                "pca_fit_on": str(args.pca_fit_on),
                "pca_dim_requested": int(args.pca_dim),
                "pca_dim_used": int(pca_dim_used),
                "mode": str(used_mode),
                "pca_evr": [float(x) for x in np.asarray(evr).tolist()],
            },
            "stats": {
                "hidden_full": {
                    "shape": [int(x) for x in H_full.shape],
                    "std_mean": float(np.mean(np.std(H_full, axis=0))) if H_full.shape[0] > 1 else 0.0,
                    "step_norm": _summary_stats(step_norms_full),
                },
                "hidden_plot": {
                    "shape": [int(x) for x in H_plot.shape],
                    "std_mean": float(np.mean(np.std(H_plot, axis=0))) if H_plot.shape[0] > 1 else 0.0,
                    "step_norm": _summary_stats(step_norms_plot),
                },
                "actions_full": {
                    "n": int(actions_full.size),
                    "unique": int(np.unique(actions_full).size) if actions_full.size else 0,
                    "hist": action_hist,
                },
            },
            "outputs": {
                "png": str(out_png),
                "debug_json": os.path.join(args.out_dir, str(args.debug_json)),
                "debug_npz": os.path.join(args.out_dir, str(args.debug_npz)),
            },
            "args": vars(args),
        }
        out_json = os.path.join(args.out_dir, str(args.debug_json))
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dbg, f, indent=2, ensure_ascii=False)

        # Debug arrays (npz)
        out_npz = os.path.join(args.out_dir, str(args.debug_npz))
        payload = {
            "H_plot": H_plot.astype(np.float32),
            "actions_plot": actions_plot.astype(np.int64),
            "Z_plot": np.asarray(Z_plot, dtype=np.float32),
            "evr": np.asarray(evr, dtype=np.float32),
        }
        if int(getattr(args, "save_full_hidden", 0)) != 0:
            payload["H_full"] = H_full.astype(np.float32)
            payload["actions_full"] = actions_full.astype(np.int64)
        np.savez_compressed(out_npz, **payload)

    print(
        "Selected task_seed={} env_seed={} trial={} cycle={} period={} score={:.3f} -> {}".format(
            task_seed, int(data["env_seed"]), target_trial, det.is_cycle, det.period, best_score, out_png
        )
    )


if __name__ == "__main__":
    main()

