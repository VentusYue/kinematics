import os
import sys
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Optional progress bar (tqdm). If unavailable, we fall back to plain iteration.
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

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
    Periodicity / limit-cycle heuristic:
    - compute a *tail-window* periodicity score over lags in [min_period, max_period]
    - score(lag) = mean(||x_t - x_{t-lag}||) over t in tail
    - normalize by typical one-step movement scale
    - pick best lag; declare "cycle-like" if normalized score <= close_factor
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

    # IMPORTANT: compute movement scale on the SAME tail window we score on.
    # Otherwise a big transient early on can inflate step_scale and make a
    # near-fixed-point tail look "perfectly periodic" (false-positive).
    tail_diffs = np.diff(tail, axis=0)
    tail_step_norms = np.linalg.norm(tail_diffs, axis=1)
    step_scale = float(np.median(tail_step_norms)) if tail_step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale) or step_scale <= 0:
        step_scale = float(np.mean(tail_step_norms)) if tail_step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale):
        step_scale = 0.0

    # Reject degenerate tails (almost no dynamics): these often give tiny
    # distances for many lags and are NOT the "limit cycle" we want to visualize.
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
    """
    Draw a 2D trajectory with FIXED color and LOW alpha.
    Overlaps (limit-cycle) naturally become darker due to alpha accumulation.
    """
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
    """
    Run a fixed-seed Procgen env and emulate RL^2 trials:
    - task = level seed (fixed for this rollout)
    - trial = one full episode
    - RNN hidden is preserved across trials (episodes), matching meta-RL training masks
      (reset only at task boundary, not on episode done)
    """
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

    # 1 env is enough for visualization.
    # - task_seed controls the Procgen level (start_level)
    # - env_seed controls the environment RNG seed (can be kept constant across tasks)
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
    # Meta-RL convention: masks=0 only at *task switch*, else 1. For a fixed task:
    # first step uses 0 (fresh task), then always 1 even across episode done.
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
        "level_seed": task_seed,
        "target_trial": target_trial,
        "arch": args.arch,
        "hidden_size": args.hidden_size,
        "recurrent_type": args.recurrent_type,
        "meta_trials_per_task": meta_trials_per_task,
        "meta_attach_task_id": meta_attach_task_id,
        "actions": np.asarray(trial_actions, dtype=np.int64),
        "target_steps": int(target_steps),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Checkpoint path (meta-rl vanilla rnn PPO).",
    )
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

    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=500)
    parser.add_argument("--max_tasks_to_try", type=int, default=50)
    parser.add_argument(
        "--seed_mode",
        type=str,
        default="random",
        choices=["random", "sequential"],
        help="How to choose task seeds to try within [seed_start, seed_end).",
    )
    parser.add_argument("--seed_rng_seed", type=int, default=0)

    parser.add_argument("--max_env_steps", type=int, default=50000)
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument(
        "--progress",
        type=int,
        default=1,
        help="Show progress bar if tqdm is available (1=yes, 0=no).",
    )
    parser.add_argument(
        "--min_trial_steps",
        type=int,
        default=400,
        help="Skip task seeds whose target trial episode is shorter than this.",
    )

    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300)
    parser.add_argument(
        "--min_tail_step_scale",
        type=float,
        default=1e-3,
        help="Reject tails with too-small movement scale (avoid fixed-point false positives).",
    )
    parser.add_argument(
        "--min_tail_std",
        type=float,
        default=1e-3,
        help="Reject tails with too-small std (avoid fixed-point false positives).",
    )

    parser.add_argument("--out_dir", type=str, default=".")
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
            iterator.set_postfix(
                best=f"{best_score:.3f}",
                score=f"{score:.3f}",
                cyc=int(det.is_cycle),
                steps=steps_here,
                per=det.period,
            )  # type: ignore[attr-defined]

        if det.is_cycle and score < 0.5:
            best = (task_seed, data, det)
            best_score = float(score)
            break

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
    H = data["hidden"]

    # Robust PCA: some task seeds can yield very short target trials (few steps).
    # PCA requires n_components <= min(n_samples, n_features). For degenerate cases,
    # fall back to plotting raw hidden dims (first 2 dims) and still save an image.
    n_samples = int(H.shape[0])
    n_features = int(H.shape[1]) if H.ndim == 2 else 0

    if n_samples < 2 or n_features < 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.set_title(
            f"RNN limit cycle (env={args.env_name}, seed={task_seed}, trial={target_trial})\n"
            f"Too few samples for PCA: n_samples={n_samples}, n_features={n_features}"
        )
        ax.set_xlabel("hidden[0]")
        ax.set_ylabel("hidden[1]")
        if H.ndim == 2 and n_samples >= 1 and n_features >= 2:
            ax.scatter(float(H[0, 0]), float(H[0, 1]), s=40, c="red", edgecolors="k", linewidths=0.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        best_score = float(det.score) if np.isfinite(det.score) else float("inf")
        stem = f"limit_cycle_{args.env_name}_rnn_meta_rl_seed{task_seed}_trial{target_trial}_score{best_score:.3f}"
        out_png = os.path.join(args.out_dir, f"{stem}.png")
        plt.savefig(out_png, dpi=300)
        print(
            "Selected task_seed={} trial={} cycle={} period={} score={:.3f} -> {}".format(
                task_seed, target_trial, det.is_cycle, det.period, best_score, out_png
            )
        )
        return

    pca_dim_req = int(args.pca_dim)
    pca_dim = int(min(pca_dim_req, 3, n_samples, n_features))
    if pca_dim < 2:
        # Should be rare (since n_samples>=2 and n_features>=2), but keep safe.
        pca_dim = 2

    pca = PCA(n_components=pca_dim)
    Z = pca.fit_transform(H)
    evr = pca.explained_variance_ratio_

    if pca_dim == 2:
        fig, ax = plt.subplots(figsize=(7, 6))
        draw_trajectory_overlap(ax, Z[:, :2], color="blue", lw=1.0, alpha=0.15)
        ax.scatter(Z[0, 0], Z[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
        ax.scatter(Z[-1, 0], Z[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
        ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
        ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(
            f"RNN limit cycle (env={args.env_name}, env_seed={args.env_seed}, seed={task_seed}, trial={target_trial})"
        )
        plt.tight_layout()
    else:
        fig = plt.figure(figsize=(15, 5))
        colors = ["blue", "red", "green"]
        pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
        for i, ((a, b), name) in enumerate(pairs, start=1):
            ax = fig.add_subplot(1, 3, i)
            draw_trajectory_overlap(ax, Z[:, [a, b]], color=colors[i - 1], lw=1.0, alpha=0.15)
            ax.scatter(Z[0, a], Z[0, b], s=25, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
            ax.scatter(Z[-1, a], Z[-1, b], s=25, c="red", edgecolors="k", linewidths=0.5, zorder=3)
            ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
            ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)
        fig.suptitle(
            f"RNN limit cycle (env={args.env_name}, env_seed={args.env_seed}, seed={task_seed}, trial={target_trial})",
            y=1.02,
        )
        plt.tight_layout()

    stem = f"limit_cycle_{args.env_name}_rnn_meta_rl_seed{task_seed}_trial{target_trial}_score{best_score:.3f}"
    out_png = os.path.join(args.out_dir, f"{stem}.png")
    plt.savefig(out_png, dpi=300)
    print(
        "Selected task_seed={} trial={} cycle={} period={} score={:.3f} -> {}".format(
            task_seed, target_trial, det.is_cycle, det.period, best_score, out_png
        )
    )


if __name__ == "__main__":
    main()

