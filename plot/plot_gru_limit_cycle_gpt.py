import os
import sys
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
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


def build_gru_policy(args, obs_shape, num_actions, device):
    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs={
            "recurrent": True,
            "hidden_size": args.hidden_size,
            "recurrent_type": "gru",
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

    # Typical "one-step movement" scale in state space.
    diffs = np.diff(X, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1)
    step_scale = float(np.median(step_norms)) if step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale) or step_scale <= 0:
        step_scale = float(np.mean(step_norms)) if step_norms.size > 0 else 1.0
        step_scale = float(step_scale) if step_scale > 0 else 1.0

    T = X.shape[0]
    max_period = int(min(max_period, T - 2))
    min_period = int(max(1, min_period))
    if max_period <= min_period:
        return CycleDetectionResult(False, None, None, float("inf"), step_scale, float("inf"))

    tail_steps = int(max(10, tail_steps))
    tail_start = max(0, T - tail_steps)
    tail = X[tail_start:]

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

    # We don't try to precisely estimate cycle onset; show full trajectory by default.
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
    When the trajectory repeatedly passes through the same region (limit cycle),
    the overlapping segments accumulate alpha and appear darker.
    This is the correct way to visualize limit cycles.
    """
    if XY.shape[0] < 2:
        return
    # Draw each segment with low alpha; overlaps will accumulate and become darker.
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
    task_seed: int,
    env_seed: int | None = None,
    target_trial: int,
    max_env_steps: int,
    deterministic: bool,
    collect_all_trials: bool = False,
):
    """
    Run a fixed-seed Procgen env and emulate RL^2 trials:
    - task = level seed (fixed for this rollout)
    - trial = one full episode
    - GRU hidden is preserved across trials (episodes), matching meta-RL training masks
      (reset only at task boundary, not on episode done)

    Args:
        collect_all_trials: If True, collect hidden states from ALL steps (all trials).
                           If False, only collect from target_trial.

    We do **not** rely on the meta_rl env wrapper here because its seeding/reset
    interaction can collapse episodes to length-1 in some procgen/gym3 setups.
    """
    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    # Minimal args container for Policy reconstruction.
    class _Args:
        pass

    args = _Args()
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.distribution_mode = str(saved_args.get("distribution_mode", "easy"))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))
    args.reward_mode = str(saved_args.get("reward_mode", "env"))
    args.reward_step_penalty = float(saved_args.get("reward_step_penalty", 0.01))
    args.reward_success_speed_bonus = float(saved_args.get("reward_success_speed_bonus", 0.0))
    args.reward_success_speed_max_steps = int(saved_args.get("reward_success_speed_max_steps", 500))
    args.reward_success_threshold = float(saved_args.get("reward_success_threshold", 0.0))

    # 1 env is enough for visualization. Fix the level by setting num_levels=1 and start_level=task_seed.
    # - task_seed controls the *level* (task)
    # - env_seed controls the env RNG (can be varied while keeping task fixed)
    # If env_seed is None, fall back to task_seed (backward compatible).
    env_seed_effective = int(task_seed) if env_seed is None else int(env_seed)
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[env_seed_effective],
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
        attach_task_id=False,  # we attach manually below to match meta-RL training
    )

    num_actions = envs.action_space.n
    base_obs_shape = envs.observation_space.shape  # typically (3,64,64)
    if bool(meta_attach_task_id):
        obs_shape = (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2])
    else:
        obs_shape = base_obs_shape

    actor_critic = build_gru_policy(args, obs_shape, num_actions, device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    # Meta-RL convention (see `level_replay/ppo_eval.py:evaluate_meta`):
    # - masks are 0 only at *task boundary* (task_switch=True), else 1.
    # - episode done (trial boundary) does NOT reset hidden.
    # For a single fixed task rollout, we only need masks=0 for the very first step.
    masks = torch.zeros(1, 1, device=device)

    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        # Match VecPyTorchProcgen._attach_seeds: broadcast integer seed as a float channel.
        # obs3 is already scaled to [0,1]; seed is left unnormalized (same as training).
        if not bool(meta_attach_task_id):
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)

    # Collect hidden states
    all_h = []           # all hidden states (when collect_all_trials=True)
    trial_h = []         # hidden states for target trial only
    all_actions = []
    trial_actions = []
    trial_boundaries = []  # step indices where trials end (for visualization)

    # Track which trial we are currently in (episode counter within the task).
    cur_trial = 0
    saw_target_trial = False
    target_steps = 0
    total_steps = 0

    for step in range(int(max_env_steps)):
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(task_seed))
            _, action, _, rnn_h = actor_critic.act(
                obs_in, rnn_h, masks, deterministic=deterministic
            )

        obs, _, done, infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]

        # Always collect if collect_all_trials is True
        if collect_all_trials:
            all_h.append(_as_numpy(rnn_h[0]))
            all_actions.append(int(action.item()) if hasattr(action, "item") else int(action[0]))
            total_steps += 1

        # Also collect for target trial (backward compatible)
        if cur_trial == target_trial:
            saw_target_trial = True
            trial_h.append(_as_numpy(rnn_h[0]))
            trial_actions.append(int(action.item()) if hasattr(action, "item") else int(action[0]))
            target_steps += 1

        # For a fixed task (no task switches), masks should be 1 after the first step.
        # Keep hidden across episode ends (trial boundaries).
        masks = torch.ones(1, 1, device=device)

        # Trial boundary: episode done -> env reset, but keep hidden (mask stays 1).
        if bool(done[0]):
            if collect_all_trials:
                trial_boundaries.append(total_steps)
            
            if not collect_all_trials and saw_target_trial:
                break
            cur_trial += 1
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
            masks = torch.ones(1, 1, device=device)  # keep hidden across trials

    envs.close()

    # Return appropriate hidden states based on mode
    if collect_all_trials:
        H = np.asarray(all_h, dtype=np.float32)
        actions_out = np.asarray(all_actions, dtype=np.int64)
        steps_out = total_steps
    else:
        H = np.asarray(trial_h, dtype=np.float32)
        actions_out = np.asarray(trial_actions, dtype=np.int64)
        steps_out = target_steps

    return {
        "hidden": H,
        "level_seed": task_seed,
        "env_seed": env_seed_effective,
        "target_trial": target_trial,
        "arch": args.arch,
        "hidden_size": args.hidden_size,
        "meta_trials_per_task": meta_trials_per_task,
        "meta_attach_task_id": meta_attach_task_id,
        "actions": actions_out,
        "target_steps": int(steps_out),
        "total_trials": cur_trial + 1,
        "trial_boundaries": trial_boundaries,
        "collect_all_trials": collect_all_trials,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/root/logs/ppo/meta-rl-jumper-gru-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_198836224.tar",
    )
    parser.add_argument("--env_name", type=str, default="jumper")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Meta-RL / task search
    parser.add_argument("--meta_trials_per_task", type=int, default=10)
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True)
    parser.add_argument("--target_trial", type=int, default=-1, help="Which trial_id to plot (-1 = last). Ignored if --collect_all_trials.")
    parser.add_argument(
        "--collect_all_trials",
        action="store_true",
        default=False,
        help="Collect hidden states from ALL steps across all trials (like JAX version), not just target_trial.",
    )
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
    parser.add_argument(
        "--seed_rng_seed",
        type=int,
        default=0,
        help="RNG seed used when --seed_mode=random.",
    )
    parser.add_argument("--max_env_steps", type=int, default=20000)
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
        help="Skip task seeds whose target trial episode is shorter than this (helps find stable limit cycles).",
    )

    # Cycle detection / plotting
    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300, help="Tail window size for cycle scoring.")
    parser.add_argument(
        "--pre_steps",
        type=int,
        default=300,
        help="Include this many steps before detected cycle start (if found).",
    )
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Save top K best results (ranked by cycle score). Default=1 saves only the best.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load ckpt args to infer meta_trials_per_task if available.
    ckpt = torch.load(args.ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if "meta_trials_per_task" in saved_args:
        args.meta_trials_per_task = int(saved_args["meta_trials_per_task"])
    if "meta_attach_task_id" in saved_args:
        args.meta_attach_task_id = bool(saved_args["meta_attach_task_id"])

    target_trial = args.target_trial
    if target_trial < 0:
        target_trial = int(args.meta_trials_per_task - 1)

    # Search for task seeds whose hidden trajectory is most "cycle-like".
    # Maintain top_k best results.
    import heapq
    
    top_k = int(args.top_k)
    # Use a max-heap (negate scores) to keep top_k smallest scores
    # Each entry: (-score, task_seed, data, det)
    top_k_heap = []
    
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

    # Fallback candidate if all trajectories are "short" under min_trial_steps.
    fallback_longest = None  # (task_seed, data, det, steps_here)
    fallback_longest_steps = -1

    for task_seed in iterator:

        data = rollout_collect_trial_hiddens(
            ckpt_path=args.ckpt_path,
            env_name=args.env_name,
            device=device,
            meta_trials_per_task=int(args.meta_trials_per_task),
            meta_attach_task_id=bool(args.meta_attach_task_id),
            task_seed=int(task_seed),
            target_trial=int(target_trial),
            max_env_steps=int(args.max_env_steps),
            deterministic=bool(args.deterministic),
            collect_all_trials=bool(args.collect_all_trials),
        )

        H = data["hidden"]
        steps_here = int(data.get("target_steps", H.shape[0]))
        if steps_here > fallback_longest_steps:
            fallback_longest = (task_seed, data, CycleDetectionResult(False, None, None, float("inf"), float("nan"), float("inf")), steps_here)
            fallback_longest_steps = int(steps_here)
        
        best_score_so_far = -top_k_heap[0][0] if top_k_heap else float("inf")
        
        if steps_here < int(args.min_trial_steps):
            if use_pbar:
                iterator.set_postfix(best=f"{best_score_so_far:.3f}", steps=steps_here, skip="short")  # type: ignore[attr-defined]
            continue

        # Detect cycle in raw hidden space.
        det = detect_limit_cycle(
            H,
            min_period=int(args.min_period),
            max_period=int(args.max_period),
            close_factor=float(args.close_factor),
            tail_steps=int(args.tail_steps),
        )

        score = float(det.score)
        if np.isfinite(score):
            # Add to heap if we have room or this is better than the worst in heap
            if len(top_k_heap) < top_k:
                heapq.heappush(top_k_heap, (-score, task_seed, data, det))
            elif score < -top_k_heap[0][0]:
                heapq.heapreplace(top_k_heap, (-score, task_seed, data, det))
        
        best_score_so_far = -top_k_heap[0][0] if top_k_heap else float("inf")

        if use_pbar:
            iterator.set_postfix(best=f"{best_score_so_far:.3f}", score=f"{score:.3f}", cyc=int(det.is_cycle), steps=steps_here, per=det.period)  # type: ignore[attr-defined]

    # Sort results by score (best first)
    top_k_results = []
    while top_k_heap:
        neg_score, ts, d, dt = heapq.heappop(top_k_heap)
        top_k_results.append((ts, d, dt, -neg_score))
    top_k_results = list(reversed(top_k_results))  # best (lowest score) first

    if not top_k_results:
        # Fallback if no valid results found
        if fallback_longest is not None:
            task_seed, data, _det0, _steps = fallback_longest
            H = data["hidden"]
            det = detect_limit_cycle(
                H,
                min_period=int(args.min_period),
                max_period=int(args.max_period),
                close_factor=float(args.close_factor),
                tail_steps=int(min(int(args.tail_steps), max(10, H.shape[0] - 1))),
            )
            top_k_results = [(task_seed, data, det, float(det.score) if np.isfinite(det.score) else float("inf"))]
        else:
            raise RuntimeError(
                "Failed to collect any trajectory. "
                "Try increasing --max_env_steps or check env/ckpt compatibility."
            )

    # Save top_k results
    print(f"\n=== Saving top {len(top_k_results)} results ===")
    
    for rank, (task_seed, data, det, score) in enumerate(top_k_results):
        H = data["hidden"]
        H_plot = H

        # PCA projection
        pca_dim = int(args.pca_dim)
        pca = PCA(n_components=pca_dim)
        Z = pca.fit_transform(H_plot)
        evr = pca.explained_variance_ratio_

        # Determine title based on collection mode
        if args.collect_all_trials:
            total_trials = data.get("total_trials", "?")
            title_suffix = f"all_trials({total_trials})"
        else:
            title_suffix = f"trial={target_trial}"

        # Rank label for title
        rank_label = f"[rank {rank+1}/{len(top_k_results)}] " if len(top_k_results) > 1 else ""

        # Plot with FIXED color + LOW alpha
        if pca_dim == 2:
            fig, ax = plt.subplots(figsize=(7, 6))
            draw_trajectory_overlap(ax, Z[:, :2], color="blue", lw=1.0, alpha=0.15)
            ax.scatter(Z[0, 0], Z[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
            ax.scatter(Z[-1, 0], Z[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
            ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
            ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            title = f"{rank_label}GRU limit cycle (env={args.env_name}, seed={task_seed}, {title_suffix})"
            ax.set_title(title)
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
            fig.suptitle(f"{rank_label}GRU limit cycle (env={args.env_name}, seed={task_seed}, {title_suffix})", y=1.02)
            plt.tight_layout()

        # Save outputs with rank in filename
        rank_suffix = f"_rank{rank+1}" if len(top_k_results) > 1 else ""
        if args.collect_all_trials:
            total_trials = data.get("total_trials", 0)
            stem = (
                f"limit_cycle_{args.env_name}_gru_meta_rl"
                f"_seed{task_seed}_alltrials{total_trials}"
                f"_score{score:.3f}{rank_suffix}"
            )
        else:
            stem = (
                f"limit_cycle_{args.env_name}_gru_meta_rl"
                f"_seed{task_seed}_trial{target_trial}"
                f"_score{score:.3f}{rank_suffix}"
            )
        out_png = os.path.join(args.out_dir, f"{stem}.png")
        out_npz = os.path.join(args.out_dir, f"{stem}.npz")
        plt.savefig(out_png, dpi=300)
        plt.close(fig)

        # Get trial boundaries for saving
        trial_boundaries = data.get("trial_boundaries", [])

        np.savez_compressed(
            out_npz,
            hidden=H,
            hidden_plot=H_plot,
            pca=Z,
            pca_components=pca.components_,
            pca_explained_variance_ratio=evr,
            env_name=args.env_name,
            task_seed=int(task_seed),
            target_trial=int(target_trial),
            meta_trials_per_task=int(args.meta_trials_per_task),
            meta_attach_task_id=bool(args.meta_attach_task_id),
            collect_all_trials=bool(args.collect_all_trials),
            total_trials=int(data.get("total_trials", 0)),
            trial_boundaries=np.array(trial_boundaries, dtype=np.int64),
            cycle_is_cycle=bool(det.is_cycle),
            cycle_start_idx=(-1 if det.start_idx is None else int(det.start_idx)),
            cycle_period=(-1 if det.period is None else int(det.period)),
            cycle_min_dist=float(det.min_dist),
            cycle_step_scale=float(det.step_scale),
            cycle_score=float(score),
            cycle_tail_steps=int(args.tail_steps),
            min_trial_steps=int(args.min_trial_steps),
            ckpt_path=args.ckpt_path,
            rank=int(rank + 1),
        )

        if args.collect_all_trials:
            total_trials = data.get("total_trials", 0)
            print(
                "[Rank {}/{}] task_seed={} all_trials={} steps={} cycle={} period={} score={:.3f} -> {}".format(
                    rank + 1,
                    len(top_k_results),
                    task_seed,
                    total_trials,
                    H.shape[0],
                    det.is_cycle,
                    det.period,
                    score,
                    out_png,
                )
            )
        else:
            print(
                "[Rank {}/{}] task_seed={} trial={} cycle={} period={} score={:.3f} -> {}".format(
                    rank + 1,
                    len(top_k_results),
                    task_seed,
                    target_trial,
                    det.is_cycle,
                    det.period,
                    score,
                    out_png,
                )
            )


if __name__ == "__main__":
    main()

