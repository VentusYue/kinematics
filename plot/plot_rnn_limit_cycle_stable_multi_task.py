import os
import sys
import argparse
from dataclasses import dataclass
import heapq
import json
import time

import numpy as np
import torch

# Optional progress bar (tqdm). If unavailable, we fall back to plain iteration.
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

# Allow imports like `from level_replay...` when running from this folder.
sys.path.append("/root/backup/kinematics")


@dataclass
class CycleDetectionResult:
    is_cycle: bool
    period: int | None
    min_dist: float
    step_scale: float
    score: float


def _as_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def build_recurrent_policy(saved_args: dict, obs_shape, num_actions: int, device: torch.device):
    """
    Build a recurrent `Policy` using checkpoint-saved args.
    NOTE: `arch` here refers to the vision backbone (e.g. impala), while
    `recurrent_type` controls RNN/GRU/LSTM in our codebase.
    """
    hidden_size = int(saved_args.get("hidden_size", 256))
    arch = str(saved_args.get("arch", "impala"))
    recurrent_type = str(saved_args.get("recurrent_type", "rnn"))

    # Lazy import: allows `--help` without installing all RL deps.
    from level_replay.model import Policy  # noqa: WPS433

    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=arch,
        base_kwargs={
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        },
    )
    actor_critic.to(device)
    return actor_critic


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
    Tail-window periodicity heuristic:
    - score(lag) = mean(||x_t - x_{t-lag}||) over t in tail
    - normalize by typical one-step movement scale on the SAME tail window
    - declare "cycle-like" if normalized score <= close_factor
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 2):
        return CycleDetectionResult(False, None, float("inf"), float("nan"), float("inf"))

    T = X.shape[0]
    max_period = int(min(max_period, T - 2))
    min_period = int(max(1, min_period))
    if max_period <= min_period:
        return CycleDetectionResult(False, None, float("inf"), float("nan"), float("inf"))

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
        return CycleDetectionResult(False, None, float("inf"), float(step_scale), float("inf"))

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
        return CycleDetectionResult(False, None, float("inf"), step_scale, float("inf"))

    score = best_mean / max(1e-8, step_scale)
    is_cycle = bool(score <= float(close_factor))
    return CycleDetectionResult(is_cycle, int(best_lag), float(best_mean), float(step_scale), float(score))


def draw_trajectory_overlap(ax, XY: np.ndarray, *, color="blue", lw=1.0, alpha=0.15):
    """
    Draw a 2D trajectory with fixed color and low alpha.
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
    task_seed: int,
    target_trial: int,
    max_env_steps: int,
    deterministic: bool,
    meta_attach_task_id: bool,
):
    """
    Run a fixed-seed Procgen env and emulate RL^2 trials:
    - task = level seed (fixed for this rollout)
    - trial = one full episode
    - RNN hidden is preserved across trials (reset only at task boundary).
    """
    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    # `level_replay.envs` imports `wandb` unconditionally in this repo. For plotting/rollouts
    # we don't need wandb; inject a minimal stub so users can run without installing it.
    try:  # pragma: no cover
        import wandb  # noqa: F401
    except Exception:  # pragma: no cover
        import types

        stub = types.SimpleNamespace()
        stub.init = lambda *args, **kwargs: None
        stub.log = lambda *args, **kwargs: None
        stub.finish = lambda *args, **kwargs: None
        sys.modules["wandb"] = stub  # type: ignore[assignment]

    # Lazy import: avoid importing RL env stack unless we actually rollout.
    from level_replay.envs import make_lr_venv  # noqa: WPS433

    # Reward/env args needed by make_lr_venv (mirror training/eval defaults)
    env_kwargs = dict(
        no_ret_normalization=bool(saved_args.get("no_ret_normalization", False)),
        distribution_mode=str(saved_args.get("distribution_mode", "easy")),
        paint_vel_info=bool(saved_args.get("paint_vel_info", False)),
        use_sequential_levels=bool(saved_args.get("use_sequential_levels", False)),
        reward_mode=str(saved_args.get("reward_mode", "env")),
        reward_step_penalty=float(saved_args.get("reward_step_penalty", 0.01)),
        reward_success_speed_bonus=float(saved_args.get("reward_success_speed_bonus", 0.0)),
        reward_success_speed_max_steps=int(saved_args.get("reward_success_speed_max_steps", 500)),
        reward_success_threshold=float(saved_args.get("reward_success_threshold", 0.0)),
    )

    # 1 env is enough for visualization. Fix the level by setting num_levels=1 and start_level=task_seed.
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[task_seed],
        device=device,
        num_levels=1,
        start_level=int(task_seed),
        attach_task_id=False,  # attach manually below to match meta-RL training
        **env_kwargs,
    )

    num_actions = envs.action_space.n
    base_obs_shape = envs.observation_space.shape  # (3,64,64) before attach
    obs_shape = (
        (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2]) if bool(meta_attach_task_id) else base_obs_shape
    )

    actor_critic = build_recurrent_policy(saved_args, obs_shape, num_actions, device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)  # first step is "new task"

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
        "target_trial": int(target_trial),
        "target_steps": int(target_steps),
        "actions": np.asarray(trial_actions, dtype=np.int64),
        "saved_args": saved_args,
    }


def _ckpt_stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in [".pt", ".pth", ".ckpt", ".tar"]:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def _select_stable_segment(
    H: np.ndarray,
    det: CycleDetectionResult,
    *,
    plot_cycles: int,
    min_segment_steps: int,
    max_segment_steps: int,
    fallback_tail_steps: int,
) -> tuple[np.ndarray, int, int]:
    """
    Return (H_seg, seg_start, seg_end) indices in the original H.
    Strategy:
    - If cycle detected with period P: take last `plot_cycles * P` steps (clipped to [min_segment_steps, max_segment_steps]).
    - Else: take last `fallback_tail_steps` steps (clipped similarly).
    """
    T = int(H.shape[0])
    if T <= 0:
        return H, 0, 0

    if det.is_cycle and det.period is not None and det.period > 0:
        seg_len = int(plot_cycles) * int(det.period)
    else:
        seg_len = int(fallback_tail_steps)

    seg_len = int(max(int(min_segment_steps), seg_len))
    seg_len = int(min(int(max_segment_steps), seg_len))
    seg_len = int(min(T, seg_len))

    seg_end = T
    seg_start = max(0, seg_end - seg_len)
    return H[seg_start:seg_end], seg_start, seg_end


def main():
    parser = argparse.ArgumentParser(
        description="Plot stable (tail) limit-cycle segments for 10 meta-RL tasks (one image per task)."
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Which trial episode to visualize (RL^2 style)
    parser.add_argument("--meta_trials_per_task", type=int, default=None, help="If omitted, read from ckpt args.")
    parser.add_argument("--target_trial", type=int, default=-1, help="Which trial_id to plot (-1 = last).")

    # Task/seed search
    parser.add_argument("--num_tasks", type=int, default=10)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=2000)
    parser.add_argument("--seed_mode", type=str, default="random", choices=["random", "sequential"])
    parser.add_argument("--seed_rng_seed", type=int, default=0)
    parser.add_argument("--max_tasks_to_try", type=int, default=400, help="Upper bound on seeds to evaluate.")

    # Rollout
    parser.add_argument("--max_env_steps", type=int, default=50000)
    parser.add_argument("--deterministic", action="store_true", default=True)

    # Cycle detection
    parser.add_argument("--min_trial_steps", type=int, default=600, help="Skip seeds whose target trial is too short.")
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=600)
    parser.add_argument("--min_tail_step_scale", type=float, default=1e-3)
    parser.add_argument("--min_tail_std", type=float, default=1e-3)

    # Stable segment extraction (what you asked for)
    parser.add_argument("--plot_cycles", type=int, default=8, help="How many periods to draw from the end.")
    parser.add_argument("--min_segment_steps", type=int, default=600)
    parser.add_argument("--max_segment_steps", type=int, default=4000)
    parser.add_argument("--fallback_tail_steps", type=int, default=1200)

    # PCA / visualization
    parser.add_argument("--pca_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--pca_fit_on", type=str, default="stable", choices=["stable", "full"])
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--lw", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=300)

    # Output
    parser.add_argument(
        "--out_root",
        type=str,
        default="rnn_limit_cycle_stable_tasks",
        help="Subfolder (under current folder) to write images into.",
    )
    parser.add_argument("--progress", type=int, default=1)
    parser.add_argument(
        "--log_every",
        type=int,
        default=10,
        help="Print a progress line every N evaluated seeds (in addition to tqdm).",
    )
    parser.add_argument(
        "--metrics_path",
        type=str,
        default="metrics.jsonl",
        help="Filename (under out_dir) to write per-seed metrics jsonl into.",
    )

    # task_id channel attach
    attach_group = parser.add_mutually_exclusive_group()
    attach_group.add_argument("--meta_attach_task_id", action="store_true", default=None)
    attach_group.add_argument("--no_meta_attach_task_id", action="store_true", default=None)

    args = parser.parse_args()
    device = torch.device(args.device)

    # Lazy imports so `--help` works even if plotting deps aren't installed.
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless-safe
        import matplotlib.pyplot as plt  # noqa: WPS433
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing plotting dependency `matplotlib`. Install it (e.g. `pip install matplotlib`) "
            "or run this script in the same environment you used for the other plotting scripts."
        ) from e

    try:
        from sklearn.decomposition import PCA  # noqa: WPS433
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency `scikit-learn` (for PCA). Install it (e.g. `pip install scikit-learn`)."
        ) from e

    ckpt = torch.load(args.ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    meta_trials_per_task = args.meta_trials_per_task
    if meta_trials_per_task is None:
        meta_trials_per_task = int(saved_args.get("meta_trials_per_task", 10))
    else:
        meta_trials_per_task = int(meta_trials_per_task)

    target_trial = int(args.target_trial)
    if target_trial < 0:
        target_trial = int(meta_trials_per_task - 1)

    if args.meta_attach_task_id is True:
        meta_attach_task_id = True
    elif args.no_meta_attach_task_id is True:
        meta_attach_task_id = False
    else:
        meta_attach_task_id = bool(saved_args.get("meta_attach_task_id", True))

    # Seed schedule
    seeds_all = np.arange(int(args.seed_start), int(args.seed_end), dtype=np.int64)
    if seeds_all.size == 0:
        raise ValueError("Empty seed range: require seed_end > seed_start.")
    k = int(min(int(args.max_tasks_to_try), int(seeds_all.size)))
    if str(args.seed_mode) == "sequential":
        seeds_to_try = list(map(int, seeds_all[:k].tolist()))
    else:
        rng = np.random.default_rng(int(args.seed_rng_seed))
        seeds_to_try = list(map(int, rng.choice(seeds_all, size=k, replace=False).tolist()))

    # Output directory
    out_dir = os.path.join(str(args.out_root), str(args.env_name), _ckpt_stem(args.ckpt_path))
    os.makedirs(out_dir, exist_ok=True)

    metrics_path = os.path.join(out_dir, str(args.metrics_path))
    metrics_f = open(metrics_path, "a", encoding="utf-8")
    t0 = time.time()

    # Keep best candidates without storing all trajectories:
    # - heap entries: (-score, tie, payload)
    # - popping removes WORST (largest score -> most negative -score -> smallest)
    keep_n = int(args.num_tasks)
    heap_cycles: list[tuple[float, int, dict]] = []
    heap_all: list[tuple[float, int, dict]] = []
    tie = 0

    iterator = seeds_to_try
    use_pbar = bool(int(getattr(args, "progress", 1)) != 0 and tqdm is not None)
    if use_pbar:
        iterator = tqdm(seeds_to_try, desc="search tasks", unit="task", dynamic_ncols=True)  # type: ignore[assignment]

    evaluated = 0
    found_cycles = 0

    for task_seed in iterator:
        evaluated += 1
        data = rollout_collect_trial_hiddens(
            ckpt_path=args.ckpt_path,
            env_name=args.env_name,
            device=device,
            task_seed=int(task_seed),
            target_trial=int(target_trial),
            max_env_steps=int(args.max_env_steps),
            deterministic=bool(args.deterministic),
            meta_attach_task_id=bool(meta_attach_task_id),
        )
        H = data["hidden"]
        steps_here = int(data.get("target_steps", H.shape[0]))
        if steps_here < int(args.min_trial_steps):
            if use_pbar:
                iterator.set_postfix(found=len(heap_cycles), skip="short", steps=steps_here)  # type: ignore[attr-defined]
            metrics_f.write(
                json.dumps(
                    {
                        "seed": int(task_seed),
                        "skip": "short",
                        "steps": int(steps_here),
                        "min_trial_steps": int(args.min_trial_steps),
                    }
                )
                + "\n"
            )
            metrics_f.flush()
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

        if not np.isfinite(det.score):
            if use_pbar:
                iterator.set_postfix(found=len(heap_cycles), cyc=0, score=f"{det.score:.3f}", steps=steps_here)  # type: ignore[attr-defined]
            metrics_f.write(
                json.dumps(
                    {
                        "seed": int(task_seed),
                        "steps": int(steps_here),
                        "cycle": False,
                        "period": det.period,
                        "score": float(det.score),
                        "note": "non_finite_score",
                    }
                )
                + "\n"
            )
            metrics_f.flush()
            continue

        if det.is_cycle:
            found_cycles += 1

        H_seg, seg_start, seg_end = _select_stable_segment(
            H,
            det,
            plot_cycles=int(args.plot_cycles),
            min_segment_steps=int(args.min_segment_steps),
            max_segment_steps=int(args.max_segment_steps),
            fallback_tail_steps=int(args.fallback_tail_steps),
        )

        payload = {
            "seed": int(task_seed),
            "score": float(det.score),
            "is_cycle": bool(det.is_cycle),
            "period": int(det.period) if det.period is not None else None,
            "steps": int(steps_here),
            "seg_start": int(seg_start),
            "seg_end": int(seg_end),
            "H_seg": H_seg,  # keep only the stable segment (bounded by max_segment_steps)
        }

        entry = (-float(det.score), tie, payload)
        tie += 1

        heapq.heappush(heap_all, entry)
        if len(heap_all) > keep_n:
            heapq.heappop(heap_all)  # drop worst

        if bool(det.is_cycle):
            heapq.heappush(heap_cycles, entry)
            if len(heap_cycles) > keep_n:
                heapq.heappop(heap_cycles)  # drop worst

        if use_pbar:
            iterator.set_postfix(found=len(heap_cycles), cyc=int(det.is_cycle), score=f"{det.score:.3f}", per=det.period, steps=steps_here)  # type: ignore[attr-defined]

        metrics_f.write(
            json.dumps(
                {
                    "seed": int(task_seed),
                    "steps": int(steps_here),
                    "cycle": bool(det.is_cycle),
                    "period": det.period,
                    "score": float(det.score),
                    "seg": [int(seg_start), int(seg_end)],
                    "found_cycles": int(found_cycles),
                }
            )
            + "\n"
        )
        metrics_f.flush()

        log_every = int(max(1, args.log_every))
        if (evaluated % log_every) == 0:
            msg = (
                f"[progress] evaluated={evaluated}/{len(seeds_to_try)} "
                f"found_cycles={found_cycles} kept_cycles={len(heap_cycles)} "
                f"elapsed_s={time.time() - t0:.1f}"
            )
            # tqdm's dynamic output sometimes doesn't show up in captured logs; print anyway.
            try:
                if use_pbar and hasattr(iterator, "write"):
                    iterator.write(msg)  # type: ignore[attr-defined]
                else:
                    print(msg, flush=True)
            except Exception:
                print(msg, flush=True)

    # Choose final set: prefer cycle-like; fill from best-overall if needed.
    best_cycles = sorted(heap_cycles, key=lambda x: -x[0])  # score asc
    best_all = sorted(heap_all, key=lambda x: -x[0])  # score asc

    selected_payloads: list[dict] = []
    seen_seeds: set[int] = set()
    for _neg_score, _tie, payload in best_cycles:
        selected_payloads.append(payload)
        seen_seeds.add(int(payload["seed"]))
    if len(selected_payloads) < keep_n:
        for _neg_score, _tie, payload in best_all:
            if int(payload["seed"]) in seen_seeds:
                continue
            selected_payloads.append(payload)
            seen_seeds.add(int(payload["seed"]))
            if len(selected_payloads) >= keep_n:
                break

    # Render + save
    selected = []  # list of dicts: {seed, score, period, steps, seg, out_png}
    for idx, payload in enumerate(sorted(selected_payloads, key=lambda p: float(p["score"]))):
        task_seed = int(payload["seed"])
        H_seg = payload["H_seg"]
        seg_start = int(payload["seg_start"])
        seg_end = int(payload["seg_end"])
        is_cycle = bool(payload["is_cycle"])
        period = payload["period"]
        score = float(payload["score"])

        # PCA (fit on stable by default, to emphasize the limit-cycle structure)
        pca_dim = int(args.pca_dim)
        pca = PCA(n_components=pca_dim)
        if str(args.pca_fit_on) == "full":
            # If you need this, re-run with a smaller max_tasks_to_try; we avoid keeping full H in memory.
            Z = pca.fit_transform(H_seg)
        else:
            Z = pca.fit_transform(H_seg)
        evr = pca.explained_variance_ratio_

        if pca_dim == 2:
            fig, ax = plt.subplots(figsize=(7, 6))
            draw_trajectory_overlap(ax, Z[:, :2], color="blue", lw=float(args.lw), alpha=float(args.alpha))
            ax.scatter(Z[0, 0], Z[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
            ax.scatter(Z[-1, 0], Z[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
            ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
            ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            ax.set_title(
                f"Stable tail (env={args.env_name}, seed={task_seed}, trial={target_trial})\n"
                f"cycle={int(is_cycle)} seg=[{seg_start},{seg_end}) period={period} score={score:.3f}"
            )
            plt.tight_layout()
        else:
            fig = plt.figure(figsize=(15, 5))
            colors = ["blue", "red", "green"]
            pairs = [((0, 1), "PC1-PC2"), ((1, 2), "PC2-PC3"), ((0, 2), "PC1-PC3")]
            for i, ((a, b), name) in enumerate(pairs, start=1):
                ax = fig.add_subplot(1, 3, i)
                draw_trajectory_overlap(ax, Z[:, [a, b]], color=colors[i - 1], lw=float(args.lw), alpha=float(args.alpha))
                ax.scatter(Z[0, a], Z[0, b], s=25, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
                ax.scatter(Z[-1, a], Z[-1, b], s=25, c="red", edgecolors="k", linewidths=0.5, zorder=3)
                ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
                ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
                ax.set_title(name)
                ax.grid(True, alpha=0.3)
            fig.suptitle(
                f"Stable tail (env={args.env_name}, seed={task_seed}, trial={target_trial}) "
                f"cycle={int(is_cycle)} seg=[{seg_start},{seg_end}) period={period} score={score:.3f}",
                y=1.02,
            )
            plt.tight_layout()

        stem = (
            f"stable_tail_task{idx}_seed{task_seed}_trial{target_trial}"
            f"_cyc{int(is_cycle)}_seg{seg_start}-{seg_end}_per{period}_score{score:.3f}"
        )
        out_png = os.path.join(out_dir, f"{stem}.png")
        plt.savefig(out_png, dpi=int(args.dpi))
        plt.close(fig)

        selected.append(
            {
                "seed": int(task_seed),
                "score": float(score),
                "is_cycle": bool(is_cycle),
                "period": period,
                "steps": int(payload["steps"]),
                "seg_start": int(seg_start),
                "seg_end": int(seg_end),
                "out_png": str(out_png),
            }
        )

    # Save a small manifest for reproducibility
    manifest_path = os.path.join(out_dir, "selected_tasks.txt")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(f"ckpt_path: {args.ckpt_path}\n")
        f.write(f"env_name: {args.env_name}\n")
        f.write(f"meta_trials_per_task: {meta_trials_per_task}\n")
        f.write(f"target_trial: {target_trial}\n")
        f.write(f"meta_attach_task_id: {meta_attach_task_id}\n")
        f.write(f"num_selected: {len(selected)}\n")
        f.write("\n")
        for i, row in enumerate(selected):
            f.write(
                f"[{i}] seed={row['seed']} cycle={int(row['is_cycle'])} score={row['score']:.3f} period={row['period']} "
                f"steps={row['steps']} seg=[{row['seg_start']},{row['seg_end']})\n"
                f"    {row['out_png']}\n"
            )

    metrics_f.write(
        json.dumps(
            {
                "event": "done",
                "evaluated": int(evaluated),
                "found_cycles": int(found_cycles),
                "num_selected": int(len(selected)),
                "out_dir": out_dir,
                "manifest": manifest_path,
                "elapsed_s": float(time.time() - t0),
            }
        )
        + "\n"
    )
    metrics_f.flush()
    metrics_f.close()

    print(f"Wrote {len(selected)}/{int(args.num_tasks)} tasks to: {out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
