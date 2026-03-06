"""
Improved limit-cycle visualization for meta-RL recurrent policies (Mamba/GRU).

Key differences vs older `plot_mamba_limit_cycle.py`:
- Uses meta-RL masking correctly: reset recurrent state ONLY on `task_switch`,
  NOT on `done` (trial/episode boundary). This is critical for RL^2 style agents.
- Runs longer rollouts (default 20000 steps) and supports burn-in trimming.
- Produces plots where revisited regions appear darker via low-alpha segment overlay.
  Optionally overlays a time-gradient trace for the last window.

Typical usage (heist):
  python plot_mamba_limit_cycle_v2.py \
    --ckpt_path /root/logs/ppo/meta-rl-heist-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_85983232.tar \
    --env_name heist --steps 40000 --select last_task --burn_in 2000
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

# Optional progress bar
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

# Allow imports like `from level_replay...` when running from this folder.
_THIS_DIR = Path(__file__).resolve().parent
_KINEMATICS_ROOT = _THIS_DIR.parent.parent  # /root/backup/kinematics
if str(_KINEMATICS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KINEMATICS_ROOT))

from level_replay.envs import make_lr_venv  # noqa: E402
from level_replay.model import Policy, SimplePolicy  # noqa: E402


def _maybe_get(d: Any, key: str, default: Any) -> Any:
    if isinstance(d, dict) and key in d:
        return d[key]
    return getattr(d, key, default)


def _coalesce(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _as_namespace(d: Dict[str, Any]) -> SimpleNamespace:
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, v)
    return ns


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _infer_procgen_input_channels(model_state_dict: Dict[str, torch.Tensor]) -> int:
    """
    Infer Procgen RGB channel count used during training from checkpoint weights.
    If meta task-id is attached as an extra image channel, first conv expects 4 channels.
    """
    candidates = []
    for k, v in model_state_dict.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 4:
            continue
        in_ch = int(v.shape[1])  # conv weights: [out_ch, in_ch, kH, kW]
        if in_ch in (3, 4):
            candidates.append((k, v))
    if not candidates:
        return 3
    candidates.sort(key=lambda kv: kv[0])
    return int(candidates[0][1].shape[1])


def build_recurrent_policy(args: Any, envs, device: torch.device):
    """
    Mirrors the project training builders sufficiently for visualization.
    """
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n

    if getattr(args, "arch", "impala") == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        recurrent_type = getattr(args, "recurrent_type", "gru")
        base_kwargs = dict(
            recurrent=True,
            hidden_size=int(getattr(args, "hidden_size", 256)),
            recurrent_type=recurrent_type,
            # Mamba hyperparams (ignored by GRU)
            mamba_d_state=int(getattr(args, "mamba_d_state", 4)),
            mamba_d_conv=int(getattr(args, "mamba_d_conv", 4)),
            mamba_n_layers=int(getattr(args, "mamba_n_layers", 1)),
            mamba_dt_min=float(getattr(args, "mamba_dt_min", 1e-3)),
            mamba_dt_max=float(getattr(args, "mamba_dt_max", 1e-1)),
        )
        actor_critic = Policy(
            obs_shape,
            num_actions,
            arch=getattr(args, "arch", "impala"),
            base_kwargs=base_kwargs,
        )

    actor_critic.to(device)
    return actor_critic


@dataclass
class CycleDetectionResult:
    is_cycle: bool
    start_idx: Optional[int]
    period: Optional[int]
    min_dist: float
    step_scale: float


def detect_limit_cycle(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
) -> CycleDetectionResult:
    """
    Heuristic cycle detection in state space:
    - find an earlier point close to the last point, with lag in [min_period, max_period]
    - closeness threshold is based on typical step-to-step movement scale
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 2):
        return CycleDetectionResult(False, None, None, float("inf"), float("nan"))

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
        return CycleDetectionResult(False, None, None, float("inf"), step_scale)

    lo = T - 1 - max_period
    hi = T - 1 - min_period
    cand = X[lo:hi]
    last = X[-1]

    dists = np.linalg.norm(cand - last[None, :], axis=1)
    j = int(np.argmin(dists))
    min_dist = float(dists[j])
    start_idx = int(lo + j)
    period = int((T - 1) - start_idx)

    is_cycle = bool(min_dist <= close_factor * step_scale)
    return CycleDetectionResult(is_cycle, start_idx, period, min_dist, step_scale)


def _segments_2d(XY: np.ndarray) -> np.ndarray:
    # (T, 2) -> (T-1, 2, 2)
    return np.stack([XY[:-1], XY[1:]], axis=1)


def alpha_path_2d(ax, XY: np.ndarray, *, color: str, alpha: float, lw: float) -> None:
    """
    Draw with constant low alpha. Overlaps become darker (density-like).
    """
    if XY.shape[0] < 2:
        return
    segs = _segments_2d(XY)
    lc = LineCollection(segs, colors=[color], linewidths=lw, alpha=alpha)
    ax.add_collection(lc)
    ax.autoscale()


def time_gradient_path_2d(ax, XY: np.ndarray, *, cmap: str, alpha: float, lw: float) -> Optional[LineCollection]:
    """
    Draw with time-gradient coloring (early light -> late dark).
    """
    if XY.shape[0] < 2:
        return None
    segs = _segments_2d(XY)
    t = np.linspace(0.0, 1.0, segs.shape[0])
    lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0.0, 1.0))
    lc.set_array(t)
    lc.set_linewidth(lw)
    lc.set_alpha(alpha)
    ax.add_collection(lc)
    ax.autoscale()
    return lc


def rollout_trace_meta(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    steps: int,
    deterministic: bool,
    meta_force: bool,
    meta_seed_mode: str,
    meta_seed_count: int,
    meta_task_seed: Optional[int],
    select: str,
    min_points: int,
    start_level: int,
    num_levels: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Run a meta-RL rollout and return selected hidden trajectory (hxs) + metadata.
    Selection options:
      - all
      - last_task
      - last_task_last_trial
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise KeyError("Checkpoint must be a dict containing key 'model_state_dict'.")

    ckpt_args_dict = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
    ckpt_args = _as_namespace(ckpt_args_dict)
    state_dict = ckpt["model_state_dict"]

    # Infer whether meta task-id channel was attached during training.
    in_ch = _infer_procgen_input_channels(state_dict)
    inferred_attach_task_id = bool(in_ch == 4)

    # ---- env kwargs (prefer checkpoint settings) ----
    distribution_mode = str(_maybe_get(ckpt_args, "distribution_mode", "easy"))
    paint_vel_info = bool(_maybe_get(ckpt_args, "paint_vel_info", False))
    use_sequential_levels = bool(_maybe_get(ckpt_args, "use_sequential_levels", False))
    no_ret_normalization = bool(_maybe_get(ckpt_args, "no_ret_normalization", False))

    reward_mode = str(_maybe_get(ckpt_args, "reward_mode", "env"))
    reward_step_penalty = float(_maybe_get(ckpt_args, "reward_step_penalty", 0.01))
    reward_success_speed_bonus = float(_maybe_get(ckpt_args, "reward_success_speed_bonus", 0.0))
    reward_success_speed_max_steps = int(_maybe_get(ckpt_args, "reward_success_speed_max_steps", 1000))
    reward_success_threshold = float(_maybe_get(ckpt_args, "reward_success_threshold", 0.0))

    meta_rl = bool(_maybe_get(ckpt_args, "meta_rl", False))
    if meta_force:
        meta_rl = True

    meta_trials_per_task = int(_coalesce(_maybe_get(ckpt_args, "meta_trials_per_task", None), 1))
    meta_attach_task_id = bool(_maybe_get(ckpt_args, "meta_attach_task_id", inferred_attach_task_id))

    if meta_task_seed is not None:
        # Restrict task sampling to a single fixed task seed.
        meta_train_seeds = [int(meta_task_seed)]
        meta_seed_mode = "sequential"
    else:
        meta_train_seeds = list(range(int(meta_seed_count)))
    meta_kwargs: Dict[str, Any] = {}
    if meta_rl:
        meta_kwargs = dict(
            meta_rl=True,
            meta_train_seeds=meta_train_seeds,
            meta_trials_per_task=int(meta_trials_per_task),
            meta_attach_task_id=bool(meta_attach_task_id),
            meta_seed_mode=str(meta_seed_mode),
        )

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=meta_train_seeds,  # used for sampling when meta_rl; harmless otherwise
        device=device,
        num_levels=int(num_levels),
        start_level=int(start_level),
        no_ret_normalization=no_ret_normalization,
        distribution_mode=distribution_mode,
        paint_vel_info=paint_vel_info,
        use_sequential_levels=use_sequential_levels,
        level_sampler_args=None,
        reward_mode=reward_mode,
        reward_step_penalty=reward_step_penalty,
        reward_success_speed_bonus=reward_success_speed_bonus,
        reward_success_speed_max_steps=reward_success_speed_max_steps,
        reward_success_threshold=reward_success_threshold,
        **meta_kwargs,
    )

    # Build policy using ckpt args
    model_args = SimpleNamespace(
        arch=str(_maybe_get(ckpt_args, "arch", "impala")),
        hidden_size=int(_maybe_get(ckpt_args, "hidden_size", 256)),
        recurrent_type=str(_maybe_get(ckpt_args, "recurrent_type", "mamba")),
        mamba_d_state=int(_maybe_get(ckpt_args, "mamba_d_state", 4)),
        mamba_d_conv=int(_maybe_get(ckpt_args, "mamba_d_conv", 4)),
        mamba_n_layers=int(_maybe_get(ckpt_args, "mamba_n_layers", 1)),
        mamba_dt_min=float(_maybe_get(ckpt_args, "mamba_dt_min", 1e-3)),
        mamba_dt_max=float(_maybe_get(ckpt_args, "mamba_dt_max", 1e-1)),
    )
    actor_critic = build_recurrent_policy(model_args, envs, device)
    actor_critic.load_state_dict(state_dict, strict=True)
    actor_critic.eval()

    # Reset env
    if meta_rl:
        obs, _ = envs.reset()
        masks = torch.zeros(1, 1, device=device)  # task boundary at reset
    else:
        obs = envs.reset()
        masks = torch.ones(1, 1, device=device)

    hxs = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)

    hxs_list = []
    trial_list = []
    switch_list = []
    done_list = []

    it = range(int(steps))
    if tqdm is not None:
        it = tqdm(it, total=int(steps), desc="rollout", dynamic_ncols=True)

    for _t in it:
        with torch.no_grad():
            _value, action, _logp, hxs_next = actor_critic.act(obs, hxs, masks, deterministic=deterministic)

        # Record hxs AFTER core update (matches common PPO rollout semantics)
        hxs_list.append(hxs_next[0].detach().cpu().numpy())

        obs, _reward, done, infos = envs.step(action)
        info0 = infos[0] if infos else {}

        trial_list.append(int(info0.get("trial_id", -1)))
        switch_list.append(bool(info0.get("task_switch", False)))
        done_list.append(bool(np.asarray(done)[0]) if hasattr(done, "__len__") else bool(done))

        if meta_rl:
            # Critical: reset ONLY on task_switch, not on done.
            masks = torch.tensor([[0.0] if info0.get("task_switch", False) else [1.0]], device=device)
        else:
            masks = torch.tensor([[0.0] if bool(done[0]) else [1.0]], device=device)

        hxs = hxs_next

        # Update progress bar postfix (if present)
        if tqdm is not None:
            try:
                it.set_postfix(
                    {
                        "trial": trial_list[-1],
                        "switch": int(switch_list[-1]),
                        "done": int(done_list[-1]),
                    }
                )
            except Exception:
                pass

    envs.close()

    H = np.asarray(hxs_list, dtype=np.float32)
    trial_id = np.asarray(trial_list, dtype=np.int64)
    task_switch = np.asarray(switch_list, dtype=np.bool_)

    def _compute_selection(sel: str) -> Tuple[np.ndarray, str]:
        if sel == "all":
            return np.arange(H.shape[0]), "all"

        # task segments: treat `task_switch=True` at step t as the first step of a new task.
        # task segments: treat `task_switch=True` at step t as the first step of a new task.
        sw_idx = np.where(task_switch)[0].astype(int)
        starts = [0] + sw_idx.tolist()
        starts = sorted(set([s for s in starts if 0 <= s < H.shape[0]]))
        segments = []
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else H.shape[0]
            if e > s:
                segments.append((s, e))
        if not segments:
            segments = [(0, H.shape[0])]

        last_s, last_e = segments[-1]
        if sel == "last_task":
            idx = np.arange(last_s, last_e)
            return idx, f"last_task(steps={last_e - last_s})"

        if sel == "last_task_last_trial":
            idx_task = np.arange(last_s, last_e)
            if idx_task.size > 0:
                tid = trial_id[idx_task]
                last_tid = int(np.max(tid)) if tid.size else -1
                idx2 = idx_task[tid == last_tid]
                # take last contiguous block
                splits = np.where(np.diff(idx2) != 1)[0]
                start = int(splits[-1] + 1) if splits.size else 0
                idx3 = idx2[start:]
                idx_out = idx3 if idx3.size >= 3 else idx_task
                return idx_out, f"last_task_last_trial(trial_id={last_tid}, steps={idx_out.size})"
            else:
                return idx_task, "last_task_last_trial(empty_task)"

        raise ValueError(f"Unknown select={sel!r}")

    # Selection with fallback if too short
    idx, desc = _compute_selection(str(select))
    requested = desc
    if int(min_points) > 0 and idx.size < int(min_points):
        idx2, desc2 = _compute_selection("last_task")
        if idx2.size >= int(min_points):
            idx, desc = idx2, f"{desc2} (fallback_from={requested})"
        else:
            idx3, desc3 = _compute_selection("all")
            idx, desc = idx3, f"{desc3} (fallback_from={requested})"

    meta = dict(
        ckpt_path=str(ckpt_path),
        env_name=str(env_name),
        arch=str(getattr(model_args, "arch", "impala")),
        recurrent_type=str(getattr(model_args, "recurrent_type", "mamba")),
        hidden_size=int(getattr(model_args, "hidden_size", 256)),
        meta_rl=bool(meta_rl),
        meta_trials_per_task=int(meta_trials_per_task),
        meta_attach_task_id=bool(meta_attach_task_id),
        inferred_attach_task_id=bool(inferred_attach_task_id),
        distribution_mode=str(distribution_mode),
        selection=desc,
        selection_requested=str(select),
        min_points=int(min_points),
        start_level=int(start_level),
        num_levels=int(num_levels),
        meta_task_seed=(-1 if meta_task_seed is None else int(meta_task_seed)),
    )
    return H[idx], meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, required=True, help="Path to checkpoint .tar")
    p.add_argument("--env_name", type=str, required=True, help="Procgen env name, e.g. heist/jumper/maze")
    p.add_argument("--device", type=str, default="auto")

    # rollout config
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--meta_force", action="store_true", default=True)
    p.add_argument("--meta_seed_mode", type=str, default="random", choices=["random", "sequential"])
    p.add_argument("--meta_seed_count", type=int, default=1000)
    p.add_argument("--meta_task_seed", type=int, default=None, help="Fix meta task seed (overrides meta_seed_* sampling).")
    p.add_argument("--select", type=str, default="last_task", choices=["all", "last_task", "last_task_last_trial"])
    p.add_argument(
        "--min_points",
        type=int,
        default=2000,
        help="If selected segment has fewer points, auto-fallback to a longer segment.",
    )
    p.add_argument("--start_level", type=int, default=0)
    p.add_argument("--num_levels", type=int, default=1)

    # plotting
    p.add_argument("--burn_in", type=int, default=0, help="Drop first N points before PCA/plot")
    p.add_argument("--max_points", type=int, default=12000, help="Keep only last N points for plotting (after burn-in)")
    p.add_argument("--overlay_alpha", type=float, default=0.06, help="Alpha for density-style overlay")
    p.add_argument("--overlay_lw", type=float, default=1.0)
    p.add_argument("--overlay_cmap", type=str, default="Blues", help="Colormap for time-gradient overlay")
    p.add_argument("--gradient_last", type=int, default=0, help="Overlay time-gradient for last N points (0=off)")
    p.add_argument("--gradient_alpha", type=float, default=1.0)
    p.add_argument("--gradient_lw", type=float, default=1.6)

    # cycle detection
    p.add_argument("--min_period", type=int, default=5)
    p.add_argument("--max_period", type=int, default=800)
    p.add_argument("--close_factor", type=float, default=0.75)

    # output
    p.add_argument("--output_root", type=str, default=".")
    args = p.parse_args()

    device = _resolve_device(str(args.device))
    out_dir = Path(args.output_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    H, meta = rollout_trace_meta(
        ckpt_path=str(args.ckpt_path),
        env_name=str(args.env_name),
        device=device,
        steps=int(args.steps),
        deterministic=bool(args.deterministic),
        meta_force=bool(args.meta_force),
        meta_seed_mode=str(args.meta_seed_mode),
        meta_seed_count=int(args.meta_seed_count),
        meta_task_seed=(None if args.meta_task_seed is None else int(args.meta_task_seed)),
        select=str(args.select),
        min_points=int(args.min_points),
        start_level=int(args.start_level),
        num_levels=int(args.num_levels),
    )

    if H.shape[0] < 10:
        raise RuntimeError(f"Trajectory too short after selection: {H.shape[0]} steps (selection={meta.get('selection')}).")

    # burn-in + tail cropping
    if int(args.burn_in) > 0 and H.shape[0] > int(args.burn_in):
        H = H[int(args.burn_in) :]
    if int(args.max_points) > 0 and H.shape[0] > int(args.max_points):
        H = H[-int(args.max_points) :]

    # cycle detection in raw hidden space
    det = detect_limit_cycle(
        H,
        min_period=int(args.min_period),
        max_period=int(args.max_period),
        close_factor=float(args.close_factor),
    )
    score = float(det.min_dist / max(1e-8, det.step_scale)) if np.isfinite(det.min_dist) and np.isfinite(det.step_scale) else float("inf")

    # PCA
    pca = PCA(n_components=3)
    Z = pca.fit_transform(H)
    evr = pca.explained_variance_ratio_

    # Plot: density-style overlay + optional time-gradient overlay on last window
    fig = plt.figure(figsize=(15, 5))
    pairs = [((0, 1), "PC1-PC2", "tab:blue"), ((1, 2), "PC2-PC3", "tab:red"), ((0, 2), "PC1-PC3", "tab:green")]

    gradient_points = int(args.gradient_last)
    if gradient_points < 0:
        gradient_points = 0
    if gradient_points > 0:
        Zg = Z[-min(gradient_points, Z.shape[0]) :]
    else:
        Zg = None

    for i, ((a, b), name, color) in enumerate(pairs, start=1):
        ax = fig.add_subplot(1, 3, i)
        alpha_path_2d(
            ax,
            Z[:, [a, b]],
            color=color,
            alpha=float(args.overlay_alpha),
            lw=float(args.overlay_lw),
        )

        lc = None
        if Zg is not None and Zg.shape[0] >= 3:
            lc = time_gradient_path_2d(
                ax,
                Zg[:, [a, b]],
                cmap=str(args.overlay_cmap),
                alpha=float(args.gradient_alpha),
                lw=float(args.gradient_lw),
            )
            if lc is not None:
                fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04, label="time (early → late)")

        ax.scatter(Z[0, a], Z[0, b], s=18, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
        ax.scatter(Z[-1, a], Z[-1, b], s=18, c="red", edgecolors="k", linewidths=0.5, zorder=3)

        ax.set_xlabel(f"PC{a+1} ({evr[a]:.3f})")
        ax.set_ylabel(f"PC{b+1} ({evr[b]:.3f})")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    title = (
        f"{meta['env_name']} | rec={meta['recurrent_type']} | mode={meta['distribution_mode']} | "
        f"sel={meta['selection']} | steps={H.shape[0]} | cycle={det.is_cycle} "
        f"(period={det.period}, score={score:.3f})"
    )
    fig.suptitle(title, y=1.02)
    plt.tight_layout()

    stem = f"improved_limit_cycle_{meta['env_name']}_{meta['recurrent_type']}_v2_score{score:.3f}"
    out_png = out_dir / f"{stem}.png"
    out_npz = out_dir / f"{stem}.npz"

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        out_npz,
        hidden=H,
        pca=Z,
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        pca_explained_variance_ratio=evr,
        cycle_is_cycle=bool(det.is_cycle),
        cycle_start_idx=(-1 if det.start_idx is None else int(det.start_idx)),
        cycle_period=(-1 if det.period is None else int(det.period)),
        cycle_min_dist=float(det.min_dist),
        cycle_step_scale=float(det.step_scale),
        cycle_score=float(score),
        **meta,
    )

    print(f"Saved plot: {out_png}")
    print(f"Saved data: {out_npz}")


if __name__ == "__main__":
    main()

