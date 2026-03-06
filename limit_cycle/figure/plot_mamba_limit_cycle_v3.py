"""
Improved limit-cycle visualization v3 for meta-RL recurrent policies (Mamba/GRU).

Key improvements over v2:
- Samples multiple task seeds and picks trajectories with good transient-to-cycle ratio
- Computes "cycle fraction" - what % of the trajectory is inside the detected cycle
- Filters for cases with a cycle but NOT 100% cycle (visible transient phase)
- Saves debug data for all attempts

This addresses the issue where score=0 and everything is dark (entire trajectory is limit cycle).

Typical usage:
  python plot_mamba_limit_cycle_v3.py \
    --ckpt_path /root/logs/ppo/meta-rl-heist-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_85983232.tar \
    --env_name heist --steps 20000 --burn_in 1000 --n_candidates 10 --max_cycle_frac 0.85
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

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
    candidates = []
    for k, v in model_state_dict.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 4:
            continue
        in_ch = int(v.shape[1])
        if in_ch in (3, 4):
            candidates.append((k, v))
    if not candidates:
        return 3
    candidates.sort(key=lambda kv: kv[0])
    return int(candidates[0][1].shape[1])


def build_recurrent_policy(args: Any, envs, device: torch.device):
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
    cycle_fraction: float  # what fraction of trajectory is in the cycle


def detect_limit_cycle_v3(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
) -> CycleDetectionResult:
    """
    Enhanced cycle detection that also estimates cycle_fraction.
    
    cycle_fraction = (T - cycle_start_idx) / T
    This tells us what fraction of the trajectory is inside the detected cycle.
    If cycle_fraction ≈ 1.0, the entire trajectory is a cycle (no transient visible).
    If cycle_fraction ≈ 0.5, half is transient, half is cycle (good for visualization).
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 2):
        return CycleDetectionResult(False, None, None, float("inf"), float("nan"), 0.0)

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
        return CycleDetectionResult(False, None, None, float("inf"), step_scale, 0.0)

    # Find earliest point that closes a cycle with the end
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
    
    # Estimate cycle fraction: how much of trajectory is inside the cycle
    # We look backwards from the end to find where the cycle pattern starts
    if is_cycle and period > 0:
        # Try to find how many full cycles exist by checking periodicity
        # Count how many periods back the pattern holds
        threshold = close_factor * step_scale * 2  # slightly relaxed for multi-period check
        n_cycles = 1
        check_idx = start_idx
        while check_idx - period >= 0:
            prev_idx = check_idx - period
            dist = np.linalg.norm(X[check_idx] - X[prev_idx])
            if dist <= threshold:
                n_cycles += 1
                check_idx = prev_idx
            else:
                break
        
        # The cycle starts at the earliest repeating point
        cycle_start = check_idx
        cycle_fraction = float(T - cycle_start) / float(T)
    else:
        cycle_fraction = 0.0

    return CycleDetectionResult(is_cycle, start_idx, period, min_dist, step_scale, cycle_fraction)


def _segments_2d(XY: np.ndarray) -> np.ndarray:
    return np.stack([XY[:-1], XY[1:]], axis=1)


def alpha_path_2d(ax, XY: np.ndarray, *, color: str, alpha: float, lw: float) -> None:
    if XY.shape[0] < 2:
        return
    segs = _segments_2d(XY)
    lc = LineCollection(segs, colors=[color], linewidths=lw, alpha=alpha)
    ax.add_collection(lc)
    ax.autoscale()


def time_gradient_path_2d(ax, XY: np.ndarray, *, cmap: str, alpha: float, lw: float) -> Optional[LineCollection]:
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


def rollout_single_seed(
    *,
    actor_critic,
    envs,
    device: torch.device,
    steps: int,
    deterministic: bool,
    meta_rl: bool,
    show_progress: bool = False,
    seed_label: str = "",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Run a single rollout and return hidden trajectory + metadata.
    """
    if meta_rl:
        obs, _ = envs.reset()
        masks = torch.zeros(1, 1, device=device)
    else:
        obs = envs.reset()
        masks = torch.ones(1, 1, device=device)

    hxs = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)

    hxs_list = []
    trial_list = []
    switch_list = []
    done_list = []
    reward_list = []

    it = range(int(steps))
    if show_progress and tqdm is not None:
        it = tqdm(it, total=int(steps), desc=f"rollout {seed_label}", dynamic_ncols=True)

    total_reward = 0.0
    for _t in it:
        with torch.no_grad():
            _value, action, _logp, hxs_next = actor_critic.act(obs, hxs, masks, deterministic=deterministic)

        hxs_list.append(hxs_next[0].detach().cpu().numpy())
        obs, reward, done, infos = envs.step(action)
        info0 = infos[0] if infos else {}

        r = reward[0] if hasattr(reward, "__len__") else reward
        total_reward += float(r.item() if hasattr(r, 'item') else r)
        trial_list.append(int(info0.get("trial_id", -1)))
        switch_list.append(bool(info0.get("task_switch", False)))
        done_list.append(bool(np.asarray(done)[0]) if hasattr(done, "__len__") else bool(done))
        reward_list.append(float(r.item() if hasattr(r, 'item') else r))

        if meta_rl:
            masks = torch.tensor([[0.0] if info0.get("task_switch", False) else [1.0]], device=device)
        else:
            masks = torch.tensor([[0.0] if bool(done[0]) else [1.0]], device=device)

        hxs = hxs_next

        if show_progress and tqdm is not None:
            try:
                it.set_postfix({"trial": trial_list[-1], "switch": int(switch_list[-1]), "rew": f"{total_reward:.2f}"})
            except Exception:
                pass

    H = np.asarray(hxs_list, dtype=np.float32)
    trial_id = np.asarray(trial_list, dtype=np.int64)
    task_switch = np.asarray(switch_list, dtype=np.bool_)

    meta = dict(
        total_reward=float(total_reward),
        steps=int(H.shape[0]),
        trial_id=trial_id,
        task_switch=task_switch,
    )
    return H, meta


def run_multi_seed_search(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    steps: int,
    deterministic: bool,
    meta_force: bool,
    meta_seed_mode: str,
    meta_seed_count: int,
    n_candidates: int,
    min_cycle_frac: float,
    max_cycle_frac: float,
    burn_in: int,
    max_points: int,
    min_period: int,
    max_period: int,
    close_factor: float,
    start_level: int,
    num_levels: int,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run multiple candidate rollouts with different seeds and pick the best one.
    
    Best = has a cycle AND cycle_fraction is between min_cycle_frac and max_cycle_frac
    (i.e., not too much cycle, not too little - there's a visible transient).
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise KeyError("Checkpoint must be a dict containing key 'model_state_dict'.")

    ckpt_args_dict = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
    ckpt_args = _as_namespace(ckpt_args_dict)
    state_dict = ckpt["model_state_dict"]

    in_ch = _infer_procgen_input_channels(state_dict)
    inferred_attach_task_id = bool(in_ch == 4)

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

    all_candidates: List[Dict[str, Any]] = []
    best_result = None
    best_H = None
    best_meta = None

    # Generate candidate seeds
    np.random.seed(42)
    candidate_seeds = np.random.choice(meta_seed_count, size=min(n_candidates, meta_seed_count), replace=False).tolist()

    if verbose:
        print(f"Searching {len(candidate_seeds)} candidate seeds for good transient+cycle trajectory...")

    for i, seed in enumerate(candidate_seeds):
        meta_train_seeds = [int(seed)]
        meta_kwargs: Dict[str, Any] = {}
        if meta_rl:
            meta_kwargs = dict(
                meta_rl=True,
                meta_train_seeds=meta_train_seeds,
                meta_trials_per_task=int(meta_trials_per_task),
                meta_attach_task_id=bool(meta_attach_task_id),
                meta_seed_mode="sequential",
            )

        envs, _ = make_lr_venv(
            num_envs=1,
            env_name=env_name,
            seeds=meta_train_seeds,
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

        actor_critic = build_recurrent_policy(model_args, envs, device)
        actor_critic.load_state_dict(state_dict, strict=True)
        actor_critic.eval()

        H_raw, rollout_meta = rollout_single_seed(
            actor_critic=actor_critic,
            envs=envs,
            device=device,
            steps=steps,
            deterministic=deterministic,
            meta_rl=meta_rl,
            show_progress=(verbose and i == 0),  # show progress only for first candidate
            seed_label=f"seed={seed}",
        )
        envs.close()

        # Apply burn-in and max_points
        H = H_raw.copy()
        if burn_in > 0 and H.shape[0] > burn_in:
            H = H[burn_in:]
        if max_points > 0 and H.shape[0] > max_points:
            H = H[-max_points:]

        # Detect cycle
        det = detect_limit_cycle_v3(
            H,
            min_period=min_period,
            max_period=max_period,
            close_factor=close_factor,
        )
        score = float(det.min_dist / max(1e-8, det.step_scale)) if np.isfinite(det.min_dist) and np.isfinite(det.step_scale) else float("inf")

        candidate_info = dict(
            seed=int(seed),
            is_cycle=bool(det.is_cycle),
            cycle_fraction=float(det.cycle_fraction),
            period=det.period,
            score=float(score),
            total_reward=float(rollout_meta["total_reward"]),
            steps_after_trim=int(H.shape[0]),
        )
        all_candidates.append(candidate_info)

        if verbose:
            status = "✓" if det.is_cycle else "✗"
            frac_str = f"{det.cycle_fraction:.2%}" if det.is_cycle else "N/A"
            period_str = f"{det.period}" if det.period else "N/A"
            print(f"  [{i+1}/{len(candidate_seeds)}] seed={seed}: cycle={status}, frac={frac_str}, period={period_str}, score={score:.3f}, rew={rollout_meta['total_reward']:.2f}")

        # Check if this is a good candidate
        is_good = (
            det.is_cycle and
            det.cycle_fraction >= min_cycle_frac and
            det.cycle_fraction <= max_cycle_frac
        )

        if is_good:
            # Prefer candidates with lower cycle_fraction (more transient visible)
            # among those that have a cycle
            if best_result is None or det.cycle_fraction < best_result["cycle_fraction"]:
                best_result = candidate_info
                best_H = H
                best_meta = dict(
                    ckpt_path=str(ckpt_path),
                    env_name=str(env_name),
                    arch=str(model_args.arch),
                    recurrent_type=str(model_args.recurrent_type),
                    hidden_size=int(model_args.hidden_size),
                    meta_rl=bool(meta_rl),
                    meta_trials_per_task=int(meta_trials_per_task),
                    meta_attach_task_id=bool(meta_attach_task_id),
                    distribution_mode=str(distribution_mode),
                    seed=int(seed),
                    cycle_fraction=float(det.cycle_fraction),
                    is_cycle=bool(det.is_cycle),
                    period=det.period,
                    score=float(score),
                    total_reward=float(rollout_meta["total_reward"]),
                )

    # If no good candidate found, pick the one with cycle that has lowest cycle_fraction
    # (or any cycle if none match the fraction criteria)
    if best_result is None:
        cycle_candidates = [c for c in all_candidates if c["is_cycle"]]
        if cycle_candidates:
            # Pick the one with lowest cycle_fraction
            best_cand = min(cycle_candidates, key=lambda c: c["cycle_fraction"])
            if verbose:
                print(f"\nNo candidate in [{min_cycle_frac:.0%}, {max_cycle_frac:.0%}] range. Using seed={best_cand['seed']} with frac={best_cand['cycle_fraction']:.2%}")
            # Re-run this seed to get the trajectory
            seed = best_cand["seed"]
            meta_train_seeds = [int(seed)]
            meta_kwargs = {}
            if meta_rl:
                meta_kwargs = dict(
                    meta_rl=True,
                    meta_train_seeds=meta_train_seeds,
                    meta_trials_per_task=int(meta_trials_per_task),
                    meta_attach_task_id=bool(meta_attach_task_id),
                    meta_seed_mode="sequential",
                )
            envs, _ = make_lr_venv(
                num_envs=1,
                env_name=env_name,
                seeds=meta_train_seeds,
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
            actor_critic = build_recurrent_policy(model_args, envs, device)
            actor_critic.load_state_dict(state_dict, strict=True)
            actor_critic.eval()
            H_raw, rollout_meta = rollout_single_seed(
                actor_critic=actor_critic, envs=envs, device=device, steps=steps,
                deterministic=deterministic, meta_rl=meta_rl, show_progress=False, seed_label=""
            )
            envs.close()
            H = H_raw.copy()
            if burn_in > 0 and H.shape[0] > burn_in:
                H = H[burn_in:]
            if max_points > 0 and H.shape[0] > max_points:
                H = H[-max_points:]
            det = detect_limit_cycle_v3(H, min_period=min_period, max_period=max_period, close_factor=close_factor)
            score = float(det.min_dist / max(1e-8, det.step_scale))
            best_H = H
            best_result = best_cand
            best_meta = dict(
                ckpt_path=str(ckpt_path), env_name=str(env_name), arch=str(model_args.arch),
                recurrent_type=str(model_args.recurrent_type), hidden_size=int(model_args.hidden_size),
                meta_rl=bool(meta_rl), meta_trials_per_task=int(meta_trials_per_task),
                meta_attach_task_id=bool(meta_attach_task_id), distribution_mode=str(distribution_mode),
                seed=int(seed), cycle_fraction=float(det.cycle_fraction), is_cycle=bool(det.is_cycle),
                period=det.period, score=float(score), total_reward=float(rollout_meta["total_reward"]),
            )
        else:
            # No cycle found at all - use the first candidate
            if verbose:
                print("\nNo limit cycle detected in any candidate! Using first candidate.")
            seed = all_candidates[0]["seed"]
            meta_train_seeds = [int(seed)]
            meta_kwargs = {}
            if meta_rl:
                meta_kwargs = dict(
                    meta_rl=True,
                    meta_train_seeds=meta_train_seeds,
                    meta_trials_per_task=int(meta_trials_per_task),
                    meta_attach_task_id=bool(meta_attach_task_id),
                    meta_seed_mode="sequential",
                )
            envs, _ = make_lr_venv(
                num_envs=1,
                env_name=env_name,
                seeds=meta_train_seeds,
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
            actor_critic = build_recurrent_policy(model_args, envs, device)
            actor_critic.load_state_dict(state_dict, strict=True)
            actor_critic.eval()
            H_raw, rollout_meta = rollout_single_seed(
                actor_critic=actor_critic, envs=envs, device=device, steps=steps,
                deterministic=deterministic, meta_rl=meta_rl, show_progress=False, seed_label=""
            )
            envs.close()
            H = H_raw.copy()
            if burn_in > 0 and H.shape[0] > burn_in:
                H = H[burn_in:]
            if max_points > 0 and H.shape[0] > max_points:
                H = H[-max_points:]
            det = detect_limit_cycle_v3(H, min_period=min_period, max_period=max_period, close_factor=close_factor)
            score = float(det.min_dist / max(1e-8, det.step_scale)) if np.isfinite(det.min_dist) else float("inf")
            best_H = H
            best_result = all_candidates[0]
            best_meta = dict(
                ckpt_path=str(ckpt_path), env_name=str(env_name), arch=str(model_args.arch),
                recurrent_type=str(model_args.recurrent_type), hidden_size=int(model_args.hidden_size),
                meta_rl=bool(meta_rl), meta_trials_per_task=int(meta_trials_per_task),
                meta_attach_task_id=bool(meta_attach_task_id), distribution_mode=str(distribution_mode),
                seed=int(seed), cycle_fraction=float(det.cycle_fraction), is_cycle=bool(det.is_cycle),
                period=det.period, score=float(score), total_reward=float(rollout_meta["total_reward"]),
            )

    if verbose:
        print(f"\nSelected: seed={best_meta['seed']}, cycle_frac={best_meta['cycle_fraction']:.2%}, score={best_meta['score']:.3f}")
        
        # Check if all candidates have similar high cycle_fraction (suggests model enters cycle immediately)
        fracs = [c['cycle_fraction'] for c in all_candidates if c['is_cycle']]
        if fracs and min(fracs) > 0.9:
            print(f"\n[INFO] All candidates have cycle_frac > 90% (min={min(fracs):.1%}).")
            print("       This means the model enters limit cycle almost immediately with no visible transient.")
            print("       Try: --burn_in 0 to see the initial steps, or --stochastic for more variability.")

    return best_H, best_meta, all_candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, required=True, help="Path to checkpoint .tar")
    p.add_argument("--env_name", type=str, required=True, help="Procgen env name, e.g. heist/jumper/maze")
    p.add_argument("--device", type=str, default="auto")

    # rollout config
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy (default: stochastic)")
    p.add_argument("--stochastic", action="store_true", default=False, help="Force stochastic policy")
    p.add_argument("--meta_force", action="store_true", default=True)
    p.add_argument("--meta_seed_mode", type=str, default="random", choices=["random", "sequential"])
    p.add_argument("--meta_seed_count", type=int, default=1000)
    p.add_argument("--start_level", type=int, default=0)
    p.add_argument("--num_levels", type=int, default=1)

    # Multi-seed search
    p.add_argument("--n_candidates", type=int, default=10, help="Number of seed candidates to try")
    p.add_argument("--min_cycle_frac", type=float, default=0.3, help="Minimum cycle fraction to accept")
    p.add_argument("--max_cycle_frac", type=float, default=0.85, help="Maximum cycle fraction to accept (want some transient)")

    # plotting
    p.add_argument("--burn_in", type=int, default=1000, help="Drop first N points before PCA/plot")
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

    # Determine deterministic mode: --stochastic overrides --deterministic
    use_deterministic = bool(args.deterministic) and not bool(args.stochastic)
    
    H, meta, all_candidates = run_multi_seed_search(
        ckpt_path=str(args.ckpt_path),
        env_name=str(args.env_name),
        device=device,
        steps=int(args.steps),
        deterministic=use_deterministic,
        meta_force=bool(args.meta_force),
        meta_seed_mode=str(args.meta_seed_mode),
        meta_seed_count=int(args.meta_seed_count),
        n_candidates=int(args.n_candidates),
        min_cycle_frac=float(args.min_cycle_frac),
        max_cycle_frac=float(args.max_cycle_frac),
        burn_in=int(args.burn_in),
        max_points=int(args.max_points),
        min_period=int(args.min_period),
        max_period=int(args.max_period),
        close_factor=float(args.close_factor),
        start_level=int(args.start_level),
        num_levels=int(args.num_levels),
        verbose=True,
    )

    if H.shape[0] < 10:
        raise RuntimeError(f"Trajectory too short: {H.shape[0]} steps.")

    # Cycle detection for plotting info
    det = detect_limit_cycle_v3(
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

    # Plot
    fig = plt.figure(figsize=(15, 5))
    pairs = [((0, 1), "PC1-PC2", "tab:blue"), ((1, 2), "PC2-PC3", "tab:red"), ((0, 2), "PC1-PC3", "tab:green")]

    gradient_points = int(args.gradient_last)
    if gradient_points < 0:
        gradient_points = 0
    if gradient_points > 0:
        Zg = Z[-min(gradient_points, Z.shape[0]):]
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
        f"{meta['env_name']} | rec={meta['recurrent_type']} | seed={meta['seed']} | "
        f"steps={H.shape[0]} | cycle_frac={det.cycle_fraction:.1%} | "
        f"period={det.period} | score={score:.3f}"
    )
    fig.suptitle(title, y=1.02)
    plt.tight_layout()

    stem = f"limit_cycle_v3_{meta['env_name']}_{meta['recurrent_type']}_seed{meta['seed']}_frac{det.cycle_fraction:.2f}"
    out_png = out_dir / f"{stem}.png"
    out_npz = out_dir / f"{stem}.npz"
    out_candidates = out_dir / f"{stem}_candidates.npz"

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Remove keys from meta that we're setting explicitly to avoid duplicates
    meta_filtered = {k: v for k, v in meta.items() if not isinstance(v, np.ndarray) and k not in [
        'cycle_fraction', 'is_cycle', 'period', 'score'
    ]}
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
        cycle_fraction=float(det.cycle_fraction),
        cycle_score=float(score),
        **meta_filtered,
    )

    # Save all candidates info for debugging
    np.savez_compressed(
        out_candidates,
        candidates=[c for c in all_candidates],
    )

    print(f"Saved plot: {out_png}")
    print(f"Saved data: {out_npz}")
    print(f"Saved candidates: {out_candidates}")


if __name__ == "__main__":
    main()
