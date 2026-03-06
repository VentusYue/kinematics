#!/usr/bin/env python
"""
Limit Cycle Analysis for Meta-RL RNN Policies (Two-Step Approach)

Step 1: Screen seeds to find good limit cycles
  - Run multiple seeds, collect meta-episode data
  - Evaluate quality: more loops, better overlap, closer to quadrilateral shape
  - Save data for top candidates

Step 2: Perturbation visualization for top seeds
  - For best seeds, add perturbations to neural state at random loops
  - This creates non-overlapping but close trajectories for better visualization

Usage:
    conda activate ede
    
    # Step 1: Screen seeds
    python analyze_limit_cycle.py --step screen --env_name coinrun --num_seeds 20
    
    # Step 2: Visualize with perturbations (auto-selects top 5)
    python analyze_limit_cycle.py --step visualize --env_name coinrun --top_k 5
"""

import os
import sys
import argparse
import json
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Tuple, Any
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
import csv

# Optional progress bar
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Allow imports from parent directory
sys.path.append("/root/backup/kinematics")

from level_replay.model import Policy
from level_replay.envs import make_lr_venv


# =============================================================================
# Configuration and Data Structures
# =============================================================================

@dataclass
class PathConfig:
    """Path configuration for inputs and outputs"""
    ckpt_base: str = "/root/logs/ppo"
    output_root: str = "/root/backup/kinematics/dev_rnn/limit_cycle_results"
    
    # Checkpoint paths for each environment
    CKPT_MAP: Dict[str, str] = field(default_factory=lambda: {
        "bossfight": "/root/logs/ppo/meta-rl-bossfight-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_167903232.tar",
        "caveflyer": "/root/logs/ppo/meta-rl-caveflyer-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199884800.tar",
        "coinrun": "/root/logs/ppo/meta-rl-coinrun-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_193331200.tar",
        "heist": "/root/logs/ppo/meta-rl-heist-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199753728.tar",
        "jumper": "/root/logs/ppo/meta-rl-jumper-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_191758336.tar",
        "maze": "/root/logs/ppo/meta-rl-maze-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_198967296.tar",
    })
    
    def get_ckpt_path(self, env_name: str) -> str:
        return self.CKPT_MAP[env_name]
    
    def get_env_output_dir(self, env_name: str) -> str:
        return os.path.join(self.output_root, env_name)
    
    def get_env_frames_dir(self, env_name: str) -> str:
        return os.path.join(self.get_env_output_dir(env_name), "env_frames")
    
    def get_trajectories_dir(self, env_name: str) -> str:
        return os.path.join(self.get_env_output_dir(env_name), "trajectories")
    
    def get_plots_dir(self, env_name: str) -> str:
        return os.path.join(self.get_env_output_dir(env_name), "plots")
    
    def get_screen_results_path(self, env_name: str) -> str:
        return os.path.join(self.get_env_output_dir(env_name), "screen_results.json")
    
    def ensure_dirs(self, env_name: str):
        """Create all required directories for an environment"""
        for path in [
            self.get_env_output_dir(env_name),
            self.get_env_frames_dir(env_name),
            self.get_trajectories_dir(env_name),
            self.get_plots_dir(env_name),
        ]:
            os.makedirs(path, exist_ok=True)


@dataclass
class ScreenResult:
    """Result from Step 1: screening a seed"""
    level_seed: int
    total_steps: int
    num_loops: int  # Number of complete loops (trials)
    loop_lengths: List[int]  # Length of each loop
    
    # Episode length statistics (single episode = one trial)
    episode_len_min: int
    episode_len_max: int
    episode_len_mean: float
    episode_len_std: float
    
    # Quality metrics
    overlap_score: float  # Lower is better - how well loops overlap
    shape_score: float  # Lower is better - closer to smooth quadrilateral
    consistency_score: float  # Lower is better - variance in loop lengths
    combined_score: float  # Overall quality score (lower is better)
    
    # Periodicity detection
    periodicity_score: float
    detected_period: Optional[int]
    is_cycle: bool
    
    # PCA variance explained
    pca_var_ratio: List[float]  # [PC1, PC2, PC3] explained variance ratio
    
    # Data paths
    data_path: str  # Path to saved .npz file


# =============================================================================
# Model Loading
# =============================================================================

def build_recurrent_policy(args, obs_shape, num_actions, device):
    """Build the recurrent policy model"""
    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs={
            "recurrent": True,
            "hidden_size": args.hidden_size,
            "recurrent_type": str(getattr(args, "recurrent_type", "rnn")),
        },
    )
    actor_critic.to(device)
    return actor_critic


def load_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[Dict, Any]:
    """Load checkpoint and extract saved args"""
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    return checkpoint, saved_args


def create_env_and_policy(ckpt_path: str, env_name: str, level_seed: int, device: torch.device):
    """Create environment and load policy from checkpoint"""
    checkpoint, saved_args = load_checkpoint(ckpt_path, device)
    
    class _Args:
        pass
    
    args = _Args()
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    if args.arch == "large":
        args.arch = "impala"
    args.recurrent_type = str(saved_args.get("recurrent_type", "rnn"))
    meta_attach_task_id = bool(saved_args.get("meta_attach_task_id", False))
    
    # Env args
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.distribution_mode = str(saved_args.get("distribution_mode", "easy"))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))
    args.reward_mode = str(saved_args.get("reward_mode", "env"))
    args.reward_step_penalty = float(saved_args.get("reward_step_penalty", 0.01))
    args.reward_success_speed_bonus = float(saved_args.get("reward_success_speed_bonus", 0.0))
    args.reward_success_speed_max_steps = int(saved_args.get("reward_success_speed_max_steps", 500))
    args.reward_success_threshold = float(saved_args.get("reward_success_threshold", 0.0))
    
    # Create environment
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[level_seed],
        device=device,
        num_levels=1,
        start_level=int(level_seed),
        no_ret_normalization=args.no_ret_normalization,
        distribution_mode=args.distribution_mode,
        paint_vel_info=args.paint_vel_info,
        use_sequential_levels=args.use_sequential_levels,
        reward_mode=args.reward_mode,
        reward_step_penalty=args.reward_step_penalty,
        reward_success_speed_bonus=args.reward_success_speed_bonus,
        reward_success_speed_max_steps=args.reward_success_speed_max_steps,
        reward_success_threshold=args.reward_success_threshold,
        attach_task_id=False,
    )
    
    num_actions = envs.action_space.n
    base_obs_shape = envs.observation_space.shape
    if meta_attach_task_id:
        obs_shape = (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2])
    else:
        obs_shape = base_obs_shape
    
    actor_critic = build_recurrent_policy(args, obs_shape, num_actions, device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    
    return envs, actor_critic, args, meta_attach_task_id


# =============================================================================
# Step 1: Screening - Data Collection
# =============================================================================

def collect_meta_episode_clean(
    ckpt_path: str,
    env_name: str,
    level_seed: int,
    device: torch.device,
    max_steps: int = 1000,
    deterministic: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Collect hidden states for a meta-episode (no perturbation).
    
    Returns:
        hidden_states: (T, hidden_size)
        actions: (T,)
        rewards: (T,)
        loop_boundaries: list of step indices where each loop ends
    """
    envs, actor_critic, args, meta_attach_task_id = create_env_and_policy(
        ckpt_path, env_name, level_seed, device
    )
    
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    
    hidden_size = actor_critic.recurrent_hidden_state_size
    rnn_h = torch.zeros(1, hidden_size, device=device)
    masks = torch.zeros(1, 1, device=device)  # First step: fresh task
    
    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        if not meta_attach_task_id:
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)
    
    all_hidden = []
    all_actions = []
    all_rewards = []
    loop_boundaries = []
    
    step = 0
    
    while step < max_steps:
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(level_seed))
            _, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=deterministic)
        
        obs, reward, done, _infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]
        
        all_hidden.append(rnn_h[0].cpu().numpy())
        all_actions.append(int(action.item()) if hasattr(action, "item") else int(action[0]))
        all_rewards.append(float(reward[0].item()) if hasattr(reward[0], "item") else float(reward[0]))
        
        step += 1
        masks = torch.ones(1, 1, device=device)
        
        if bool(done[0]):
            loop_boundaries.append(step)
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
    
    envs.close()
    
    return (
        np.array(all_hidden, dtype=np.float32),
        np.array(all_actions, dtype=np.int64),
        np.array(all_rewards, dtype=np.float32),
        loop_boundaries,
    )


def compute_overlap_score(pca_traj: np.ndarray, loop_boundaries: List[int]) -> float:
    """
    Compute how well the loops overlap in PCA space.
    Lower score = better overlap.
    
    Method: For each point in later loops, find distance to nearest point in first loop.
    """
    if len(loop_boundaries) < 2:
        return float('inf')
    
    # Get first loop as reference
    first_loop = pca_traj[:loop_boundaries[0], :2]  # Use PC1-PC2
    if len(first_loop) < 5:
        return float('inf')
    
    # Compare other loops to first loop
    distances = []
    starts = [0] + loop_boundaries[:-1]
    ends = loop_boundaries
    
    for i, (start, end) in enumerate(zip(starts[1:], ends[1:]), 1):
        loop = pca_traj[start:end, :2]
        for point in loop:
            # Find distance to nearest point in first loop
            dists = np.linalg.norm(first_loop - point, axis=1)
            distances.append(np.min(dists))
    
    if not distances:
        return float('inf')
    
    return float(np.mean(distances))


def compute_shape_score(pca_traj: np.ndarray, loop_boundaries: List[int]) -> float:
    """
    Compute shape quality - lower score means closer to smooth quadrilateral.
    
    Method: Measure angular changes along trajectory. 
    Smooth quadrilateral has ~4 major turns, not many small turns.
    """
    if len(loop_boundaries) < 1:
        return float('inf')
    
    # Use first loop
    first_loop = pca_traj[:loop_boundaries[0], :2]
    if len(first_loop) < 10:
        return float('inf')
    
    # Compute direction changes
    diffs = np.diff(first_loop, axis=0)
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)  # Avoid division by zero
    directions = diffs / norms
    
    # Compute angle changes
    dot_products = np.sum(directions[:-1] * directions[1:], axis=1)
    dot_products = np.clip(dot_products, -1, 1)
    angles = np.arccos(dot_products)  # Radians
    
    # Good shape: few large turns, not many small turns
    # Score based on variance of angles (lower variance = smoother)
    # Also penalize too many significant turns
    significant_turns = np.sum(angles > 0.3)  # ~17 degrees
    angle_variance = np.var(angles)
    
    # Ideal: ~4 significant turns, low variance
    turn_penalty = abs(significant_turns - 4) * 0.1
    
    return float(angle_variance + turn_penalty)


def compute_consistency_score(loop_boundaries: List[int]) -> float:
    """
    Compute consistency of loop lengths.
    Lower score = more consistent loop lengths.
    """
    if len(loop_boundaries) < 2:
        return float('inf')
    
    starts = [0] + loop_boundaries[:-1]
    ends = loop_boundaries
    lengths = [end - start for start, end in zip(starts, ends)]
    
    if len(lengths) < 2:
        return float('inf')
    
    # Coefficient of variation (CV)
    mean_len = np.mean(lengths)
    std_len = np.std(lengths)
    
    if mean_len < 1:
        return float('inf')
    
    return float(std_len / mean_len)


def detect_limit_cycle(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 400,
    close_factor: float = 0.75,
    tail_steps: int = 300,
    min_tail_step_scale: float = 1e-3,
    min_tail_std: float = 1e-3,
) -> Tuple[bool, Optional[int], float, float]:
    """
    Periodicity / limit-cycle heuristic detection.
    
    Returns: (is_cycle, period, score, step_scale)
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 2):
        return False, None, float("inf"), 0.0

    T = X.shape[0]
    max_period = int(min(max_period, T - 2))
    min_period = int(max(1, min_period))
    if max_period <= min_period:
        return False, None, float("inf"), 0.0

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
        return False, None, float("inf"), step_scale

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
        return False, None, float("inf"), step_scale

    score = best_mean / max(1e-8, step_scale)
    is_cycle = bool(score <= float(close_factor))

    return is_cycle, best_lag, score, step_scale


def screen_single_seed(
    env_name: str,
    level_seed: int,
    ckpt_path: str,
    config: PathConfig,
    device: torch.device,
    max_steps: int = 1000,
) -> ScreenResult:
    """Screen a single seed and compute quality metrics."""
    
    # Collect data
    hidden_states, actions, rewards, loop_boundaries = collect_meta_episode_clean(
        ckpt_path=ckpt_path,
        env_name=env_name,
        level_seed=level_seed,
        device=device,
        max_steps=max_steps,
    )
    
    # PCA transform
    pca = PCA(n_components=3)
    if hidden_states.shape[0] >= 3:
        pca_traj = pca.fit_transform(hidden_states)
        pca_var_ratio = pca.explained_variance_ratio_.tolist()
    else:
        pca_traj = np.zeros((hidden_states.shape[0], 3))
        pca_var_ratio = [0.0, 0.0, 0.0]
    
    # Compute loop lengths (each loop = one episode/trial)
    starts = [0] + loop_boundaries[:-1] if loop_boundaries else [0]
    ends = loop_boundaries if loop_boundaries else [len(hidden_states)]
    loop_lengths = [end - start for start, end in zip(starts, ends)]
    
    # Episode length statistics
    if loop_lengths:
        episode_len_min = int(min(loop_lengths))
        episode_len_max = int(max(loop_lengths))
        episode_len_mean = float(np.mean(loop_lengths))
        episode_len_std = float(np.std(loop_lengths))
    else:
        episode_len_min = 0
        episode_len_max = 0
        episode_len_mean = 0.0
        episode_len_std = 0.0
    
    # Compute quality scores
    overlap_score = compute_overlap_score(pca_traj, loop_boundaries)
    shape_score = compute_shape_score(pca_traj, loop_boundaries)
    consistency_score = compute_consistency_score(loop_boundaries)
    
    # Periodicity detection
    is_cycle, period, periodicity_score, step_scale = detect_limit_cycle(hidden_states)
    
    # Combined score (lower is better)
    # Weight: overlap most important, then consistency, then shape
    combined_score = (
        overlap_score * 1.0 +
        consistency_score * 0.5 +
        shape_score * 0.3 +
        (0 if is_cycle else 10)  # Penalty for no cycle
    )
    
    # Save data
    data_path = os.path.join(
        config.get_trajectories_dir(env_name),
        f"seed_{level_seed}_data.npz"
    )
    np.savez_compressed(
        data_path,
        hidden_states=hidden_states,
        pca_trajectory=pca_traj,
        actions=actions,
        rewards=rewards,
        loop_boundaries=np.array(loop_boundaries),
        loop_lengths=np.array(loop_lengths),
    )
    
    return ScreenResult(
        level_seed=level_seed,
        total_steps=len(hidden_states),
        num_loops=len(loop_boundaries),
        loop_lengths=loop_lengths,
        episode_len_min=episode_len_min,
        episode_len_max=episode_len_max,
        episode_len_mean=episode_len_mean,
        episode_len_std=episode_len_std,
        overlap_score=overlap_score,
        shape_score=shape_score,
        consistency_score=consistency_score,
        combined_score=combined_score,
        periodicity_score=periodicity_score,
        detected_period=period,
        is_cycle=is_cycle,
        pca_var_ratio=pca_var_ratio,
        data_path=data_path,
    )


def render_env_frame(env_name: str, level_seed: int, save_path: str) -> np.ndarray:
    """Render the initial frame of a specific level_seed environment"""
    from procgen import ProcgenEnv
    
    env = ProcgenEnv(
        num_envs=1,
        env_name=env_name,
        num_levels=1,
        start_level=level_seed,
        distribution_mode="easy",
    )
    
    obs = env.reset()
    frame = obs["rgb"][0]  # shape: (64, 64, 3)
    
    plt.figure(figsize=(4, 4))
    plt.imshow(frame)
    plt.axis("off")
    plt.title(f"{env_name} seed={level_seed}")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    env.close()
    return frame


def plot_debug_trajectory(
    pca_traj: np.ndarray, 
    loop_boundaries: List[int], 
    save_path: str,
    title: str = "Debug Trajectory"
):
    """Plot trajectory with loops colored differently (for debugging)."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, min(10, len(loop_boundaries) + 1)))
    
    starts = [0] + list(loop_boundaries[:-1]) if loop_boundaries else [0]
    ends = list(loop_boundaries) if loop_boundaries else [len(pca_traj)]
    
    for i, (start, end) in enumerate(zip(starts, ends)):
        loop = pca_traj[start:end, :2]
        color = colors[i % len(colors)]
        ax.plot(loop[:, 0], loop[:, 1], color=color, alpha=0.6, linewidth=1.0,
                label=f"Loop {i} (len={end-start})")
    
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def run_screening(
    env_name: str,
    config: PathConfig,
    device: torch.device,
    seed_start: int = 0,
    num_seeds: int = 20,
    max_steps: int = 1000,
    show_progress: bool = True,
) -> List[ScreenResult]:
    """
    Step 1: Screen multiple seeds to find best limit cycles.
    """
    import time
    
    config.ensure_dirs(env_name)
    ckpt_path = config.get_ckpt_path(env_name)
    
    print(f"\n{'='*60}")
    print(f"STEP 1: SCREENING - {env_name.upper()}")
    print(f"{'='*60}")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Seeds: {seed_start} to {seed_start + num_seeds - 1}")
    print(f"  Max steps per seed: {max_steps}")
    print(f"{'='*60}")
    
    results = []
    start_time = time.time()
    
    seeds = list(range(seed_start, seed_start + num_seeds))
    
    if show_progress and tqdm is not None:
        pbar = tqdm(seeds, desc=f"Screening ({env_name})")
    else:
        pbar = seeds
    
    for seed in pbar:
        try:
            # Render env frame
            frame_path = os.path.join(config.get_env_frames_dir(env_name), f"seed_{seed}.png")
            try:
                render_env_frame(env_name, seed, frame_path)
            except Exception as e:
                print(f"Warning: Could not render frame for seed {seed}: {e}")
            
            # Screen seed
            result = screen_single_seed(
                env_name=env_name,
                level_seed=seed,
                ckpt_path=ckpt_path,
                config=config,
                device=device,
                max_steps=max_steps,
            )
            results.append(result)
            
            # Update progress
            if show_progress and tqdm is not None and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix({
                    'loops': result.num_loops,
                    'ep_len': f"{result.episode_len_mean:.0f}",
                    'overlap': f"{result.overlap_score:.3f}",
                    'cycle': 'Y' if result.is_cycle else 'N',
                })
            
            # Save debug plot
            data = np.load(result.data_path)
            debug_path = os.path.join(
                config.get_plots_dir(env_name),
                f"seed_{seed}_debug.png"
            )
            plot_debug_trajectory(
                data['pca_trajectory'],
                data['loop_boundaries'].tolist(),
                debug_path,
                title=f"{env_name} seed={seed} (loops={result.num_loops}, overlap={result.overlap_score:.3f})"
            )
            
        except Exception as e:
            print(f"\nError screening seed {seed}: {e}")
            import traceback
            traceback.print_exc()
    
    # Sort by combined score
    results.sort(key=lambda r: r.combined_score)
    
    # Compute aggregate statistics across all seeds
    all_episode_lengths = []
    for r in results:
        all_episode_lengths.extend(r.loop_lengths)
    
    env_stats = {
        "env_name": env_name,
        "max_steps_per_seed": max_steps,
        "num_seeds_screened": len(results),
        "seeds_with_cycles": sum(1 for r in results if r.is_cycle),
        # Episode length stats (single episode = one trial completing a task)
        "episode_length": {
            "min": int(min(all_episode_lengths)) if all_episode_lengths else 0,
            "max": int(max(all_episode_lengths)) if all_episode_lengths else 0,
            "mean": float(np.mean(all_episode_lengths)) if all_episode_lengths else 0.0,
            "std": float(np.std(all_episode_lengths)) if all_episode_lengths else 0.0,
            "median": float(np.median(all_episode_lengths)) if all_episode_lengths else 0.0,
            "p10": float(np.percentile(all_episode_lengths, 10)) if all_episode_lengths else 0.0,
            "p90": float(np.percentile(all_episode_lengths, 90)) if all_episode_lengths else 0.0,
            "total_episodes": len(all_episode_lengths),
        },
        # Loops per seed stats
        "loops_per_seed": {
            "min": min(r.num_loops for r in results) if results else 0,
            "max": max(r.num_loops for r in results) if results else 0,
            "mean": float(np.mean([r.num_loops for r in results])) if results else 0.0,
        },
        # Quality score stats
        "combined_score": {
            "min": min(r.combined_score for r in results) if results else float('inf'),
            "max": max(r.combined_score for r in results) if results else float('inf'),
            "mean": float(np.mean([r.combined_score for r in results])) if results else float('inf'),
        },
        # Top 5 seeds
        "top_5_seeds": [
            {
                "seed": r.level_seed,
                "num_loops": r.num_loops,
                "episode_len_mean": r.episode_len_mean,
                "combined_score": r.combined_score,
                "is_cycle": r.is_cycle,
            }
            for r in results[:5]
        ],
    }
    
    # Save results
    results_path = config.get_screen_results_path(env_name)
    with open(results_path, 'w') as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    
    # Save environment stats
    stats_path = os.path.join(config.get_env_output_dir(env_name), "env_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(env_stats, f, indent=2)
    
    # Print summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"SCREENING COMPLETE - {env_name.upper()} ({elapsed:.1f}s)")
    print(f"{'='*60}")
    print(f"\n[Config]")
    print(f"  Max steps per seed: {max_steps}")
    print(f"  Plot range: 100% of trajectory (all loops)")
    
    print(f"\n[Screening Results]")
    print(f"  Total seeds screened: {len(results)}")
    print(f"  Seeds with cycles: {sum(1 for r in results if r.is_cycle)}")
    
    print(f"\n[Episode Length Statistics] (single episode = one trial)")
    ep = env_stats["episode_length"]
    print(f"  Total episodes collected: {ep['total_episodes']}")
    print(f"  Min:    {ep['min']:>6} steps")
    print(f"  Max:    {ep['max']:>6} steps")
    print(f"  Mean:   {ep['mean']:>6.1f} steps")
    print(f"  Std:    {ep['std']:>6.1f} steps")
    print(f"  Median: {ep['median']:>6.1f} steps")
    print(f"  P10:    {ep['p10']:>6.1f} steps")
    print(f"  P90:    {ep['p90']:>6.1f} steps")
    
    print(f"\n[Loops per Seed]")
    lps = env_stats["loops_per_seed"]
    print(f"  Min:  {lps['min']}")
    print(f"  Max:  {lps['max']}")
    print(f"  Mean: {lps['mean']:.1f}")
    
    print(f"\n[Top 5 Seeds] (by combined score, lower=better)")
    for i, r in enumerate(results[:5]):
        print(f"  {i+1}. seed={r.level_seed:>3}: loops={r.num_loops:>2}, "
              f"ep_len={r.episode_len_mean:>5.1f}±{r.episode_len_std:>4.1f}, "
              f"overlap={r.overlap_score:.3f}, "
              f"score={r.combined_score:.3f}")
    
    print(f"\n[Output Files]")
    print(f"  Results: {results_path}")
    print(f"  Stats:   {stats_path}")
    print(f"  Plots:   {config.get_plots_dir(env_name)}/")
    print(f"{'='*60}")
    
    return results


# =============================================================================
# Step 2: Perturbation Visualization (Mid-Loop Perturbation)
# =============================================================================

def collect_trajectory_with_mid_loop_perturbation(
    ckpt_path: str,
    env_name: str,
    level_seed: int,
    device: torch.device,
    max_steps: int = 1000,
    perturb_loops: List[int] = None,  # Which loops to perturb at start, e.g., [3, 8]
    perturb_scale: float = 1.0,
    perturb_seed: int = 42,
    deterministic: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int], List[int]]:
    """
    Collect hidden states with perturbations added at the START of specified loops.
    
    This is the key method for limit cycle visualization:
    - Run a single trajectory with multiple loops
    - At the start of certain loops (e.g., loop 3 and loop 8), add noise to hidden state
    - The perturbed segments will deviate from the main cycle but converge back
    - This creates visible "parallel lines" showing the limit cycle structure
    
    Args:
        perturb_loops: List of loop indices (0-indexed) where perturbation is added
                       e.g., [2, 7] means perturb at start of 3rd and 8th loops
        perturb_scale: Scale of Gaussian noise added to hidden state
        perturb_seed: Random seed for reproducible perturbation
    
    Returns:
        hidden_states, actions, rewards, loop_boundaries, perturb_step_indices
    """
    envs, actor_critic, args, meta_attach_task_id = create_env_and_policy(
        ckpt_path, env_name, level_seed, device
    )
    
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    
    hidden_size = actor_critic.recurrent_hidden_state_size
    rnn_h = torch.zeros(1, hidden_size, device=device)
    masks = torch.zeros(1, 1, device=device)
    
    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        if not meta_attach_task_id:
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)
    
    # Set random seed for perturbations
    rng = np.random.RandomState(perturb_seed)
    
    all_hidden = []
    all_actions = []
    all_rewards = []
    loop_boundaries = []
    perturb_step_indices = []  # Track which steps had perturbation
    
    step = 0
    current_loop = 0  # Track which loop we're in
    
    if perturb_loops is None:
        perturb_loops = []
    perturb_loops_set = set(perturb_loops)
    
    while step < max_steps:
        # Check if we should add perturbation at start of this loop
        # We do this right after episode reset (at the start of a new loop)
        if current_loop in perturb_loops_set and (len(loop_boundaries) == current_loop):
            # This is the first step of a loop we want to perturb
            noise = torch.from_numpy(
                rng.randn(1, hidden_size).astype(np.float32) * perturb_scale
            ).to(device)
            rnn_h = rnn_h + noise
            perturb_step_indices.append(step)
        
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(level_seed))
            _, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=deterministic)
        
        obs, reward, done, _infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]
        
        all_hidden.append(rnn_h[0].cpu().numpy())
        all_actions.append(int(action.item()) if hasattr(action, "item") else int(action[0]))
        all_rewards.append(float(reward[0].item()) if hasattr(reward[0], "item") else float(reward[0]))
        
        step += 1
        masks = torch.ones(1, 1, device=device)
        
        if bool(done[0]):
            loop_boundaries.append(step)
            current_loop += 1
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
    
    envs.close()
    
    return (
        np.array(all_hidden, dtype=np.float32),
        np.array(all_actions, dtype=np.int64),
        np.array(all_rewards, dtype=np.float32),
        loop_boundaries,
        perturb_step_indices,
    )


def collect_clean_and_perturbed_trajectories(
    ckpt_path: str,
    env_name: str,
    level_seed: int,
    device: torch.device,
    max_steps: int = 1000,
    num_perturb_loops: int = 2,
    perturb_scale: float = 1.0,
    perturb_seed: int = 42,
) -> Dict:
    """
    Collect both clean and perturbed trajectories for comparison.
    
    Strategy:
    1. First collect a clean trajectory to see how many loops we have
    2. Then collect a perturbed trajectory with noise at random loops
    3. Both use the same PCA (fitted on clean)
    
    Args:
        num_perturb_loops: Number of loops to add perturbation
        perturb_scale: Scale of perturbation noise
    
    Returns:
        Dict with clean and perturbed trajectory data
    """
    # Step 1: Collect clean trajectory
    hidden_clean, actions_clean, rewards_clean, loops_clean, _ = collect_trajectory_with_mid_loop_perturbation(
        ckpt_path=ckpt_path,
        env_name=env_name,
        level_seed=level_seed,
        device=device,
        max_steps=max_steps,
        perturb_loops=[],  # No perturbation
        perturb_scale=0.0,
    )
    
    num_loops = len(loops_clean)
    if num_loops < 3:
        print(f"  Warning: Only {num_loops} loops, too few for perturbation visualization")
        perturb_loops = []
    else:
        # Select random loops to perturb (avoid first and last loop)
        available_loops = list(range(1, num_loops - 1))  # Exclude loop 0 and last loop
        rng = np.random.RandomState(perturb_seed)
        num_to_select = min(num_perturb_loops, len(available_loops))
        perturb_loops = sorted(rng.choice(available_loops, size=num_to_select, replace=False).tolist())
    
    print(f"  Total loops: {num_loops}, perturbing at loops: {perturb_loops}")
    
    # Step 2: Collect perturbed trajectory
    hidden_perturbed, actions_perturbed, rewards_perturbed, loops_perturbed, perturb_steps = collect_trajectory_with_mid_loop_perturbation(
        ckpt_path=ckpt_path,
        env_name=env_name,
        level_seed=level_seed,
        device=device,
        max_steps=max_steps,
        perturb_loops=perturb_loops,
        perturb_scale=perturb_scale,
        perturb_seed=perturb_seed,
    )
    
    # Fit PCA on clean trajectory
    pca = PCA(n_components=3)
    pca_clean = pca.fit_transform(hidden_clean)
    pca_perturbed = pca.transform(hidden_perturbed)
    
    return {
        'clean': {
            'hidden_states': hidden_clean,
            'pca_trajectory': pca_clean,
            'loop_boundaries': loops_clean,
        },
        'perturbed': {
            'hidden_states': hidden_perturbed,
            'pca_trajectory': pca_perturbed,
            'loop_boundaries': loops_perturbed,
            'perturb_loops': perturb_loops,
            'perturb_step_indices': perturb_steps,
        },
        'pca': pca,
        'num_loops': num_loops,
        'perturb_scale': perturb_scale,
    }


def plot_limit_cycle_clean(
    pca_traj: np.ndarray,
    loop_boundaries: List[int],
    save_path: str,
    title: str = "",
    color: str = '#2E86AB',
):
    """
    Plot a clean limit cycle trajectory.
    All loops overlaid with same color, creating density effect.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    starts = [0] + list(loop_boundaries[:-1]) if loop_boundaries else [0]
    ends = list(loop_boundaries) if loop_boundaries else [len(pca_traj)]
    
    for start, end in zip(starts, ends):
        loop = pca_traj[start:end, :2]
        ax.plot(loop[:, 0], loop[:, 1], color=color, alpha=0.4, linewidth=0.8)
    
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def plot_clean_vs_perturbed(
    data: Dict,
    save_path: str,
    title: str = "",
):
    """
    Plot clean trajectory (blue) vs perturbed trajectory (red).
    
    This shows how perturbations at certain loops cause deviation 
    that then converges back to the limit cycle.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    clean = data['clean']
    perturbed = data['perturbed']
    perturb_loops = perturbed.get('perturb_loops', [])
    
    # Get loop boundaries
    clean_starts = [0] + list(clean['loop_boundaries'][:-1]) if clean['loop_boundaries'] else [0]
    clean_ends = list(clean['loop_boundaries']) if clean['loop_boundaries'] else [len(clean['pca_trajectory'])]
    
    pert_starts = [0] + list(perturbed['loop_boundaries'][:-1]) if perturbed['loop_boundaries'] else [0]
    pert_ends = list(perturbed['loop_boundaries']) if perturbed['loop_boundaries'] else [len(perturbed['pca_trajectory'])]
    
    # Plot clean trajectory - all loops in blue
    for i, (start, end) in enumerate(zip(clean_starts, clean_ends)):
        loop = clean['pca_trajectory'][start:end, :2]
        ax.plot(loop[:, 0], loop[:, 1], color='#2E86AB', alpha=0.35, linewidth=0.8)
    
    # Plot perturbed trajectory - perturbed loops in red/orange
    perturb_loops_set = set(perturb_loops)
    for i, (start, end) in enumerate(zip(pert_starts, pert_ends)):
        loop = perturbed['pca_trajectory'][start:end, :2]
        if i in perturb_loops_set:
            # This loop was perturbed - draw in red/orange with more visibility
            ax.plot(loop[:, 0], loop[:, 1], color='#E74C3C', alpha=0.7, linewidth=1.2)
            # Mark the perturbation point with a marker
            ax.scatter(loop[0, 0], loop[0, 1], color='#E74C3C', s=50, zorder=5, marker='*')
        else:
            # Non-perturbed loop - draw in lighter red to show the overall trajectory
            ax.plot(loop[:, 0], loop[:, 1], color='#E67E22', alpha=0.25, linewidth=0.6)
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#2E86AB', linewidth=2, label='Clean trajectory'),
        Line2D([0], [0], color='#E74C3C', linewidth=2, label=f'Perturbed loops ({perturb_loops})'),
        Line2D([0], [0], color='#E67E22', linewidth=1, alpha=0.5, label='Non-perturbed loops'),
        Line2D([0], [0], marker='*', color='#E74C3C', linestyle='None', 
               markersize=10, label='Perturbation points'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def plot_limit_cycle_overlay(
    data: Dict,
    save_path: str,
    title: str = "",
):
    """
    Final visualization: clean (blue) + perturbed loops (red) overlaid.
    
    The perturbed segments create visible "parallel lines" that
    demonstrate the limit cycle structure without completely overlapping.
    This is the main figure for papers.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    clean = data['clean']
    perturbed = data['perturbed']
    perturb_loops = perturbed.get('perturb_loops', [])
    perturb_loops_set = set(perturb_loops)
    
    # Get loop boundaries
    clean_starts = [0] + list(clean['loop_boundaries'][:-1]) if clean['loop_boundaries'] else [0]
    clean_ends = list(clean['loop_boundaries']) if clean['loop_boundaries'] else [len(clean['pca_trajectory'])]
    
    pert_starts = [0] + list(perturbed['loop_boundaries'][:-1]) if perturbed['loop_boundaries'] else [0]
    pert_ends = list(perturbed['loop_boundaries']) if perturbed['loop_boundaries'] else [len(perturbed['pca_trajectory'])]
    
    # Plot clean trajectory in blue
    for i, (start, end) in enumerate(zip(clean_starts, clean_ends)):
        loop = clean['pca_trajectory'][start:end, :2]
        ax.plot(loop[:, 0], loop[:, 1], color='#2E86AB', alpha=0.4, linewidth=0.8)
    
    # Plot ONLY the perturbed loops from perturbed trajectory in red
    for i, (start, end) in enumerate(zip(pert_starts, pert_ends)):
        if i in perturb_loops_set:
            loop = perturbed['pca_trajectory'][start:end, :2]
            ax.plot(loop[:, 0], loop[:, 1], color='#E74C3C', alpha=0.6, linewidth=1.0)
    
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def plot_perturbed_loops_only(
    data: Dict,
    save_path: str,
    title: str = "",
):
    """
    Plot only the loops where perturbation was applied.
    
    This creates a cleaner visualization showing just the perturbed segments
    side by side with their clean counterparts.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    clean = data['clean']
    perturbed = data['perturbed']
    perturb_loops = perturbed.get('perturb_loops', [])
    
    if not perturb_loops:
        return
    
    perturb_loops_set = set(perturb_loops)
    
    # Get loop boundaries
    clean_starts = [0] + list(clean['loop_boundaries'][:-1]) if clean['loop_boundaries'] else [0]
    clean_ends = list(clean['loop_boundaries']) if clean['loop_boundaries'] else [len(clean['pca_trajectory'])]
    
    pert_starts = [0] + list(perturbed['loop_boundaries'][:-1]) if perturbed['loop_boundaries'] else [0]
    pert_ends = list(perturbed['loop_boundaries']) if perturbed['loop_boundaries'] else [len(perturbed['pca_trajectory'])]
    
    # Only plot the perturbed loop indices
    colors_clean = ['#2E86AB', '#1A5276', '#3498DB']  # Different blues
    colors_pert = ['#E74C3C', '#C0392B', '#E67E22']   # Different reds
    
    for idx, loop_idx in enumerate(perturb_loops):
        if loop_idx < len(clean_starts):
            # Clean version of this loop
            clean_start, clean_end = clean_starts[loop_idx], clean_ends[loop_idx]
            clean_loop = clean['pca_trajectory'][clean_start:clean_end, :2]
            color_clean = colors_clean[idx % len(colors_clean)]
            ax.plot(clean_loop[:, 0], clean_loop[:, 1], color=color_clean, alpha=0.6, linewidth=1.2,
                    label=f'Clean loop {loop_idx}')
        
        if loop_idx < len(pert_starts):
            # Perturbed version of this loop
            pert_start, pert_end = pert_starts[loop_idx], pert_ends[loop_idx]
            pert_loop = perturbed['pca_trajectory'][pert_start:pert_end, :2]
            color_pert = colors_pert[idx % len(colors_pert)]
            ax.plot(pert_loop[:, 0], pert_loop[:, 1], color=color_pert, alpha=0.8, linewidth=1.2,
                    linestyle='--', label=f'Perturbed loop {loop_idx}')
            # Mark perturbation point
            ax.scatter(pert_loop[0, 0], pert_loop[0, 1], color=color_pert, s=80, zorder=5, marker='*')
    
    ax.legend(loc='upper right', fontsize=9)
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def visualize_with_perturbation(
    env_name: str,
    level_seed: int,
    config: PathConfig,
    device: torch.device,
    max_steps: int = 1000,
    num_perturb_loops: int = 2,
    perturb_scale: float = 1.0,
    perturb_seed: int = 42,
):
    """
    Generate visualizations for a single seed with mid-loop perturbations.
    
    Method: In a single trajectory, add perturbation to the hidden state
    at the START of certain loops (e.g., loop 3 and loop 8 out of 10).
    This creates visible deviation that converges back to the limit cycle.
    
    Args:
        num_perturb_loops: Number of loops to add perturbation to
        perturb_scale: Scale of Gaussian noise (1.0-3.0 recommended)
        perturb_seed: Random seed for reproducible perturbation
    """
    ckpt_path = config.get_ckpt_path(env_name)
    
    print(f"  Seed {level_seed}: collecting clean + perturbed trajectories")
    print(f"    Perturbation: {num_perturb_loops} loops, scale={perturb_scale}")
    
    # Collect clean and perturbed trajectories
    data = collect_clean_and_perturbed_trajectories(
        ckpt_path=ckpt_path,
        env_name=env_name,
        level_seed=level_seed,
        device=device,
        max_steps=max_steps,
        num_perturb_loops=num_perturb_loops,
        perturb_scale=perturb_scale,
        perturb_seed=perturb_seed,
    )
    
    num_loops = data['num_loops']
    perturb_loops = data['perturbed']['perturb_loops']
    
    # Save trajectory data
    traj_data_path = os.path.join(
        config.get_trajectories_dir(env_name),
        f"seed_{level_seed}_perturbed.npz"
    )
    np.savez_compressed(
        traj_data_path,
        clean_hidden=data['clean']['hidden_states'],
        clean_pca=data['clean']['pca_trajectory'],
        clean_boundaries=np.array(data['clean']['loop_boundaries']),
        perturbed_hidden=data['perturbed']['hidden_states'],
        perturbed_pca=data['perturbed']['pca_trajectory'],
        perturbed_boundaries=np.array(data['perturbed']['loop_boundaries']),
        perturb_loops=np.array(perturb_loops),
        perturb_scale=perturb_scale,
    )
    
    # Generate plots
    plots_dir = config.get_plots_dir(env_name)
    
    # 1. Clean only
    plot_limit_cycle_clean(
        data['clean']['pca_trajectory'],
        data['clean']['loop_boundaries'],
        os.path.join(plots_dir, f"seed_{level_seed}_clean.png"),
        title=f"{env_name.upper()} Seed {level_seed} - Clean ({num_loops} loops)",
    )
    
    # 2. Clean vs Perturbed comparison (main debug view)
    plot_clean_vs_perturbed(
        data,
        os.path.join(plots_dir, f"seed_{level_seed}_comparison.png"),
        title=f"{env_name.upper()} Seed {level_seed} - Clean vs Perturbed (loops {perturb_loops})",
    )
    
    # 3. Overlay view (for papers)
    plot_limit_cycle_overlay(
        data,
        os.path.join(plots_dir, f"seed_{level_seed}_overlay.png"),
        title=f"{env_name.upper()} Seed {level_seed} - Limit Cycle",
    )
    
    # 4. Perturbed loops only (detailed view)
    plot_perturbed_loops_only(
        data,
        os.path.join(plots_dir, f"seed_{level_seed}_perturbed_detail.png"),
        title=f"{env_name.upper()} Seed {level_seed} - Perturbed Loops Detail",
    )
    
    print(f"    Perturbed loops: {perturb_loops}")
    
    return {
        'seed': level_seed,
        'num_loops': num_loops,
        'perturb_loops': perturb_loops,
        'perturb_scale': perturb_scale,
        'data_path': traj_data_path,
    }


def run_visualization(
    env_name: str,
    config: PathConfig,
    device: torch.device,
    top_k: int = 5,
    max_steps: int = 1000,
    num_perturb_loops: int = 2,
    perturb_scale: float = 1.0,
    seeds: List[int] = None,
):
    """
    Step 2: Generate visualizations for top seeds with mid-loop perturbations.
    
    Method: For each seed, run a trajectory and add perturbation at the START
    of certain loops (e.g., loop 3 and loop 8). This creates visible deviation
    that converges back to the limit cycle, showing parallel non-overlapping lines.
    """
    print(f"\n{'='*60}")
    print(f"STEP 2: VISUALIZATION - {env_name.upper()}")
    print(f"{'='*60}")
    
    # Load screening results
    results_path = config.get_screen_results_path(env_name)
    
    if seeds is None:
        if not os.path.exists(results_path):
            print(f"Error: No screening results found at {results_path}")
            print("Please run Step 1 (screening) first.")
            return
        
        with open(results_path, 'r') as f:
            screen_results = json.load(f)
        
        # Get top K seeds
        seeds = [r['level_seed'] for r in screen_results[:top_k]]
        print(f"  Using top {top_k} seeds from screening: {seeds}")
    else:
        print(f"  Using specified seeds: {seeds}")
    
    print(f"  Perturbation: {num_perturb_loops} loops per seed")
    print(f"  Perturbation scale: {perturb_scale}")
    print(f"{'='*60}")
    
    results = []
    for seed in seeds:
        print(f"\nProcessing seed {seed}...")
        try:
            result = visualize_with_perturbation(
                env_name=env_name,
                level_seed=seed,
                config=config,
                device=device,
                max_steps=max_steps,
                num_perturb_loops=num_perturb_loops,
                perturb_scale=perturb_scale,
                perturb_seed=seed * 100,  # Use seed-based perturbation seed
            )
            results.append(result)
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
    
    # Generate summary grid
    if results:
        create_summary_grid(env_name, seeds, config)
    
    print(f"\n--- Visualization Complete ---")
    print(f"  Plots saved to: {config.get_plots_dir(env_name)}")
    
    return results


def create_summary_grid(env_name: str, seeds: List[int], config: PathConfig):
    """Create a summary grid of all visualized seeds."""
    n = len(seeds)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    plots_dir = config.get_plots_dir(env_name)
    
    for i, seed in enumerate(seeds):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        # Load overlay image
        overlay_path = os.path.join(plots_dir, f"seed_{seed}_overlay.png")
        if os.path.exists(overlay_path):
            img = plt.imread(overlay_path)
            ax.imshow(img)
        ax.axis('off')
        ax.set_title(f"Seed {seed}", fontsize=12)
    
    # Hide unused axes
    for i in range(n, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    fig.suptitle(f"{env_name.upper()} - Top Limit Cycles", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    summary_path = os.path.join(plots_dir, "summary_top_seeds.png")
    plt.savefig(summary_path, dpi=200, bbox_inches="tight", facecolor='white')
    plt.close()
    
    print(f"  Summary grid saved to: {summary_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Limit Cycle Analysis (Two-Step Approach)")
    
    # Step selection
    parser.add_argument("--step", type=str, default="screen",
                        choices=["screen", "visualize", "both"],
                        help="Which step to run")
    
    # Environment selection
    parser.add_argument("--env_name", type=str, default="coinrun",
                        choices=["bossfight", "caveflyer", "coinrun", "heist", "jumper", "maze", "all"],
                        help="Environment to analyze")
    
    # Screening parameters
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--num_seeds", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=1000)
    
    # Visualization parameters
    parser.add_argument("--top_k", type=int, default=5, help="Number of top seeds to visualize")
    parser.add_argument("--seeds", type=int, nargs='+', default=None,
                        help="Specific seeds to visualize (overrides top_k)")
    parser.add_argument("--num_perturb_loops", type=int, default=2,
                        help="Number of loops to add perturbation (e.g., 2 means perturb at 2 random loops)")
    parser.add_argument("--perturb_scale", type=float, default=1.0,
                        help="Scale of perturbation noise (1.0-3.0 recommended, larger = more deviation)")
    
    # Output
    parser.add_argument("--output_root", type=str,
                        default="/root/backup/kinematics/dev_rnn/limit_cycle_results")
    parser.add_argument("--no_progress", action="store_true")
    
    # Device
    parser.add_argument("--device", type=str, 
                        default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    config = PathConfig(output_root=args.output_root)
    
    if args.env_name == "all":
        envs = ["bossfight", "caveflyer", "coinrun", "heist", "jumper", "maze"]
    else:
        envs = [args.env_name]
    
    for env_name in envs:
        if args.step in ["screen", "both"]:
            run_screening(
                env_name=env_name,
                config=config,
                device=device,
                seed_start=args.seed_start,
                num_seeds=args.num_seeds,
                max_steps=args.max_steps,
                show_progress=not args.no_progress,
            )
        
        if args.step in ["visualize", "both"]:
            run_visualization(
                env_name=env_name,
                config=config,
                device=device,
                top_k=args.top_k,
                max_steps=args.max_steps,
                num_perturb_loops=args.num_perturb_loops,
                perturb_scale=args.perturb_scale,
                seeds=args.seeds,
            )
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print(f"Results saved to: {config.output_root}")
    print("="*60)


if __name__ == "__main__":
    main()
