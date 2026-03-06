#!/usr/bin/env python3
"""
Lyapunov Limit Cycle Analysis for Meta-RL Procgen Policies

Replicates Fig. 32 from the paper:
(a) Histogram of finite-time Lyapunov exponents (FTLIs) for trained vs random models
(b) Primary LE vs perturbation magnitude ε curve

This script:
1. Loads a trained model (GRU or Mamba) from checkpoint
2. Uses PKD cycle data for limit cycle hidden states
3. Computes FTLI via paired runs with perturbed initial conditions
4. Generates comparison figures for trained vs random models

Usage:
  python lyapunov_analysis.py \
    --exp_dir /path/to/experiment \
    --output_dir /path/to/output \
    [--num_cycles 100] [--num_seeds 5]
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
from matplotlib.ticker import MaxNLocator
from scipy import stats
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from level_replay.model import Policy, SimplePolicy


def load_experiment_config(exp_dir: str) -> dict:
    """Load experiment configuration from routes.npz metadata."""
    routes_path = os.path.join(exp_dir, "data", "routes.npz")
    if not os.path.exists(routes_path):
        raise FileNotFoundError(f"routes.npz not found at {routes_path}")
    
    data = np.load(routes_path, allow_pickle=True)
    meta = data.get("meta", None)
    if meta is not None:
        meta = meta.item() if hasattr(meta, "item") else dict(meta)
    else:
        meta = {}
    
    return meta


def load_model(model_ckpt: str, config: dict, device: torch.device):
    """
    Load trained model from checkpoint.
    
    Returns:
        actor_critic: The policy model
        recurrent_state_size: Size of recurrent hidden state
    """
    # Get model config
    arch = config.get("arch", "large")
    hidden_size = config.get("hidden_size", 256)
    recurrent_type = config.get("recurrent_type", "gru")
    
    # Mamba hyperparams
    mamba_d_state = config.get("mamba_d_state", 4)
    mamba_d_conv = config.get("mamba_d_conv", 4)
    mamba_n_layers = config.get("mamba_n_layers", 1)
    mamba_dt_min = config.get("mamba_dt_min", 1e-3)
    mamba_dt_max = config.get("mamba_dt_max", 1e-1)
    
    # Procgen obs shape: (3, 64, 64), actions: 15
    obs_shape = (3, 64, 64)
    num_actions = 15
    
    if arch == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs = {
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update({
                "mamba_d_state": mamba_d_state,
                "mamba_d_conv": mamba_d_conv,
                "mamba_n_layers": mamba_n_layers,
                "mamba_dt_min": mamba_dt_min,
                "mamba_dt_max": mamba_dt_max,
            })
        
        actor_critic = Policy(
            obs_shape,
            num_actions,
            arch=arch,
            base_kwargs=base_kwargs,
        )
    
    actor_critic.to(device)
    
    # Load weights
    checkpoint = torch.load(model_ckpt, map_location=device, weights_only=False)
    if "state_dict" in checkpoint:
        actor_critic.load_state_dict(checkpoint["state_dict"])
    elif "model_state_dict" in checkpoint:
        actor_critic.load_state_dict(checkpoint["model_state_dict"])
    else:
        actor_critic.load_state_dict(checkpoint)
    
    actor_critic.eval()
    
    recurrent_state_size = getattr(actor_critic, "recurrent_hidden_state_size", hidden_size)
    
    print(f"[model] arch={arch}, hidden_size={hidden_size}, recurrent_type={recurrent_type}")
    print(f"[model] recurrent_state_size={recurrent_state_size}")
    
    return actor_critic, recurrent_state_size


def create_random_model(trained_model, config: dict, device: torch.device):
    """Create a randomly initialized model with same architecture."""
    # Get model config
    arch = config.get("arch", "large")
    hidden_size = config.get("hidden_size", 256)
    recurrent_type = config.get("recurrent_type", "gru")
    
    # Mamba hyperparams
    mamba_d_state = config.get("mamba_d_state", 4)
    mamba_d_conv = config.get("mamba_d_conv", 4)
    mamba_n_layers = config.get("mamba_n_layers", 1)
    mamba_dt_min = config.get("mamba_dt_min", 1e-3)
    mamba_dt_max = config.get("mamba_dt_max", 1e-1)
    
    # Procgen obs shape: (3, 64, 64), actions: 15
    obs_shape = (3, 64, 64)
    num_actions = 15
    
    if arch == "simple":
        random_model = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs = {
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update({
                "mamba_d_state": mamba_d_state,
                "mamba_d_conv": mamba_d_conv,
                "mamba_n_layers": mamba_n_layers,
                "mamba_dt_min": mamba_dt_min,
                "mamba_dt_max": mamba_dt_max,
            })
        
        random_model = Policy(
            obs_shape,
            num_actions,
            arch=arch,
            base_kwargs=base_kwargs,
        )
    
    # Model is already initialized with random weights from PyTorch
    # Just ensure it's on the right device and in eval mode
    random_model.to(device)
    random_model.eval()
    
    # Verify params are different from trained model (optional debug)
    for (n1, p1), (n2, p2) in zip(trained_model.named_parameters(), random_model.named_parameters()):
        if not torch.allclose(p1.cpu(), p2.cpu()):
            break
    else:
        print("[WARNING] Random model params might be similar to trained model!")
    
    return random_model


def load_pkd_cycles(exp_dir: str) -> dict:
    """Load PKD cycle data."""
    cycles_path = os.path.join(exp_dir, "data", "pkd_cycles.npz")
    if not os.path.exists(cycles_path):
        raise FileNotFoundError(f"pkd_cycles.npz not found at {cycles_path}")
    
    data = np.load(cycles_path, allow_pickle=True)
    
    # Handle different key names for route index
    if "cycles_route_idx" in data.keys():
        route_idx = data["cycles_route_idx"]
    elif "cycles_route_id" in data.keys():
        route_idx = data["cycles_route_id"]
    else:
        raise KeyError("Neither cycles_route_idx nor cycles_route_id found in pkd_cycles.npz")
    
    return {
        "cycles_hidden": data["cycles_hidden"],  # object array of (T, H) hidden states
        "cycles_route_idx": route_idx,  # route indices
        "cycles_match_ratio": data.get("cycles_match_ratio", None),  # cycle quality
        "cycles_converged": data.get("cycles_converged", None),  # convergence flag
    }


def load_routes(exp_dir: str) -> dict:
    """Load route data."""
    routes_path = os.path.join(exp_dir, "data", "routes.npz")
    data = np.load(routes_path, allow_pickle=True)
    return {
        "routes_obs": data["routes_obs"],  # object array of (T, C, H, W)
        "routes_xy": data["routes_xy"],  # object array of (T, 2)
        "routes_actions": data["routes_actions"],
        "routes_ep_len": data["routes_ep_len"],
    }


def compute_hds_distance(h1: np.ndarray, h2: np.ndarray, 
                          xy1: np.ndarray, xy2: np.ndarray,
                          h_scale: float = 0.1, xy_scale: float = 1.0) -> np.ndarray:
    """
    Compute HDS (Hybrid Dynamical System) distance.
    
    δ_t = ||[(h1 - h2)/h_scale; (xy1 - xy2)/xy_scale]||_2
    
    This dimensionless norm uses the perturbation scales as unit lengths.
    """
    h_diff = (h1 - h2) / h_scale
    xy_diff = (xy1 - xy2) / xy_scale
    
    # Concatenate and compute L2 norm
    combined = np.concatenate([h_diff, xy_diff], axis=-1)
    return np.linalg.norm(combined, axis=-1)


def compute_ftli(distances: np.ndarray, eps: float = 1e-10) -> float:
    """
    Compute Finite-Time Lyapunov Indicator (FTLI).
    
    λ_FTLI = (1/K) Σ log(δ_{t+1}/δ_t)
    
    This is the time average of the log growth rate.
    """
    if len(distances) < 2:
        return np.nan
    
    # Avoid log(0) by adding small epsilon
    distances = np.clip(distances, eps, None)
    
    # Compute log growth rates
    log_ratios = np.log(distances[1:] / distances[:-1])
    
    # Filter out NaN/Inf
    valid = np.isfinite(log_ratios)
    if np.sum(valid) == 0:
        return np.nan
    
    return float(np.mean(log_ratios[valid]))


def run_paired_trajectory(
    model,
    obs_seq: np.ndarray,  # (T, C, H, W)
    h_init: np.ndarray,   # (H,) initial hidden state
    xy_seq: np.ndarray,   # (T, 2) xy trajectory (for HDS distance)
    epsilon_h: float,     # perturbation magnitude for hidden state
    epsilon_xy: float,    # perturbation magnitude for xy (usually 0 for neural-only)
    device: torch.device,
    num_periods: int = 3,  # number of times to loop through the observation sequence
) -> tuple:
    """
    Run paired trajectories (reference + perturbed) through the model.
    
    Returns:
        distances: (num_periods * T,) HDS distances over time
        h_ref_seq: reference hidden state trajectory
        h_pert_seq: perturbed hidden state trajectory
    """
    T = len(obs_seq)
    total_steps = num_periods * T
    
    # Prepare observation tensor
    obs_tensor = torch.from_numpy(obs_seq.astype(np.float32)).to(device)
    
    # Initialize hidden states
    h_ref = torch.from_numpy(h_init.astype(np.float32)).unsqueeze(0).to(device)  # (1, H)
    
    # Create perturbed initial state
    noise_h = np.random.uniform(-epsilon_h, epsilon_h, h_init.shape)
    h_pert_init = h_init + noise_h
    h_pert = torch.from_numpy(h_pert_init.astype(np.float32)).unsqueeze(0).to(device)
    
    # Masks (no reset during trajectory)
    masks = torch.ones(1, 1, device=device)
    
    # Storage
    h_ref_list = []
    h_pert_list = []
    
    with torch.no_grad():
        for period in range(num_periods):
            for t in range(T):
                obs_t = obs_tensor[t].unsqueeze(0)  # (1, C, H, W)
                
                # Forward pass for reference
                _, _, h_ref = model.base(obs_t, h_ref, masks)
                
                # Forward pass for perturbed
                _, _, h_pert = model.base(obs_t, h_pert, masks)
                
                h_ref_list.append(h_ref.cpu().numpy()[0])
                h_pert_list.append(h_pert.cpu().numpy()[0])
    
    h_ref_seq = np.array(h_ref_list)  # (total_steps, H)
    h_pert_seq = np.array(h_pert_list)
    
    # Compute HDS distances
    # For xy, we tile the original sequence for multiple periods
    xy_tiled = np.tile(xy_seq, (num_periods, 1))
    
    # For neural perturbation only, we use the same xy for both
    # The xy perturbation would require environment interaction
    # Here we focus on neural stability
    distances = compute_hds_distance(
        h_ref_seq, h_pert_seq,
        xy_tiled, xy_tiled,  # Same xy (no env perturbation)
        h_scale=0.1,
        xy_scale=1.0
    )
    
    return distances, h_ref_seq, h_pert_seq


def compute_lyapunov_distribution(
    model,
    cycles_data: dict,
    routes_data: dict,
    device: torch.device,
    epsilon: float = 0.1,
    num_cycles: int = 100,
    num_periods: int = 3,
    seed: int = 42,
    use_random_init: bool = False,  # For random model comparison
    recurrent_state_size: int = 256,
) -> np.ndarray:
    """
    Compute Lyapunov exponent distribution for a model.
    
    Args:
        use_random_init: If True, use random initial hidden states instead of cycle states.
                        This is used for random model comparison to ensure fair comparison.
        recurrent_state_size: Size of recurrent hidden state.
    
    Returns:
        ftli_values: array of FTLI values for each cycle
    """
    np.random.seed(seed)
    
    cycles_hidden = cycles_data["cycles_hidden"]
    cycles_route_idx = cycles_data["cycles_route_idx"]
    routes_obs = routes_data["routes_obs"]
    routes_xy = routes_data["routes_xy"]
    
    # Filter to valid cycles
    valid_indices = []
    for i in range(len(cycles_hidden)):
        h = cycles_hidden[i]
        if h is not None and len(h) > 0:
            route_idx = cycles_route_idx[i]
            if route_idx < len(routes_obs):
                valid_indices.append(i)
    
    # Sample cycles
    if len(valid_indices) > num_cycles:
        selected = np.random.choice(valid_indices, num_cycles, replace=False)
    else:
        selected = valid_indices
    
    ftli_values = []
    
    for i in tqdm(selected, desc="Computing FTLI"):
        route_idx = cycles_route_idx[i]
        h_cycle = cycles_hidden[i]  # (T, H) hidden states on limit cycle
        obs_seq = routes_obs[route_idx]  # (T, C, H, W)
        xy_seq = routes_xy[route_idx]  # (T, 2)
        
        # Validate shapes
        if len(h_cycle) == 0 or len(obs_seq) == 0:
            continue
        
        # For random model, use random initial state with matching scale
        if use_random_init:
            # Match the scale of trained cycle hidden states
            h_std = np.std(h_cycle)
            h_init = np.random.randn(recurrent_state_size).astype(np.float32) * h_std
        else:
            # Use the start of the cycle as initial state
            h_init = h_cycle[0]
        
        # Truncate to minimum length
        min_len = min(len(h_cycle), len(obs_seq), len(xy_seq))
        obs_seq = obs_seq[:min_len]
        xy_seq = xy_seq[:min_len]
        
        # Run paired trajectory
        distances, _, _ = run_paired_trajectory(
            model, obs_seq, h_init, xy_seq,
            epsilon_h=epsilon,
            epsilon_xy=0.0,  # No physical perturbation
            device=device,
            num_periods=num_periods,
        )
        
        # Compute FTLI
        ftli = compute_ftli(distances)
        if np.isfinite(ftli):
            ftli_values.append(ftli)
    
    return np.array(ftli_values)


def compute_le_vs_epsilon(
    model,
    cycles_data: dict,
    routes_data: dict,
    device: torch.device,
    epsilon_range: np.ndarray,
    num_cycles: int = 50,
    num_periods: int = 3,
    num_seeds: int = 5,
    use_random_init: bool = False,
    recurrent_state_size: int = 256,
) -> tuple:
    """
    Compute primary LE (histogram peak) vs perturbation magnitude.
    
    Returns:
        epsilons: array of epsilon values
        le_means: mean primary LE at each epsilon
        le_stds: std of primary LE at each epsilon
    """
    le_means = []
    le_stds = []
    
    for eps in tqdm(epsilon_range, desc="LE vs epsilon"):
        le_samples = []
        for seed in range(num_seeds):
            ftli_values = compute_lyapunov_distribution(
                model, cycles_data, routes_data, device,
                epsilon=eps, num_cycles=num_cycles, num_periods=num_periods,
                seed=seed * 1000,
                use_random_init=use_random_init,
                recurrent_state_size=recurrent_state_size,
            )
            if len(ftli_values) > 0:
                # Primary LE: histogram peak
                hist, bin_edges = np.histogram(ftli_values, bins=50)
                peak_idx = np.argmax(hist)
                primary_le = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
                le_samples.append(primary_le)
        
        if le_samples:
            le_means.append(np.mean(le_samples))
            le_stds.append(np.std(le_samples))
        else:
            le_means.append(np.nan)
            le_stds.append(np.nan)
    
    return epsilon_range, np.array(le_means), np.array(le_stds)


def plot_lyapunov_histogram(
    trained_ftli: np.ndarray,
    random_ftli: np.ndarray,
    output_path: str,
    title: str = "Lyapunov Exponent Distribution",
):
    """
    Plot Fig32(a): Histogram of FTLI for trained vs random models.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Determine common bin range
    all_values = np.concatenate([trained_ftli, random_ftli])
    bins = np.linspace(np.percentile(all_values, 1), np.percentile(all_values, 99), 60)
    
    # Plot histograms
    ax.hist(trained_ftli, bins=bins, alpha=0.7, color='#2E86AB', label='Trained Model', density=True)
    ax.hist(random_ftli, bins=bins, alpha=0.7, color='#F6AE2D', label='Random Model', density=True)
    
    # Mark peaks
    trained_hist, trained_bins = np.histogram(trained_ftli, bins=bins, density=True)
    random_hist, random_bins = np.histogram(random_ftli, bins=bins, density=True)
    
    trained_peak_idx = np.argmax(trained_hist)
    random_peak_idx = np.argmax(random_hist)
    
    trained_peak = (trained_bins[trained_peak_idx] + trained_bins[trained_peak_idx + 1]) / 2
    random_peak = (random_bins[random_peak_idx] + random_bins[random_peak_idx + 1]) / 2
    
    ymax = ax.get_ylim()[1]
    ax.axvline(trained_peak, color='#2E86AB', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(random_peak, color='#F6AE2D', linestyle='--', linewidth=2, alpha=0.8)
    
    # Add peak labels
    ax.annotate(f'{trained_peak:.4f}', xy=(trained_peak, ymax * 0.9),
                fontsize=12, ha='center', color='#2E86AB',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax.annotate(f'{random_peak:.4f}', xy=(random_peak, ymax * 0.75),
                fontsize=12, ha='center', color='#F6AE2D',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Add zero line
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Finite-Time Lyapunov Indicator (FTLI)', fontsize=14)
    ax.set_ylabel('Probability Density', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"[saved] {output_path}")
    print(f"  Trained peak: {trained_peak:.4f}")
    print(f"  Random peak: {random_peak:.4f}")
    
    return trained_peak, random_peak


def plot_le_vs_epsilon(
    trained_eps: np.ndarray,
    trained_le_mean: np.ndarray,
    trained_le_std: np.ndarray,
    random_eps: np.ndarray,
    random_le_mean: np.ndarray,
    random_le_std: np.ndarray,
    output_path: str,
    title: str = "Primary LE vs Perturbation Magnitude",
):
    """
    Plot Fig32(b): Primary LE vs perturbation magnitude epsilon.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot trained model
    ax.plot(trained_eps, trained_le_mean, 'o-', color='#2E86AB', linewidth=2, 
            markersize=6, label='Trained Model')
    ax.fill_between(trained_eps, 
                    trained_le_mean - trained_le_std, 
                    trained_le_mean + trained_le_std,
                    color='#2E86AB', alpha=0.2)
    
    # Plot random model
    ax.plot(random_eps, random_le_mean, 's-', color='#F6AE2D', linewidth=2,
            markersize=6, label='Random Model')
    ax.fill_between(random_eps,
                    random_le_mean - random_le_std,
                    random_le_mean + random_le_std,
                    color='#F6AE2D', alpha=0.2)
    
    # Zero line
    ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # Find critical epsilon where trained model becomes positive
    if np.any(trained_le_mean > 0):
        positive_idx = np.where(trained_le_mean > 0)[0]
        if len(positive_idx) > 0 and positive_idx[0] > 0:
            critical_eps = trained_eps[positive_idx[0]]
            ax.axvline(critical_eps, color='#2E86AB', linestyle=':', linewidth=2, alpha=0.7)
            ax.annotate(f'ε ≈ {critical_eps:.2f}', 
                       xy=(critical_eps, ax.get_ylim()[0] + 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0])),
                       fontsize=12, ha='center', color='#2E86AB')
    
    ax.set_xlabel('Perturbation Magnitude ε', fontsize=14)
    ax.set_ylabel('Primary Lyapunov Exponent', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"[saved] {output_path}")


def plot_combined_figure(
    trained_ftli: np.ndarray,
    random_ftli: np.ndarray,
    trained_eps: np.ndarray,
    trained_le_mean: np.ndarray,
    trained_le_std: np.ndarray,
    random_eps: np.ndarray,
    random_le_mean: np.ndarray,
    random_le_std: np.ndarray,
    output_path: str,
    env_name: str = "procgen",
):
    """
    Plot combined Fig32: (a) Histogram + (b) LE vs epsilon.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # ============ Panel (a): Histogram ============
    ax = axes[0]
    
    all_values = np.concatenate([trained_ftli, random_ftli])
    bins = np.linspace(np.percentile(all_values, 1), np.percentile(all_values, 99), 60)
    
    ax.hist(trained_ftli, bins=bins, alpha=0.7, color='#2E86AB', label='Trained Model', density=True)
    ax.hist(random_ftli, bins=bins, alpha=0.7, color='#F6AE2D', label='Random Model', density=True)
    
    # Mark peaks
    trained_hist, trained_bins = np.histogram(trained_ftli, bins=bins, density=True)
    random_hist, random_bins = np.histogram(random_ftli, bins=bins, density=True)
    
    trained_peak_idx = np.argmax(trained_hist)
    random_peak_idx = np.argmax(random_hist)
    
    trained_peak = (trained_bins[trained_peak_idx] + trained_bins[trained_peak_idx + 1]) / 2
    random_peak = (random_bins[random_peak_idx] + random_bins[random_peak_idx + 1]) / 2
    
    ymax = ax.get_ylim()[1]
    ax.axvline(trained_peak, color='#2E86AB', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(random_peak, color='#F6AE2D', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    ax.annotate(f'{trained_peak:.4f}', xy=(trained_peak, ymax * 0.9),
                fontsize=11, ha='center', color='#2E86AB',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax.annotate(f'{random_peak:.4f}', xy=(random_peak, ymax * 0.75),
                fontsize=11, ha='center', color='#F6AE2D',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Finite-Time Lyapunov Indicator', fontsize=13)
    ax.set_ylabel('Probability Density', fontsize=13)
    ax.set_title('(a) FTLI Distribution (Fixed Small Perturbation)', fontsize=14)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # ============ Panel (b): LE vs epsilon ============
    ax = axes[1]
    
    ax.plot(trained_eps, trained_le_mean, 'o-', color='#2E86AB', linewidth=2,
            markersize=6, label='Trained Model')
    ax.fill_between(trained_eps,
                    trained_le_mean - trained_le_std,
                    trained_le_mean + trained_le_std,
                    color='#2E86AB', alpha=0.2)
    
    ax.plot(random_eps, random_le_mean, 's-', color='#F6AE2D', linewidth=2,
            markersize=6, label='Random Model')
    ax.fill_between(random_eps,
                    random_le_mean - random_le_std,
                    random_le_mean + random_le_std,
                    color='#F6AE2D', alpha=0.2)
    
    ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # Find critical epsilon
    if np.any(trained_le_mean > 0) and np.any(trained_le_mean < 0):
        # Find first crossing from negative to positive
        for i in range(len(trained_le_mean) - 1):
            if trained_le_mean[i] < 0 and trained_le_mean[i+1] > 0:
                # Linear interpolation for crossing point
                t = -trained_le_mean[i] / (trained_le_mean[i+1] - trained_le_mean[i])
                critical_eps = trained_eps[i] + t * (trained_eps[i+1] - trained_eps[i])
                ax.axvline(critical_eps, color='#2E86AB', linestyle=':', linewidth=2, alpha=0.7)
                ax.annotate(f'ε ≈ {critical_eps:.2f}',
                           xy=(critical_eps, ax.get_ylim()[0] + 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0])),
                           fontsize=11, ha='center', color='#2E86AB')
                break
    
    ax.set_xlabel('Perturbation Magnitude ε', fontsize=13)
    ax.set_ylabel('Primary Lyapunov Exponent', fontsize=13)
    ax.set_title('(b) LE vs Perturbation Magnitude', fontsize=14)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Lyapunov Evidence for Attracting Limit Cycle ({env_name})', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"[saved] {output_path}")


def find_model_checkpoint(exp_dir: str) -> str:
    """Find the model checkpoint in the experiment directory."""
    # Try to extract from run.log first
    run_log = os.path.join(exp_dir, "logs", "run.log")
    if os.path.exists(run_log):
        with open(run_log, 'r') as f:
            content = f.read()
            # Look for "Model:" line
            import re
            match = re.search(r'Model:\s+(/[^\s]+\.tar)', content)
            if match:
                model_path = match.group(1)
                if os.path.exists(model_path):
                    return model_path
    
    # Also check analysis.log for analysis experiments
    for log_name in ["analysis.log", "analysis_extra.log"]:
        analysis_log = os.path.join(exp_dir, "logs", log_name)
        if os.path.exists(analysis_log):
            with open(analysis_log, 'r') as f:
                content = f.read()
                import re
                match = re.search(r'Model:\s+(/[^\s]+\.tar)', content)
                if match:
                    model_path = match.group(1)
                    if os.path.exists(model_path):
                        return model_path
    
    # Try common locations
    candidates = [
        os.path.join(exp_dir, "model.tar"),
        os.path.join(exp_dir, "model_best.tar"),
    ]
    
    # Also check parent directories (for analysis subfolders)
    parent = os.path.dirname(exp_dir)
    if parent:
        candidates.extend([
            os.path.join(parent, "model.tar"),
            os.path.join(parent, "model_best.tar"),
        ])
    
    # Search for *model*.tar files
    for root, dirs, files in os.walk(exp_dir):
        for f in files:
            if f.endswith(".tar") and "model" in f.lower():
                candidates.append(os.path.join(root, f))
    
    for c in candidates:
        if os.path.exists(c):
            return c
    
    raise FileNotFoundError(f"No model checkpoint found in {exp_dir}")


def main():
    parser = argparse.ArgumentParser(description="Lyapunov Limit Cycle Analysis")
    parser.add_argument("--exp_dir", type=str, required=True,
                       help="Experiment directory containing data/routes.npz and data/pkd_cycles.npz")
    parser.add_argument("--model_ckpt", type=str, default=None,
                       help="Path to model checkpoint (auto-detected if not specified)")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output directory for figures (default: exp_dir/figures)")
    parser.add_argument("--num_cycles", type=int, default=100,
                       help="Number of cycles to sample for distribution")
    parser.add_argument("--num_seeds", type=int, default=5,
                       help="Number of seeds for LE vs epsilon curve")
    parser.add_argument("--num_periods", type=int, default=3,
                       help="Number of periods to run for FTLI computation")
    parser.add_argument("--epsilon_fixed", type=float, default=0.1,
                       help="Fixed epsilon for histogram plot")
    parser.add_argument("--epsilon_min", type=float, default=0.01,
                       help="Min epsilon for LE vs epsilon curve")
    parser.add_argument("--epsilon_max", type=float, default=1.0,
                       help="Max epsilon for LE vs epsilon curve")
    parser.add_argument("--epsilon_steps", type=int, default=20,
                       help="Number of epsilon steps")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to use")
    parser.add_argument("--skip_epsilon_curve", action="store_true",
                       help="Skip LE vs epsilon curve (faster)")
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    
    # Find model checkpoint
    if args.model_ckpt is None:
        args.model_ckpt = find_model_checkpoint(args.exp_dir)
    print(f"[model] {args.model_ckpt}")
    
    # Output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(args.exp_dir, "figures")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("\n[Loading data...]")
    config = load_experiment_config(args.exp_dir)
    cycles_data = load_pkd_cycles(args.exp_dir)
    routes_data = load_routes(args.exp_dir)
    
    env_name = config.get("env_name", "procgen")
    recurrent_type = config.get("recurrent_type", "gru")
    
    print(f"[env] {env_name}")
    print(f"[recurrent] {recurrent_type}")
    print(f"[cycles] {len(cycles_data['cycles_hidden'])} total")
    print(f"[routes] {len(routes_data['routes_obs'])} total")
    
    # Load models
    print("\n[Loading trained model...]")
    trained_model, recurrent_state_size = load_model(args.model_ckpt, config, device)
    
    print("\n[Creating random model...]")
    random_model = create_random_model(trained_model, config, device)
    
    # ============ Panel (a): Histogram at fixed epsilon ============
    print(f"\n[Computing FTLI distribution at ε={args.epsilon_fixed}...]")
    
    print("  Trained model (using cycle hidden states)...")
    trained_ftli = compute_lyapunov_distribution(
        trained_model, cycles_data, routes_data, device,
        epsilon=args.epsilon_fixed, num_cycles=args.num_cycles,
        num_periods=args.num_periods, seed=42,
        use_random_init=False,  # Use trained cycle states
        recurrent_state_size=recurrent_state_size,
    )
    
    print("  Random model (using random initial states)...")
    random_ftli = compute_lyapunov_distribution(
        random_model, cycles_data, routes_data, device,
        epsilon=args.epsilon_fixed, num_cycles=args.num_cycles,
        num_periods=args.num_periods, seed=42,
        use_random_init=True,  # Use random initial states for fair comparison
        recurrent_state_size=recurrent_state_size,
    )
    
    # Save histogram data
    np.savez(
        os.path.join(args.output_dir, "lyapunov_histogram_data.npz"),
        trained_ftli=trained_ftli,
        random_ftli=random_ftli,
        epsilon=args.epsilon_fixed,
    )
    
    # Plot histogram
    hist_path = os.path.join(args.output_dir, "lyapunov_histogram.png")
    trained_peak, random_peak = plot_lyapunov_histogram(
        trained_ftli, random_ftli, hist_path,
        title=f"FTLI Distribution ({env_name}, {recurrent_type.upper()})"
    )
    
    # ============ Panel (b): LE vs epsilon curve ============
    if not args.skip_epsilon_curve:
        print(f"\n[Computing LE vs epsilon curve...]")
        epsilon_range = np.linspace(args.epsilon_min, args.epsilon_max, args.epsilon_steps)
        
        print("  Trained model...")
        trained_eps, trained_le_mean, trained_le_std = compute_le_vs_epsilon(
            trained_model, cycles_data, routes_data, device,
            epsilon_range=epsilon_range,
            num_cycles=args.num_cycles // 2,  # Fewer cycles for speed
            num_periods=args.num_periods,
            num_seeds=args.num_seeds,
            use_random_init=False,
            recurrent_state_size=recurrent_state_size,
        )
        
        print("  Random model...")
        random_eps, random_le_mean, random_le_std = compute_le_vs_epsilon(
            random_model, cycles_data, routes_data, device,
            epsilon_range=epsilon_range,
            num_cycles=args.num_cycles // 2,
            num_periods=args.num_periods,
            num_seeds=args.num_seeds,
            use_random_init=True,
            recurrent_state_size=recurrent_state_size,
        )
        
        # Save LE vs epsilon data
        np.savez(
            os.path.join(args.output_dir, "lyapunov_le_vs_epsilon.npz"),
            trained_eps=trained_eps,
            trained_le_mean=trained_le_mean,
            trained_le_std=trained_le_std,
            random_eps=random_eps,
            random_le_mean=random_le_mean,
            random_le_std=random_le_std,
        )
        
        # Plot LE vs epsilon
        le_path = os.path.join(args.output_dir, "lyapunov_le_vs_epsilon.png")
        plot_le_vs_epsilon(
            trained_eps, trained_le_mean, trained_le_std,
            random_eps, random_le_mean, random_le_std,
            le_path,
            title=f"Primary LE vs ε ({env_name}, {recurrent_type.upper()})"
        )
        
        # Plot combined figure (Fig32)
        combined_path = os.path.join(args.output_dir, "lyapunov_fig32.png")
        plot_combined_figure(
            trained_ftli, random_ftli,
            trained_eps, trained_le_mean, trained_le_std,
            random_eps, random_le_mean, random_le_std,
            combined_path,
            env_name=f"{env_name} ({recurrent_type.upper()})"
        )
    else:
        print("\n[Skipping LE vs epsilon curve (--skip_epsilon_curve)]")
    
    print("\n" + "="*60)
    print("LYAPUNOV ANALYSIS COMPLETE")
    print("="*60)
    print(f"Environment: {env_name}")
    print(f"Recurrent type: {recurrent_type}")
    print(f"Trained model peak FTLI: {trained_peak:.4f}")
    print(f"Random model peak FTLI: {random_peak:.4f}")
    print(f"Output directory: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()

