#!/usr/bin/env python
"""
Plot Limit Cycle for Paper - High-quality visualizations

This script creates publication-ready limit cycle figures with options to:
1. Show only tail portion (last N% or last K periods)
2. Use time-based color gradients
3. Highlight the periodic structure
4. Create single clean PC1-PC2 plots

Usage:
    python plot_limit_cycle_paper.py --env heist --seed 3 --tail_ratio 0.5
    python plot_limit_cycle_paper.py --env coinrun --seed 3 --last_periods 3
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

sys.path.append("/root/backup/kinematics")


def load_trajectory(env_name: str, seed: int, base_dir: str = "limit_cycle_results"):
    """Load saved trajectory data"""
    path = os.path.join(base_dir, env_name, "trajectories", f"seed_{seed}_meta_episode.npz")
    data = np.load(path)
    return {
        "hidden_states": data["hidden_states"],
        "pca_trajectory": data["pca_trajectory"],
        "trial_boundaries": data["trial_boundaries"],
    }


def get_tail_trajectory(pca_traj, trial_boundaries, tail_ratio=None, last_periods=None):
    """
    Extract tail portion of trajectory for cleaner visualization.
    
    Args:
        tail_ratio: Use last X% of total trajectory (e.g., 0.5 for last 50%)
        last_periods: Use last N complete periods (trials)
    """
    total_steps = len(pca_traj)
    
    if last_periods is not None and len(trial_boundaries) > 0:
        # Use last N complete periods
        n_periods = min(last_periods, len(trial_boundaries))
        if n_periods < len(trial_boundaries):
            start_idx = trial_boundaries[-(n_periods + 1)] if n_periods < len(trial_boundaries) else 0
        else:
            start_idx = 0
        return pca_traj[start_idx:], start_idx
    
    if tail_ratio is not None:
        start_idx = int(total_steps * (1 - tail_ratio))
        return pca_traj[start_idx:], start_idx
    
    return pca_traj, 0


def plot_limit_cycle_clean(
    pca_traj: np.ndarray,
    save_path: str,
    title: str = "",
    color_mode: str = "time",  # "time", "solid", "overlap"
    alpha: float = 0.6,
    linewidth: float = 1.5,
    show_markers: bool = True,
    figsize: tuple = (6, 6),
    pc_indices: tuple = (0, 1),
    pca_var: np.ndarray = None,
):
    """
    Create a clean, publication-ready limit cycle plot.
    
    Args:
        color_mode: 
            - "time": gradient from blue (start) to red (end)
            - "solid": single color with low alpha for overlap effect
            - "overlap": very low alpha, overlaps become darker
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    i, j = pc_indices
    x = pca_traj[:, i]
    y = pca_traj[:, j]
    
    if color_mode == "time":
        # Create line segments with time-based colors
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        # Color gradient: blue -> purple -> red
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(segments)))
        
        lc = LineCollection(segments, colors=colors, linewidth=linewidth, alpha=alpha)
        ax.add_collection(lc)
        ax.autoscale()
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label('Time (normalized)', fontsize=10)
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels(['Start', '', 'End'])
        
    elif color_mode == "solid":
        ax.plot(x, y, color='#2E86AB', alpha=alpha, linewidth=linewidth, solid_capstyle='round')
        
    elif color_mode == "overlap":
        # Low alpha, segment by segment for overlap effect
        for k in range(len(x) - 1):
            ax.plot([x[k], x[k+1]], [y[k], y[k+1]], 
                   color='#2E86AB', alpha=0.15, linewidth=linewidth, solid_capstyle='round')
    
    # Mark start and end
    if show_markers:
        ax.scatter(x[0], y[0], c='#28A745', s=100, edgecolors='white', 
                   linewidths=2, zorder=5, label='Start')
        ax.scatter(x[-1], y[-1], c='#DC3545', s=100, edgecolors='white', 
                   linewidths=2, zorder=5, label='End')
        ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    # Labels
    if pca_var is not None:
        ax.set_xlabel(f'PC{i+1} ({pca_var[i]*100:.1f}%)', fontsize=12)
        ax.set_ylabel(f'PC{j+1} ({pca_var[j]*100:.1f}%)', fontsize=12)
    else:
        ax.set_xlabel(f'PC{i+1}', fontsize=12)
        ax.set_ylabel(f'PC{j+1}', fontsize=12)
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def plot_limit_cycle_with_periods(
    pca_traj: np.ndarray,
    trial_boundaries: np.ndarray,
    save_path: str,
    title: str = "",
    last_periods: int = 3,
    figsize: tuple = (6, 6),
    pc_indices: tuple = (0, 1),
    pca_var: np.ndarray = None,
    offset_scale: float = 0.15,  # Offset scale relative to data range
):
    """
    Plot limit cycle with different colors for each period (trial).
    Each period is slightly offset to show the cyclic repetition clearly.
    
    Args:
        offset_scale: How much to offset each period (as fraction of data range)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    i, j = pc_indices
    
    # Get trial start indices
    starts = [0] + list(trial_boundaries[:-1])
    ends = list(trial_boundaries)
    
    # Use last N periods
    n_periods = min(last_periods, len(starts))
    starts = starts[-n_periods:]
    ends = ends[-n_periods:]
    
    # Compute data range for offset calculation
    all_x = pca_traj[:, i]
    all_y = pca_traj[:, j]
    x_range = all_x.max() - all_x.min()
    y_range = all_y.max() - all_y.min()
    
    # Offset each period outward from center
    # Direction: perpendicular to the "spiral" direction
    offset_magnitude = min(x_range, y_range) * offset_scale
    
    # Colors for each period - distinct colors
    if n_periods <= 5:
        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6', '#F39C12'][:n_periods]
    else:
        colors = plt.cm.tab10(np.linspace(0, 0.9, n_periods))
    
    for k, (start, end, color) in enumerate(zip(starts, ends, colors)):
        x = pca_traj[start:end, i].copy()
        y = pca_traj[start:end, j].copy()
        
        # Apply offset: shift each period slightly outward
        # Use radial offset from trajectory center
        center_x = x.mean()
        center_y = y.mean()
        
        # Offset direction for this period (spiral outward)
        angle = 2 * np.pi * k / n_periods
        offset_x = offset_magnitude * np.cos(angle) * (k - n_periods//2) / max(1, n_periods//2)
        offset_y = offset_magnitude * np.sin(angle) * (k - n_periods//2) / max(1, n_periods//2)
        
        x_offset = x + offset_x
        y_offset = y + offset_y
        
        label = f'Period {k+1}'
        ax.plot(x_offset, y_offset, color=color, alpha=0.9, linewidth=2.0, 
                label=label, solid_capstyle='round')
        
        # Mark period start with small dot
        ax.scatter(x_offset[0], y_offset[0], c=[color], s=50, edgecolors='white', 
                   linewidths=1.5, zorder=4)
    
    # Mark overall start and end (no offset for these markers)
    overall_start_x = pca_traj[starts[0], i]
    overall_start_y = pca_traj[starts[0], j]
    overall_end_x = pca_traj[ends[-1]-1, i]
    overall_end_y = pca_traj[ends[-1]-1, j]
    
    ax.scatter(overall_start_x, overall_start_y, 
               c='#28A745', s=180, edgecolors='black', linewidths=2, zorder=6, 
               marker='o', label='Start')
    ax.scatter(overall_end_x, overall_end_y, 
               c='#DC3545', s=180, edgecolors='black', linewidths=2, zorder=6, 
               marker='s', label='End')
    
    # Labels
    if pca_var is not None:
        ax.set_xlabel(f'PC{i+1} ({pca_var[i]*100:.1f}%)', fontsize=12)
        ax.set_ylabel(f'PC{j+1} ({pca_var[j]*100:.1f}%)', fontsize=12)
    else:
        ax.set_xlabel(f'PC{i+1}', fontsize=12)
        ax.set_ylabel(f'PC{j+1}', fontsize=12)
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")




def plot_comparison_grid(
    env_name: str,
    seed: int,
    base_dir: str = "limit_cycle_results",
    output_dir: str = "paper_figures",
):
    """
    Create a comparison grid showing different tail ratios and visualization modes.
    Useful for choosing the best parameters.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    data = load_trajectory(env_name, seed, base_dir)
    pca_traj = data["pca_trajectory"]
    boundaries = data["trial_boundaries"]
    
    # Compute PCA variance (approximate from data range)
    pca_var = np.var(pca_traj, axis=0)
    pca_var = pca_var / pca_var.sum()
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    tail_ratios = [1.0, 0.5, 0.3]
    color_modes = ["time", "overlap"]
    
    for row, mode in enumerate(color_modes):
        for col, ratio in enumerate(tail_ratios):
            ax = axes[row, col]
            
            tail_traj, start_idx = get_tail_trajectory(pca_traj, boundaries, tail_ratio=ratio)
            
            x, y = tail_traj[:, 0], tail_traj[:, 1]
            
            if mode == "time":
                points = np.array([x, y]).T.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                colors = plt.cm.coolwarm(np.linspace(0, 1, len(segments)))
                lc = LineCollection(segments, colors=colors, linewidth=1.5, alpha=0.7)
                ax.add_collection(lc)
                ax.autoscale()
            else:
                for k in range(len(x) - 1):
                    ax.plot([x[k], x[k+1]], [y[k], y[k+1]], 
                           color='#2E86AB', alpha=0.15, linewidth=1.5)
            
            ax.scatter(x[0], y[0], c='#28A745', s=60, edgecolors='white', linewidths=1.5, zorder=5)
            ax.scatter(x[-1], y[-1], c='#DC3545', s=60, edgecolors='white', linewidths=1.5, zorder=5)
            
            ax.set_title(f'Tail {int(ratio*100)}%, Mode: {mode}\n({len(tail_traj)} steps)', fontsize=10)
            ax.set_xlabel(f'PC1 ({pca_var[0]*100:.1f}%)')
            ax.set_ylabel(f'PC2 ({pca_var[1]*100:.1f}%)')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')
    
    fig.suptitle(f'{env_name} seed={seed} - Parameter Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f"{env_name}_seed{seed}_comparison.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved comparison grid: {save_path}")


def create_paper_figure(
    env_name: str,
    seed: int,
    base_dir: str = "limit_cycle_results",
    output_dir: str = "paper_figures",
    tail_ratio: float = None,
    last_periods: int = None,
    color_mode: str = "time",
):
    """Create a single publication-ready figure."""
    os.makedirs(output_dir, exist_ok=True)
    
    data = load_trajectory(env_name, seed, base_dir)
    pca_traj = data["pca_trajectory"]
    boundaries = data["trial_boundaries"]
    
    # Compute PCA variance
    pca_var = np.var(pca_traj, axis=0)
    pca_var = pca_var / pca_var.sum()
    
    # Get tail
    if last_periods is not None:
        tail_traj, _ = get_tail_trajectory(pca_traj, boundaries, last_periods=last_periods)
        suffix = f"last{last_periods}periods"
    elif tail_ratio is not None:
        tail_traj, _ = get_tail_trajectory(pca_traj, boundaries, tail_ratio=tail_ratio)
        suffix = f"tail{int(tail_ratio*100)}"
    else:
        tail_traj = pca_traj
        suffix = "full"
    
    # Title with key info
    period = len(pca_traj) // len(boundaries) if len(boundaries) > 0 else len(pca_traj)
    title = f"{env_name.capitalize()} (period={period} steps)"
    
    save_path = os.path.join(output_dir, f"{env_name}_seed{seed}_{suffix}_{color_mode}.png")
    
    plot_limit_cycle_clean(
        tail_traj,
        save_path,
        title=title,
        color_mode=color_mode,
        pca_var=pca_var,
        figsize=(6, 6),
    )
    
    # Also create period-colored version with offset (best for paper)
    if last_periods is not None:
        save_path2 = os.path.join(output_dir, f"{env_name}_seed{seed}_{suffix}_periods.png")
        plot_limit_cycle_with_periods(
            pca_traj,
            boundaries,
            save_path2,
            title=title,
            last_periods=last_periods,
            pca_var=pca_var,
            offset_scale=0.12,  # Small offset to show cyclic repetition
        )


def main():
    parser = argparse.ArgumentParser(description="Create paper-quality limit cycle figures")
    parser.add_argument("--env", type=str, required=True, choices=["coinrun", "heist", "jumper", "maze"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tail_ratio", type=float, default=None, help="Use last X%% of trajectory (e.g., 0.5)")
    parser.add_argument("--last_periods", type=int, default=None, help="Use last N periods")
    parser.add_argument("--color_mode", type=str, default="time", choices=["time", "solid", "overlap"])
    parser.add_argument("--comparison", action="store_true", help="Create comparison grid")
    parser.add_argument("--output_dir", type=str, default="paper_figures")
    parser.add_argument("--base_dir", type=str, default="limit_cycle_results")
    
    args = parser.parse_args()
    
    if args.comparison:
        plot_comparison_grid(args.env, args.seed, args.base_dir, args.output_dir)
    else:
        # Default: use last 3 periods if not specified
        if args.tail_ratio is None and args.last_periods is None:
            args.last_periods = 3
        
        create_paper_figure(
            args.env,
            args.seed,
            args.base_dir,
            args.output_dir,
            args.tail_ratio,
            args.last_periods,
            args.color_mode,
        )


if __name__ == "__main__":
    main()
