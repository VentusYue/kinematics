#!/usr/bin/env python3
"""
Test script for various limit cycle visualization methods.

Loads existing data from a run_dir and creates multiple visualization approaches
to find the best way to show limit cycles intuitively.

Usage:
    conda activate ede
    cd /root/backup/kinematics/dev_gru_claude
    python test_limit_cycle_viz.py --run_dir /root/backup/kinematics/dev_gru_claude/limit_cycle_runs/gru/coinrun/2026-01-27_210657_step
"""

import os
import sys
import json
import argparse
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

# For consistent style
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
})


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def load_task_data(task_dir: str) -> dict:
    """Load trace data for a single task."""
    tail_npz = os.path.join(task_dir, "trace_tail.npz")
    full_npz = os.path.join(task_dir, "trace_full.npz")
    metrics_json = os.path.join(task_dir, "metrics.json")
    
    result = {}
    
    # Load tail data
    if os.path.exists(tail_npz):
        data = np.load(tail_npz, allow_pickle=False)
        result["H_tail"] = data["hidden_tail"].astype(np.float32)
    
    # Load full data if available
    if os.path.exists(full_npz):
        data = np.load(full_npz, allow_pickle=False)
        result["H_full"] = data["hidden"].astype(np.float32)
        if "actions" in data:
            result["actions"] = data["actions"]
        if "dones" in data:
            result["dones"] = data["dones"]
    
    # Load metrics
    if os.path.exists(metrics_json):
        with open(metrics_json, "r") as f:
            result["metrics"] = json.load(f)
    
    return result


def get_top_tasks(run_dir: str, top_k: int = 5) -> list[dict]:
    """Get top-K tasks sorted by cycles_per_tail (more cycles = better)."""
    tasks_dir = os.path.join(run_dir, "tasks")
    tasks = []
    
    for name in os.listdir(tasks_dir):
        if not name.startswith("seed_"):
            continue
        seed = int(name.replace("seed_", ""))
        task_dir = os.path.join(tasks_dir, name)
        data = load_task_data(task_dir)
        if "H_tail" not in data or "metrics" not in data:
            continue
        
        period = int(data["metrics"].get("period", 9999))
        tail_steps = int(data["metrics"].get("tail_steps", 200))
        cycles_per_tail = tail_steps / max(1, period)
        
        tasks.append({
            "seed": seed,
            "task_dir": task_dir,
            "data": data,
            "period": period,
            "cycles_per_tail": cycles_per_tail,
            "metrics": data["metrics"],
        })
    
    # Sort by cycles_per_tail (descending)
    tasks.sort(key=lambda x: x["cycles_per_tail"], reverse=True)
    return tasks[:top_k]


# =============================================================================
# Visualization Method 0: Original (low alpha overlap)
# =============================================================================
def viz_original(ax, Z2: np.ndarray, *, color="blue", alpha=0.15, lw=1.0, title=""):
    """Original method: fixed color + low alpha overlap."""
    for i in range(len(Z2) - 1):
        ax.plot(
            [Z2[i, 0], Z2[i + 1, 0]],
            [Z2[i, 1], Z2[i + 1, 1]],
            color=color, alpha=alpha, linewidth=lw,
            solid_capstyle="round",
        )
    ax.scatter(Z2[0, 0], Z2[0, 1], s=40, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
    ax.scatter(Z2[-1, 0], Z2[-1, 1], s=40, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
    ax.set_title(title or "Original (alpha overlap)")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Visualization Method 2: Time-colored trajectory
# =============================================================================
def viz_time_colored(ax, Z2: np.ndarray, *, cmap="viridis", lw=1.5, title=""):
    """Color trajectory by time: early=purple, late=yellow."""
    T = len(Z2)
    points = Z2.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    norm = Normalize(vmin=0, vmax=T-1)
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=lw)
    lc.set_array(np.arange(T-1))
    ax.add_collection(lc)
    
    # Start/end markers
    ax.scatter(Z2[0, 0], Z2[0, 1], s=60, c="lime", edgecolors="k", linewidths=1, zorder=4, label="start (t=0)")
    ax.scatter(Z2[-1, 0], Z2[-1, 1], s=60, c="red", edgecolors="k", linewidths=1, zorder=4, label=f"end (t={T-1})")
    
    ax.autoscale()
    ax.set_title(title or "Time-colored (viridis: purple→yellow)")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label("Time step", fontsize=8)


# =============================================================================
# Visualization Method 3: Single-task cycle decomposition
# =============================================================================
def viz_cycle_decomposition(ax, Z2: np.ndarray, period: int, *, max_cycles=5, title=""):
    """Split trajectory into cycles and overlay them with different colors."""
    T = len(Z2)
    n_cycles = min(max_cycles, T // max(1, period))
    
    if n_cycles < 2 or period < 3:
        ax.text(0.5, 0.5, f"Not enough cycles\n(period={period}, T={T})",
                ha='center', va='center', transform=ax.transAxes, fontsize=10)
        ax.set_title(title or "Cycle decomposition (insufficient data)")
        return
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_cycles))
    
    for i in range(n_cycles):
        start = T - (n_cycles - i) * period
        end = start + period
        if start < 0:
            continue
        cycle = Z2[start:end+1]  # +1 to close the loop visually
        ax.plot(cycle[:, 0], cycle[:, 1], color=colors[i], lw=2, alpha=0.8,
                label=f"Cycle {i+1} (t={start}:{end})")
    
    ax.set_title(title or f"Cycle decomposition (period={period})")
    ax.legend(fontsize=7, loc="best")
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Visualization Method 4: Quiver/arrow flow field
# =============================================================================
def viz_quiver(ax, Z2: np.ndarray, *, arrow_every=5, scale=1.0, title=""):
    """Show trajectory with direction arrows."""
    T = len(Z2)
    
    # Draw trajectory as thin line
    ax.plot(Z2[:, 0], Z2[:, 1], color="gray", alpha=0.3, lw=0.5)
    
    # Sample points for arrows
    indices = np.arange(0, T-1, arrow_every)
    U = Z2[indices + 1, 0] - Z2[indices, 0]
    V = Z2[indices + 1, 1] - Z2[indices, 1]
    
    # Color arrows by time
    colors = plt.cm.viridis(indices / T)
    
    ax.quiver(Z2[indices, 0], Z2[indices, 1], U, V,
              color=colors, scale_units='xy', scale=scale, width=0.008,
              headwidth=4, headlength=5, alpha=0.8)
    
    ax.scatter(Z2[0, 0], Z2[0, 1], s=50, c="lime", edgecolors="k", linewidths=1, zorder=4, label="start")
    ax.scatter(Z2[-1, 0], Z2[-1, 1], s=50, c="red", edgecolors="k", linewidths=1, zorder=4, label="end")
    
    ax.set_title(title or "Quiver (direction arrows)")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Visualization Method 5: Poincaré section (basic version for panel)
# =============================================================================
# Custom color palette (user-specified aesthetic colors)
PHASE_PORTRAIT_COLORS = ["#C1E0DB", "#5CB0C3", "#F5BE8F", "#CCD376"]


def _make_custom_cmap(colors: list, n_bins: int = 256):
    """Create a smooth colormap from a list of hex colors."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("custom", colors, N=n_bins)


def viz_poincare(ax, Z2: np.ndarray, *, title=""):
    """Clean phase portrait with custom color gradient. No markers, no statistics."""
    T = len(Z2)
    if T < 2:
        return
    
    cmap = _make_custom_cmap(PHASE_PORTRAIT_COLORS)
    
    for i in range(T - 1):
        progress = i / max(1, T - 1)
        color = cmap(progress)
        ax.plot([Z2[i, 0], Z2[i+1, 0]], [Z2[i, 1], Z2[i+1, 1]], 
                color=color, alpha=0.5, lw=1.5, solid_capstyle='round')
    
    ax.set_xlabel("PC1", fontsize=10)
    ax.set_ylabel("PC2", fontsize=10)
    ax.set_title(title or "Phase Portrait")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)


def viz_poincare_advanced(Z2: np.ndarray, period: int, *, title="", out_path=None):
    """
    Advanced Poincaré section visualization with rigorous mathematical analysis.
    
    Mathematical foundation of limit cycle proof:
    ============================================
    1. Poincaré-Bendixson theorem: In 2D continuous systems, bounded trajectories 
       that don't approach fixed points must approach limit cycles.
    
    2. Poincaré Return Map P: Maps crossing y_n to next crossing y_{n+1}
       - Stable limit cycle ↔ Stable fixed point y* of P where P(y*) = y*
       - Stability criterion: |dP/dy|_{y*} < 1 (Floquet multiplier)
    
    3. Floquet Multiplier λ: Eigenvalue of linearized return map
       - |λ| < 1 → asymptotically stable (attracting) limit cycle
       - |λ| = 1 → neutrally stable (center-type)
       - |λ| > 1 → unstable (repelling) limit cycle
    
    4. Contraction Rate: -ln|λ| (positive = stable, negative = unstable)
    """
    T = len(Z2)
    cx, cy = Z2.mean(axis=0)
    
    # Find crossings (from left to right through section)
    crossings = []
    for i in range(T - 1):
        if Z2[i, 0] < cx <= Z2[i + 1, 0]:
            t = (cx - Z2[i, 0]) / (Z2[i + 1, 0] - Z2[i, 0] + 1e-8)
            y_cross = Z2[i, 1] + t * (Z2[i + 1, 1] - Z2[i, 1])
            crossings.append((i, y_cross))
    
    if len(crossings) < 5:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, f"Not enough crossings (n={len(crossings)}, need ≥5)", 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        if out_path:
            plt.savefig(out_path, dpi=250)
            plt.close(fig)
        return fig
    
    cross_t = np.array([c[0] for c in crossings])
    cross_y = np.array([c[1] for c in crossings])
    
    # Compute mathematical metrics
    y_n = cross_y[:-1]
    y_n1 = cross_y[1:]
    
    # Fixed point estimate (mean of steady-state crossings - use last 50%)
    n_steady = max(len(cross_y) // 2, 3)
    y_star = np.mean(cross_y[-n_steady:])
    y_star_std = np.std(cross_y[-n_steady:])
    
    # Estimate Floquet multiplier via linear regression on return map
    # P(y) ≈ y* + λ(y - y*) → y_{n+1} = y* + λ(y_n - y*)
    # Linear fit: y_{n+1} = a + b*y_n → λ ≈ b
    if len(y_n) >= 3:
        coeffs = np.polyfit(y_n, y_n1, 1)
        lambda_floquet = coeffs[0]  # slope = Floquet multiplier estimate
        intercept = coeffs[1]
        
        # Residuals for R² calculation
        y_pred = np.polyval(coeffs, y_n)
        ss_res = np.sum((y_n1 - y_pred) ** 2)
        ss_tot = np.sum((y_n1 - np.mean(y_n1)) ** 2) + 1e-10
        r_squared = 1 - ss_res / ss_tot
        
        # Contraction rate
        contraction_rate = -np.log(np.abs(lambda_floquet) + 1e-10)
    else:
        lambda_floquet = np.nan
        r_squared = np.nan
        contraction_rate = np.nan
    
    # Compute running standard deviation (shows convergence)
    window = max(5, len(cross_y) // 10)
    running_std = []
    running_idx = []
    for i in range(window, len(cross_y)):
        running_std.append(np.std(cross_y[i-window:i]))
        running_idx.append(cross_t[i])
    running_std = np.array(running_std)
    running_idx = np.array(running_idx)
    
    # Create figure with 6 subplots (2x3)
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(title or "Poincaré Section Analysis — Mathematical Limit Cycle Proof", 
                 fontsize=15, fontweight='bold', y=0.98)
    
    # ======================== Subplot 1: Trajectory with Section ========================
    ax1 = fig.add_subplot(2, 3, 1)
    # Draw trajectory with better visibility
    ax1.plot(Z2[:, 0], Z2[:, 1], color="#3366cc", alpha=0.4, lw=1.2, zorder=1)
    # Highlight last few cycles
    last_cycles = min(5, len(cross_y) // 2) * period
    if last_cycles > 0 and T > last_cycles:
        ax1.plot(Z2[-last_cycles:, 0], Z2[-last_cycles:, 1], 
                 color="#cc3333", alpha=0.7, lw=1.8, zorder=2, label=f"Last {last_cycles//period} cycles")
    # Section line
    y_range = Z2[:, 1].max() - Z2[:, 1].min()
    ax1.axvline(cx, color="darkgreen", linestyle="-", lw=2.5, alpha=0.9, zorder=3)
    ax1.axvline(cx, color="lime", linestyle="--", lw=1.5, alpha=0.7, zorder=3, label="Poincaré section")
    # Crossing points colored by time
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(crossings)))
    ax1.scatter(np.full(len(cross_y), cx), cross_y, s=80, c=colors,
               edgecolors="white", linewidths=0.8, zorder=5, marker='o')
    # Fixed point marker
    ax1.scatter([cx], [y_star], s=200, c='yellow', edgecolors='black', 
                linewidths=2, zorder=6, marker='*', label=f"Fixed point y*={y_star:.3f}")
    ax1.set_xlabel("PC1", fontsize=11)
    ax1.set_ylabel("PC2", fontsize=11)
    ax1.set_title(f"Phase Portrait with Poincaré Section\n(n={len(crossings)} crossings)", fontsize=12)
    ax1.legend(fontsize=9, loc='best')
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, alpha=0.3)
    
    # ======================== Subplot 2: Return Map with Analysis ========================
    ax2 = fig.add_subplot(2, 3, 2)
    # Scatter plot with time coloring
    colors2 = plt.cm.viridis(np.linspace(0.1, 0.9, len(y_n)))
    ax2.scatter(y_n, y_n1, c=colors2, s=60, edgecolors="white", linewidths=0.5, 
                alpha=0.85, zorder=3)
    
    # Diagonal line (identity)
    all_y = np.concatenate([y_n, y_n1])
    margin = (all_y.max() - all_y.min()) * 0.15
    lims = [all_y.min() - margin, all_y.max() + margin]
    ax2.plot(lims, lims, "k--", lw=2, alpha=0.6, label="Identity: $y_{n+1}=y_n$", zorder=1)
    
    # Fitted return map line
    if not np.isnan(lambda_floquet):
        fit_y = np.polyval(coeffs, np.array(lims))
        ax2.plot(lims, fit_y, "r-", lw=2.5, alpha=0.8, zorder=2,
                 label=f"Fit: λ={lambda_floquet:.4f}, R²={r_squared:.4f}")
    
    # Fixed point marker
    ax2.scatter([y_star], [y_star], s=250, c='yellow', edgecolors='black',
                linewidths=2, marker='*', zorder=5, label=f"Fixed point y*={y_star:.4f}")
    
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("$y_n$ (crossing n)", fontsize=11)
    ax2.set_ylabel("$y_{n+1}$ (crossing n+1)", fontsize=11)
    ax2.set_title("Poincaré Return Map $P(y_n) = y_{n+1}$\n(diagonal crossing = periodic orbit)", fontsize=12)
    ax2.legend(fontsize=9, loc='best')
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, alpha=0.3)
    
    # ======================== Subplot 3: Stability Metrics Box ========================
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.axis('off')
    
    # Determine stability classification
    if np.isnan(lambda_floquet):
        stability = "Insufficient data"
        stability_color = "gray"
    elif np.abs(lambda_floquet) < 0.9:
        stability = "STABLE (Attracting)"
        stability_color = "#2ecc71"  # green
    elif np.abs(lambda_floquet) < 1.0:
        stability = "WEAKLY STABLE"
        stability_color = "#f39c12"  # orange
    elif np.abs(lambda_floquet) < 1.1:
        stability = "MARGINALLY STABLE"
        stability_color = "#e67e22"  # dark orange
    else:
        stability = "UNSTABLE (Repelling)"
        stability_color = "#e74c3c"  # red
    
    # Create text box with mathematical analysis
    text_lines = [
        "━" * 40,
        "MATHEMATICAL LIMIT CYCLE ANALYSIS",
        "━" * 40,
        "",
        f"{'Floquet Multiplier λ:':<25} {lambda_floquet:.6f}" if not np.isnan(lambda_floquet) else "Floquet Multiplier: N/A",
        f"{'|λ| :':<25} {np.abs(lambda_floquet):.6f}" if not np.isnan(lambda_floquet) else "",
        "",
        f"{'Stability Criterion:':<25} |λ| < 1",
        f"{'Status:':<25} {stability}",
        "",
        f"{'Contraction Rate:':<25} {contraction_rate:.4f}" if not np.isnan(contraction_rate) else "",
        f"{'  (positive = stable)':<25}",
        "",
        "━" * 40,
        "FIXED POINT ANALYSIS",
        "━" * 40,
        "",
        f"{'Fixed Point y*:':<25} {y_star:.6f}",
        f"{'Std Dev (last 50%):':<25} {y_star_std:.6f}",
        f"{'Total Crossings:':<25} {len(crossings)}",
        f"{'Regression R²:':<25} {r_squared:.6f}" if not np.isnan(r_squared) else "",
        "",
        "━" * 40,
        "INTERPRETATION",
        "━" * 40,
        "",
        "• λ close to 0: Fast convergence",
        "• λ close to 1: Slow convergence", 
        "• σ small: Tight cycle",
        "• R² high: Linear return map",
    ]
    
    text = "\n".join(text_lines)
    ax3.text(0.05, 0.95, text, transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', 
                       edgecolor=stability_color, linewidth=3))
    ax3.set_title(f"Stability: {stability}", fontsize=14, fontweight='bold', color=stability_color)
    
    # ======================== Subplot 4: Distribution with KDE ========================
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Histogram
    n_bins = min(40, max(10, len(cross_y) // 3))
    counts, bins, patches = ax4.hist(cross_y, bins=n_bins, color="#3498db", 
                                      edgecolor="white", alpha=0.7, density=True)
    
    # KDE overlay
    from scipy.stats import gaussian_kde
    if len(cross_y) > 5:
        kde = gaussian_kde(cross_y)
        x_kde = np.linspace(cross_y.min(), cross_y.max(), 200)
        ax4.plot(x_kde, kde(x_kde), 'r-', lw=2.5, label='KDE', zorder=5)
    
    # Mean and std lines
    ax4.axvline(y_star, color="darkgreen", linestyle="-", lw=2.5, 
                label=f"y* = {y_star:.4f}")
    ax4.axvline(y_star + y_star_std, color="orange", linestyle="--", lw=1.5)
    ax4.axvline(y_star - y_star_std, color="orange", linestyle="--", lw=1.5,
                label=f"±1σ = {y_star_std:.4f}")
    
    ax4.set_xlabel("Crossing y-coordinate", fontsize=11)
    ax4.set_ylabel("Density", fontsize=11)
    ax4.set_title("Distribution of Poincaré Crossings\n(narrow peak = stable limit cycle)", fontsize=12)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # ======================== Subplot 5: Convergence Over Time ========================
    ax5 = fig.add_subplot(2, 3, 5)
    
    # Plot crossings over time
    colors5 = plt.cm.plasma(np.linspace(0.1, 0.9, len(crossings)))
    ax5.scatter(cross_t, cross_y, c=colors5, s=50, edgecolors="white", 
                linewidths=0.5, alpha=0.8, zorder=3)
    
    # Mean line and ±1σ band
    ax5.axhline(y_star, color="darkgreen", linestyle="-", lw=2, label=f"y* = {y_star:.4f}")
    ax5.fill_between([cross_t.min(), cross_t.max()], 
                     y_star - y_star_std, y_star + y_star_std,
                     alpha=0.25, color="green", label=f"±1σ region")
    
    # Trend line (if there's convergence)
    if len(cross_t) > 5:
        z = np.polyfit(cross_t, cross_y, 1)
        trend = np.polyval(z, cross_t)
        ax5.plot(cross_t, trend, 'r--', lw=1.5, alpha=0.7, label=f"Trend: {z[0]:.2e}/step")
    
    ax5.set_xlabel("Time step", fontsize=11)
    ax5.set_ylabel("Crossing y-coordinate", fontsize=11)
    ax5.set_title("Crossings Over Time\n(flat = converged to limit cycle)", fontsize=12)
    ax5.legend(fontsize=9, loc='best')
    ax5.grid(True, alpha=0.3)
    
    # ======================== Subplot 6: Running Std (Convergence Proof) ========================
    ax6 = fig.add_subplot(2, 3, 6)
    
    if len(running_std) > 2:
        ax6.semilogy(running_idx, running_std, 'b-', lw=2, alpha=0.8, label='Running σ')
        ax6.scatter(running_idx, running_std, c=plt.cm.viridis(np.linspace(0, 1, len(running_std))),
                   s=30, zorder=3)
        
        # Final std reference
        ax6.axhline(y_star_std, color="red", linestyle="--", lw=2, 
                    label=f"Final σ = {y_star_std:.5f}")
        
        # Fit exponential decay (if converging)
        if running_std[0] > running_std[-1] * 1.5:
            try:
                log_std = np.log(running_std + 1e-10)
                decay_fit = np.polyfit(running_idx, log_std, 1)
                decay_rate = -decay_fit[0]
                fitted = np.exp(np.polyval(decay_fit, running_idx))
                ax6.plot(running_idx, fitted, 'g--', lw=2, alpha=0.7,
                        label=f"Exp decay: τ={1/decay_rate:.1f}")
            except:
                pass
        
        ax6.set_xlabel("Time step", fontsize=11)
        ax6.set_ylabel("Running Std Dev (log scale)", fontsize=11)
        ax6.set_title(f"Convergence Analysis (window={window})\n(decreasing = attracting limit cycle)", fontsize=12)
        ax6.legend(fontsize=9, loc='best')
        ax6.grid(True, alpha=0.3)
    else:
        ax6.text(0.5, 0.5, "Insufficient data for convergence analysis",
                 ha='center', va='center', transform=ax6.transAxes, fontsize=11)
        ax6.set_title("Convergence Analysis", fontsize=12)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor='white')
        plt.close(fig)
    
    return fig


# =============================================================================
# Visualization Method 6: 3D time spiral (basic version for panel)
# =============================================================================
def viz_3d_spiral(ax, Z2: np.ndarray, *, cmap="viridis", title=""):
    """3D plot with X, Y as PCA dims and Z as time (basic version)."""
    T = len(Z2)
    t = np.arange(T)
    
    # Color by time
    colors = plt.cm.get_cmap(cmap)(t / T)
    
    # Plot continuous line with color gradient
    for i in range(T - 1):
        ax.plot([Z2[i, 0], Z2[i+1, 0]],
                [Z2[i, 1], Z2[i+1, 1]],
                [t[i], t[i+1]], color=colors[i], alpha=0.7, lw=1.5)
    
    # Add projection on XY plane (z=0)
    ax.plot(Z2[:, 0], Z2[:, 1], np.zeros(T), color="gray", alpha=0.3, lw=0.5)
    
    # Better viewing angle
    ax.view_init(elev=25, azim=45)
    
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("Time")
    ax.set_title(title or "3D time spiral")


def viz_3d_spiral_advanced(Z2: np.ndarray, period: int, *, title="", out_path=None):
    """
    Advanced 3D time spiral visualization — Limit Cycle as a Clear Helix.
    
    HYBRID APPROACH: Combines tube structure (showing density) with clear helix lines.
    
    Key features:
    1. Semi-transparent ribbon/surface showing the "tube" structure
    2. Highlighted individual cycles on top for clarity
    3. Smooth color gradient from early (blue) to late (yellow)
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    T = len(Z2)
    cx, cy = Z2.mean(axis=0)
    
    # Calculate number of complete cycles
    n_total_cycles = T // max(1, period)
    n_display_cycles = min(12, max(4, n_total_cycles))  # Show 4-12 cycles
    
    # Use more cycles for the ribbon effect
    n_ribbon_cycles = min(20, n_total_cycles)
    ribbon_start_idx = max(0, T - n_ribbon_cycles * period)
    Z_ribbon = Z2[ribbon_start_idx:]
    t_ribbon = np.arange(len(Z_ribbon))
    
    # Fewer cycles for highlighted overlay
    n_highlight_cycles = min(5, n_display_cycles)
    highlight_start_idx = max(0, T - n_highlight_cycles * period)
    Z_highlight = Z2[highlight_start_idx:]
    t_highlight = np.arange(len(Z_highlight))
    
    # Create figure
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(title or f"3D Time Spiral — Limit Cycle as Helix (period={period})", 
                 fontsize=15, fontweight='bold', y=0.98)
    
    # ======================== Main 3D view with ribbon + highlighted cycles ========================
    ax_main = fig.add_subplot(2, 3, (1, 4), projection='3d')
    
    # --- Layer 1: Semi-transparent ribbon connecting cycles (the "tube" effect) ---
    # Create triangular mesh between adjacent time steps
    if len(Z_ribbon) > period + 1:
        # Sample every few steps to avoid too dense mesh
        step = max(1, period // 8)
        mesh_indices = np.arange(0, len(Z_ribbon) - 1, step)
        
        # Create ribbon surface by connecting trajectory with slight offset
        for i in mesh_indices[:-1]:
            if i + step >= len(Z_ribbon):
                break
            # Current and next point
            p1 = [Z_ribbon[i, 0], Z_ribbon[i, 1], t_ribbon[i]]
            p2 = [Z_ribbon[i + step, 0], Z_ribbon[i + step, 1], t_ribbon[i + step]]
            
            # Progress for coloring (0 to 1)
            progress = i / len(Z_ribbon)
            color = plt.cm.viridis(progress)
            
            # Draw line segment with varying alpha based on position
            alpha = 0.15 + 0.15 * progress  # Fade in over time
            ax_main.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                        color=color, alpha=alpha, lw=1.2)
    
    # --- Layer 2: Continuous time-colored trajectory (medium visibility) ---
    for i in range(len(Z_ribbon) - 1):
        progress = i / len(Z_ribbon)
        color = plt.cm.plasma(progress)
        alpha = 0.25 + 0.35 * progress  # Later = more visible
        ax_main.plot([Z_ribbon[i, 0], Z_ribbon[i+1, 0]], 
                    [Z_ribbon[i, 1], Z_ribbon[i+1, 1]], 
                    [t_ribbon[i], t_ribbon[i+1]], 
                    color=color, alpha=alpha, lw=1.8)
    
    # --- Layer 3: Highlighted individual cycles (clear, on top) ---
    highlight_colors = plt.cm.Set1(np.linspace(0, 0.8, n_highlight_cycles))
    for cycle_idx in range(n_highlight_cycles):
        c_start = cycle_idx * period
        c_end = min(c_start + period + 1, len(Z_highlight))
        if c_start >= len(Z_highlight):
            break
        
        cycle_z = Z_highlight[c_start:c_end]
        # Time offset: cycles start from where Z_highlight begins
        cycle_t = t_highlight[c_start:c_end] + (len(t_ribbon) - len(t_highlight))
        color = highlight_colors[cycle_idx]
        
        # Thick highlighted line
        ax_main.plot(cycle_z[:, 0], cycle_z[:, 1], cycle_t, 
                    color=color, alpha=0.95, lw=3.5, solid_capstyle='round',
                    label=f'Cycle {cycle_idx+1}' if cycle_idx < 3 else None)
        
        # Mark cycle start with sphere
        ax_main.scatter([cycle_z[0, 0]], [cycle_z[0, 1]], [cycle_t[0]],
                       s=80, c=[color], marker='o', edgecolors='white', linewidths=1.5, zorder=10)
    
    # --- Ground projection (2D shadow) ---
    ax_main.plot(Z_ribbon[:, 0], Z_ribbon[:, 1], np.zeros(len(Z_ribbon)), 
                 color="gray", alpha=0.25, lw=1.2, linestyle='-')
    
    # --- Center axis ---
    ax_main.plot([cx, cx], [cy, cy], [0, t_ribbon[-1]], 
                 color="red", alpha=0.3, lw=1.5, linestyle=':', label='Center')
    
    # Start/end markers
    ax_main.scatter([Z_ribbon[0, 0]], [Z_ribbon[0, 1]], [0],
                   s=180, c='lime', marker='^', edgecolors='black', linewidths=2, zorder=15, label='Start')
    ax_main.scatter([Z_ribbon[-1, 0]], [Z_ribbon[-1, 1]], [t_ribbon[-1]],
                   s=180, c='crimson', marker='v', edgecolors='black', linewidths=2, zorder=15, label='End')
    
    ax_main.view_init(elev=22, azim=40)
    ax_main.set_xlabel("PC1", fontsize=11, labelpad=8)
    ax_main.set_ylabel("PC2", fontsize=11, labelpad=8)
    ax_main.set_zlabel("Time", fontsize=11, labelpad=8)
    ax_main.set_title(f"3D Helix View — Ribbon + Highlighted Cycles\n(period={period}, {n_ribbon_cycles} cycles shown)", fontsize=12)
    ax_main.legend(fontsize=8, loc='upper left', ncol=2)
    
    # ======================== 2D cycle overlay ========================
    ax_2d = fig.add_subplot(2, 3, 2)
    
    # Background: all cycles as light traces
    for i in range(0, len(Z_ribbon) - period, period):
        cycle = Z_ribbon[i:i+period+1]
        if len(cycle) > 1:
            progress = i / len(Z_ribbon)
            ax_2d.plot(cycle[:, 0], cycle[:, 1], color=plt.cm.Greys(0.3 + 0.3*progress), 
                      lw=0.8, alpha=0.4)
    
    # Foreground: highlighted cycles
    for cycle_idx in range(n_highlight_cycles):
        c_start = cycle_idx * period
        c_end = min(c_start + period + 1, len(Z_highlight))
        if c_start >= len(Z_highlight):
            break
        
        cycle_z = Z_highlight[c_start:c_end]
        color = highlight_colors[cycle_idx]
        
        ax_2d.plot(cycle_z[:, 0], cycle_z[:, 1], color=color, lw=2.5, alpha=0.9,
                   label=f"Cycle {cycle_idx + 1}")
        ax_2d.scatter(cycle_z[0, 0], cycle_z[0, 1], s=70, c=[color], 
                      edgecolors='white', linewidths=1.5, zorder=5)
    
    ax_2d.scatter([cx], [cy], s=120, c='red', marker='+', linewidths=3, zorder=6, label='Center')
    ax_2d.set_xlabel("PC1", fontsize=11)
    ax_2d.set_ylabel("PC2", fontsize=11)
    ax_2d.set_title("Cycle-by-Cycle Overlay (2D)\n→ Overlapping cycles = limit cycle", fontsize=12)
    ax_2d.legend(fontsize=8, loc='best', ncol=2)
    ax_2d.set_aspect("equal", adjustable="datalim")
    ax_2d.grid(True, alpha=0.3)
    
    # ======================== Side view (PC1 vs Time) ========================
    ax_side = fig.add_subplot(2, 3, 3)
    
    # Background ribbon
    for i in range(len(Z_ribbon) - 1):
        progress = i / len(Z_ribbon)
        ax_side.plot([t_ribbon[i], t_ribbon[i+1]], [Z_ribbon[i, 0], Z_ribbon[i+1, 0]], 
                    color=plt.cm.plasma(progress), alpha=0.4, lw=1)
    
    # Highlighted cycles
    for cycle_idx in range(n_highlight_cycles):
        c_start = cycle_idx * period
        c_end = min(c_start + period + 1, len(Z_highlight))
        if c_start >= len(Z_highlight):
            break
        
        cycle_z = Z_highlight[c_start:c_end]
        cycle_t = t_highlight[c_start:c_end] + (len(t_ribbon) - len(t_highlight))
        color = highlight_colors[cycle_idx]
        
        ax_side.plot(cycle_t, cycle_z[:, 0], color=color, lw=2.5, alpha=0.9)
        ax_side.scatter(cycle_t[0], cycle_z[0, 0], s=50, c=[color], 
                       edgecolors='white', linewidths=1, zorder=5)
    
    # Period markers
    for i in range(n_ribbon_cycles + 1):
        t_mark = i * period
        if t_mark < len(t_ribbon):
            ax_side.axvline(t_mark, color='gray', alpha=0.2, linestyle='--', lw=0.8)
    
    ax_side.set_xlabel("Time", fontsize=11)
    ax_side.set_ylabel("PC1", fontsize=11)
    ax_side.set_title("PC1 vs Time (Oscillation)\n→ Periodic = limit cycle", fontsize=12)
    ax_side.grid(True, alpha=0.3)
    
    # ======================== Radius over time ========================
    ax_radius = fig.add_subplot(2, 3, 5)
    
    Z_centered = Z_ribbon - np.array([cx, cy])
    radius = np.sqrt(Z_centered[:, 0]**2 + Z_centered[:, 1]**2)
    
    # Continuous colored line
    for i in range(len(radius) - 1):
        progress = i / len(radius)
        ax_radius.plot([t_ribbon[i], t_ribbon[i+1]], [radius[i], radius[i+1]], 
                      color=plt.cm.plasma(progress), alpha=0.6, lw=1.5)
    
    mean_r = np.mean(radius)
    std_r = np.std(radius)
    ax_radius.axhline(mean_r, color='darkgreen', linestyle='-', lw=2, label=f'Mean r={mean_r:.2f}')
    ax_radius.fill_between([0, len(t_ribbon)], mean_r - std_r, mean_r + std_r,
                           alpha=0.15, color='green', label=f'±1σ={std_r:.2f}')
    
    ax_radius.set_xlabel("Time", fontsize=11)
    ax_radius.set_ylabel("Radius from center", fontsize=11)
    ax_radius.set_title("Radius vs Time\n→ Constant radius = stable attractor", fontsize=12)
    ax_radius.legend(fontsize=9)
    ax_radius.grid(True, alpha=0.3)
    
    # ======================== Angular phase ========================
    ax_phase = fig.add_subplot(2, 3, 6)
    
    theta = np.arctan2(Z_centered[:, 1], Z_centered[:, 0])
    theta_unwrap = np.unwrap(theta)
    
    # Continuous colored line
    for i in range(len(theta_unwrap) - 1):
        progress = i / len(theta_unwrap)
        ax_phase.plot([t_ribbon[i], t_ribbon[i+1]], [theta_unwrap[i], theta_unwrap[i+1]], 
                     color=plt.cm.plasma(progress), alpha=0.7, lw=1.5)
    
    # Expected and actual slopes
    expected_slope = 2 * np.pi / period
    expected_line = theta_unwrap[0] + expected_slope * t_ribbon
    ax_phase.plot(t_ribbon, expected_line, 'k--', lw=1.5, alpha=0.4, 
                  label=f'Expected: {expected_slope:.3f} rad/step')
    
    actual_coeffs = np.polyfit(t_ribbon, theta_unwrap, 1)
    actual_slope = actual_coeffs[0]
    ax_phase.plot(t_ribbon, np.polyval(actual_coeffs, t_ribbon), 'g-', lw=2, alpha=0.6,
                  label=f'Actual: {actual_slope:.3f} rad/step')
    
    ax_phase.set_xlabel("Time", fontsize=11)
    ax_phase.set_ylabel("Phase (rad)", fontsize=11)
    ax_phase.set_title("Phase Progression\n→ Linear = constant angular velocity", fontsize=12)
    ax_phase.legend(fontsize=9)
    ax_phase.grid(True, alpha=0.3)
    
    actual_period_est = 2 * np.pi / actual_slope if actual_slope != 0 else float('inf')
    ax_phase.text(0.02, 0.98, f"Est. period: {actual_period_est:.1f}\nDetected: {period}",
                  transform=ax_phase.transAxes, fontsize=10, va='top',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor='white')
        plt.close(fig)
    
    return fig


# =============================================================================
# Visualization Method 7: Return map
# =============================================================================
def viz_return_map(ax, Z2: np.ndarray, period: int, *, title=""):
    """Plot x(t) vs x(t+period) - stable cycle shows diagonal clustering."""
    T = len(Z2)
    
    if period < 2 or T < period + 10:
        ax.text(0.5, 0.5, f"Insufficient data\n(period={period}, T={T})",
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title or "Return map (insufficient data)")
        return
    
    # Use PC1 for return map
    pc1 = Z2[:, 0]
    x_t = pc1[:-period]
    x_t_period = pc1[period:]
    
    # Color by time
    colors = plt.cm.viridis(np.arange(len(x_t)) / len(x_t))
    
    ax.scatter(x_t, x_t_period, c=colors, s=10, alpha=0.7)
    
    # Draw diagonal (perfect cycle would cluster on this)
    lims = [min(x_t.min(), x_t_period.min()), max(x_t.max(), x_t_period.max())]
    ax.plot(lims, lims, "r--", lw=1.5, alpha=0.5, label="x(t) = x(t+T)")
    
    ax.set_xlabel(f"PC1(t)")
    ax.set_ylabel(f"PC1(t + {period})")
    ax.set_title(title or f"Return map (T={period})")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Visualization Method 8: Polar/radial plot
# =============================================================================
def viz_polar(ax, Z2: np.ndarray, *, title=""):
    """Transform to polar coordinates - stable cycle shows constant radius."""
    T = len(Z2)
    
    # Center the trajectory
    cx, cy = Z2.mean(axis=0)
    Z_centered = Z2 - np.array([cx, cy])
    
    # Convert to polar
    r = np.sqrt(Z_centered[:, 0]**2 + Z_centered[:, 1]**2)
    theta = np.arctan2(Z_centered[:, 1], Z_centered[:, 0])
    
    # Unwrap theta to show continuous rotation
    theta_unwrapped = np.unwrap(theta)
    
    # Color by time
    colors = plt.cm.viridis(np.arange(T) / T)
    
    ax.scatter(theta_unwrapped, r, c=colors, s=5, alpha=0.7)
    ax.plot(theta_unwrapped, r, color="gray", alpha=0.2, lw=0.5)
    
    ax.set_xlabel("Angle (radians, unwrapped)")
    ax.set_ylabel("Radius")
    ax.axhline(r.mean(), color="red", linestyle="--", alpha=0.5, label=f"mean r={r.mean():.2f}")
    ax.set_title(title or "Polar view (angle vs radius)")
    ax.legend(fontsize=8)


# =============================================================================
# Visualization Method 9: Phase portrait with density
# =============================================================================
def viz_density(ax, Z2: np.ndarray, *, bins=50, title=""):
    """2D histogram showing where trajectory spends most time."""
    ax.hist2d(Z2[:, 0], Z2[:, 1], bins=bins, cmap="hot", alpha=0.8)
    ax.plot(Z2[:, 0], Z2[:, 1], color="cyan", alpha=0.3, lw=0.3)
    ax.scatter(Z2[0, 0], Z2[0, 1], s=40, c="lime", edgecolors="k", zorder=4)
    ax.scatter(Z2[-1, 0], Z2[-1, 1], s=40, c="white", edgecolors="k", zorder=4)
    ax.set_title(title or "Density heatmap")
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Visualization Method 10: Cycle-aligned stroboscopic
# =============================================================================
def viz_stroboscopic(ax, Z2: np.ndarray, period: int, *, title=""):
    """Sample at period intervals - stable cycle shows tight cluster."""
    T = len(Z2)
    
    if period < 2:
        ax.text(0.5, 0.5, "Invalid period", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title or "Stroboscopic")
        return
    
    # Draw full trajectory faintly
    ax.plot(Z2[:, 0], Z2[:, 1], color="gray", alpha=0.1, lw=0.5)
    
    # Sample at period intervals
    indices = np.arange(0, T, period)
    samples = Z2[indices]
    
    # Color by which cycle
    colors = plt.cm.plasma(np.arange(len(indices)) / len(indices))
    
    ax.scatter(samples[:, 0], samples[:, 1], c=colors, s=100, edgecolors="k",
               linewidths=1, zorder=5, alpha=0.9)
    
    # Number the samples
    for i, (x, y) in enumerate(samples):
        ax.annotate(str(i), (x, y), fontsize=7, ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points')
    
    ax.set_title(title or f"Stroboscopic (sample every {period} steps)")
    ax.set_aspect("equal", adjustable="datalim")


# =============================================================================
# Main function
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True,
                        help="Path to existing run directory with tasks/")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Number of top tasks to visualize (ignored if --seeds is set)")
    parser.add_argument("--seeds", type=str, default="",
                        help="Comma-separated list of specific seeds to visualize (e.g., '197,34,13')")
    parser.add_argument("--out_root", type=str, default="/root/backup/kinematics/dev_gru_claude/viz_test",
                        help="Root output directory (parallel to limit_cycle_runs)")
    args = parser.parse_args()
    
    run_dir = args.run_dir
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    
    # Extract env_name and recurrent_type from run_dir path
    # Expected path: .../limit_cycle_runs/{recurrent_type}/{env_name}/{run_id}/
    parts = run_dir.rstrip("/").split("/")
    run_id = parts[-1] if len(parts) > 0 else "unknown"
    env_name = parts[-2] if len(parts) > 1 else "unknown"
    recurrent_type = parts[-3] if len(parts) > 2 else "gru"
    
    # Create output directory: {out_root}/{recurrent_type}/{env_name}/{run_id}_{timestamp}/
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _ensure_dir(os.path.join(args.out_root, recurrent_type, env_name, f"{run_id}_{timestamp}"))
    print(f"Output directory: {out_dir}")
    
    # Load tasks - either by specific seeds or top_k
    if args.seeds.strip():
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        tasks = []
        tasks_dir = os.path.join(run_dir, "tasks")
        for seed in seed_list:
            task_dir = os.path.join(tasks_dir, f"seed_{seed}")
            if not os.path.isdir(task_dir):
                print(f"Warning: seed {seed} not found, skipping")
                continue
            data = load_task_data(task_dir)
            if "H_tail" not in data or "metrics" not in data:
                print(f"Warning: seed {seed} missing data, skipping")
                continue
            period = int(data["metrics"].get("period", 9999))
            tail_steps = int(data["metrics"].get("tail_steps", 200))
            cycles_per_tail = tail_steps / max(1, period)
            tasks.append({
                "seed": seed,
                "task_dir": task_dir,
                "data": data,
                "period": period,
                "cycles_per_tail": cycles_per_tail,
                "metrics": data["metrics"],
            })
        print(f"Loaded {len(tasks)} tasks from specified seeds: {seed_list}")
    else:
        tasks = get_top_tasks(run_dir, top_k=args.top_k)
        print(f"Loaded {len(tasks)} top tasks")
    
    for task in tasks:
        seed = task["seed"]
        period = task["period"]
        cycles = task["cycles_per_tail"]
        data = task["data"]
        
        print(f"\nProcessing seed={seed}, period={period}, cycles={cycles:.1f}")
        
        # Get trajectory data
        H = data.get("H_full", data.get("H_tail"))
        if H is None:
            print(f"  No hidden data for seed {seed}, skipping")
            continue
        
        # PCA to 2D
        pca = PCA(n_components=2)
        Z2 = pca.fit_transform(H)
        evr = pca.explained_variance_ratio_
        
        # Create comprehensive figure
        fig = plt.figure(figsize=(20, 24))
        fig.suptitle(f"Limit Cycle Visualizations | seed={seed} | period={period} | cycles={cycles:.1f}\n"
                     f"PCA explained variance: PC1={evr[0]:.3f}, PC2={evr[1]:.3f}",
                     fontsize=14, y=0.995)
        
        # 1. Original
        ax1 = fig.add_subplot(4, 3, 1)
        viz_original(ax1, Z2, title="0. Original (alpha overlap)")
        
        # 2. Time-colored
        ax2 = fig.add_subplot(4, 3, 2)
        viz_time_colored(ax2, Z2, title="2. Time-colored")
        
        # 3. Cycle decomposition
        ax3 = fig.add_subplot(4, 3, 3)
        viz_cycle_decomposition(ax3, Z2, period, title="3. Cycle decomposition")
        
        # 4. Quiver
        ax4 = fig.add_subplot(4, 3, 4)
        viz_quiver(ax4, Z2, arrow_every=max(3, period//5), title="4. Quiver (arrows)")
        
        # 5. Poincaré section
        ax5 = fig.add_subplot(4, 3, 5)
        viz_poincare(ax5, Z2, title="5. Poincaré section")
        
        # 6. 3D spiral
        ax6 = fig.add_subplot(4, 3, 6, projection='3d')
        viz_3d_spiral(ax6, Z2, title="6. 3D time spiral")
        
        # 7. Return map
        ax7 = fig.add_subplot(4, 3, 7)
        viz_return_map(ax7, Z2, period, title="7. Return map")
        
        # 8. Polar view
        ax8 = fig.add_subplot(4, 3, 8)
        viz_polar(ax8, Z2, title="8. Polar (angle vs radius)")
        
        # 9. Density heatmap
        ax9 = fig.add_subplot(4, 3, 9)
        viz_density(ax9, Z2, title="9. Density heatmap")
        
        # 10. Stroboscopic
        ax10 = fig.add_subplot(4, 3, 10)
        viz_stroboscopic(ax10, Z2, period, title="10. Stroboscopic")
        
        # 11. Time-colored with higher linewidth
        ax11 = fig.add_subplot(4, 3, 11)
        viz_time_colored(ax11, Z2, lw=3, title="2b. Time-colored (thick)")
        
        # 12. Cycle decomposition with more cycles
        ax12 = fig.add_subplot(4, 3, 12)
        viz_cycle_decomposition(ax12, Z2, period, max_cycles=10, title="3b. Cycle decomp (10 cycles)")
        
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        out_png = os.path.join(out_dir, f"viz_seed_{seed}.png")
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_png}")
        
        # Save clean phase portrait (main output with custom colors)
        fig_phase, ax_phase = plt.subplots(figsize=(8, 7))
        viz_poincare(ax_phase, Z2, title=f"seed={seed} | period={period} | cycles={cycles:.1f}")
            plt.tight_layout()
        out_phase = os.path.join(out_dir, f"viz_seed_{seed}_phase_portrait.png")
        plt.savefig(out_phase, dpi=250, facecolor='white', bbox_inches='tight')
        plt.close(fig_phase)
        print(f"  Saved: {out_phase}")
    
    print(f"\n=== Done! All outputs in: {out_dir} ===")


if __name__ == "__main__":
main()
