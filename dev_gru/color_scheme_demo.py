"""
Color scheme demo for limit cycle visualization across architectures.

Generate sample plots with different color schemes for user to choose.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.decomposition import PCA

# Define multiple color schemes to try
COLOR_SCHEMES = {
    "scheme_A": {
        # Deep, saturated colors - classic academic style
        "gru": {"base": "#2E86AB", "name": "GRU (blue)"},      # steel blue
        "rnn": {"base": "#A23B72", "name": "RNN (magenta)"},   # dark magenta
        "mamba": {"base": "#F18F01", "name": "Mamba (orange)"}, # vivid orange
        "perturb_alphas": [0.25, 0.12, 0.08, 0.06],  # baseline, p1, p2, p3
        "description": "Deep saturated: blue/magenta/orange",
    },
    "scheme_B": {
        # Colorblind-friendly (Wong palette inspired)
        "gru": {"base": "#0072B2", "name": "GRU (blue)"},      # blue
        "rnn": {"base": "#D55E00", "name": "RNN (vermillion)"},# vermillion
        "mamba": {"base": "#009E73", "name": "Mamba (green)"}, # bluish green
        "perturb_alphas": [0.28, 0.14, 0.10, 0.07],
        "description": "Colorblind-friendly: blue/vermillion/green",
    },
    "scheme_C": {
        # Nature journal style - muted but distinct
        "gru": {"base": "#4477AA", "name": "GRU (blue)"},      # muted blue
        "rnn": {"base": "#EE6677", "name": "RNN (pink)"},      # muted pink
        "mamba": {"base": "#228833", "name": "Mamba (green)"}, # muted green
        "perturb_alphas": [0.30, 0.15, 0.10, 0.07],
        "description": "Nature style: muted blue/pink/green",
    },
    "scheme_D": {
        # High contrast for presentations
        "gru": {"base": "#1F77B4", "name": "GRU (blue)"},      # matplotlib default blue
        "rnn": {"base": "#FF7F0E", "name": "RNN (orange)"},    # matplotlib default orange  
        "mamba": {"base": "#2CA02C", "name": "Mamba (green)"}, # matplotlib default green
        "perturb_alphas": [0.35, 0.18, 0.12, 0.08],
        "description": "High contrast: classic matplotlib C0/C1/C2",
    },
    "scheme_E": {
        # Cool vs Warm distinction
        "gru": {"base": "#3366CC", "name": "GRU (royal blue)"},   # royal blue
        "rnn": {"base": "#DC3912", "name": "RNN (red)"},          # google red
        "mamba": {"base": "#FF9900", "name": "Mamba (amber)"},    # amber/gold
        "perturb_alphas": [0.30, 0.15, 0.10, 0.06],
        "description": "Cool vs Warm: royal blue / red / amber",
    },
}


def generate_fake_limit_cycle(n_points=500, noise=0.02, n_loops=8, shape="ellipse"):
    """Generate synthetic limit cycle data for demo."""
    t = np.linspace(0, n_loops * 2 * np.pi, n_points)
    if shape == "ellipse":
        x = np.cos(t) + noise * np.random.randn(n_points)
        y = 0.6 * np.sin(t) + noise * np.random.randn(n_points)
    elif shape == "figure8":
        x = np.sin(t) + noise * np.random.randn(n_points)
        y = np.sin(2 * t) * 0.5 + noise * np.random.randn(n_points)
    elif shape == "square":
        # Rounded square
        x = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.5 + noise * np.random.randn(n_points)
        y = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.5 + noise * np.random.randn(n_points)
    return np.column_stack([x, y])


def draw_trajectory_overlap(ax, XY, *, color, lw=1.0, alpha=0.15):
    """Draw trajectory with overlapping segments."""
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


def add_perturbation(Z, perturb_step, sigma=0.15):
    """Add perturbation at a specific step."""
    Z_perturbed = Z.copy()
    Z_perturbed[perturb_step:] += sigma * np.random.randn(Z.shape[0] - perturb_step, 2)
    # Let it relax back toward the cycle
    decay = np.exp(-np.arange(Z.shape[0] - perturb_step) / 50.0)
    Z_perturbed[perturb_step:] = (
        Z[perturb_step:] + 
        (Z_perturbed[perturb_step:] - Z[perturb_step:]) * decay[:, None]
    )
    return Z_perturbed


def plot_single_arch_perturb(ax, scheme, arch, shape="ellipse", n_variants=3):
    """Plot one architecture with baseline + perturbed variants."""
    color = scheme[arch]["base"]
    alphas = scheme["perturb_alphas"]
    
    # Generate baseline
    Z_base = generate_fake_limit_cycle(n_points=600, noise=0.015, n_loops=10, shape=shape)
    
    # Draw baseline (most visible)
    draw_trajectory_overlap(ax, Z_base, color=color, lw=1.5, alpha=alphas[0])
    
    # Draw perturbed variants (progressively lighter)
    for vi in range(n_variants):
        perturb_step = 100 + vi * 50
        Z_p = add_perturbation(Z_base, perturb_step, sigma=0.12 + vi * 0.03)
        draw_trajectory_overlap(ax, Z_p, color=color, lw=1.0, alpha=alphas[min(vi + 1, len(alphas) - 1)])
    
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.2)
    ax.set_title(f"{scheme[arch]['name']}", fontsize=10, fontweight="bold")


def create_scheme_demo(scheme_name, scheme, out_dir):
    """Create a demo figure for one color scheme."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    
    archs = ["gru", "rnn", "mamba"]
    shapes = ["ellipse", "figure8", "square"]
    shape_names = ["Env A (ellipse)", "Env B (figure-8)", "Env C (square)"]
    
    for row, arch in enumerate(archs):
        for col, (shape, shape_name) in enumerate(zip(shapes, shape_names)):
            ax = axes[row, col]
            plot_single_arch_perturb(ax, scheme, arch, shape=shape)
            
            if row == 0:
                ax.set_title(f"{shape_name}\n{scheme[arch]['name']}", fontsize=9)
            else:
                ax.set_title(f"{scheme[arch]['name']}", fontsize=9)
            
            if col == 0:
                ax.set_ylabel(arch.upper(), fontsize=11, fontweight="bold")
    
    # Legend
    legend_elements = [
        Patch(facecolor=scheme["gru"]["base"], alpha=0.7, label="GRU"),
        Patch(facecolor=scheme["rnn"]["base"], alpha=0.7, label="RNN"),
        Patch(facecolor=scheme["mamba"]["base"], alpha=0.7, label="Mamba"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=3,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.98),
    )
    
    fig.suptitle(
        f"Color Scheme: {scheme_name}\n{scheme['description']}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(out_dir, f"color_demo_{scheme_name}.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def create_all_schemes_comparison(schemes, out_dir):
    """Create a side-by-side comparison of all schemes."""
    n_schemes = len(schemes)
    fig, axes = plt.subplots(n_schemes, 3, figsize=(10, 3 * n_schemes))
    
    archs = ["gru", "rnn", "mamba"]
    
    for row, (scheme_name, scheme) in enumerate(schemes.items()):
        for col, arch in enumerate(archs):
            ax = axes[row, col] if n_schemes > 1 else axes[col]
            plot_single_arch_perturb(ax, scheme, arch, shape="ellipse")
            
            if row == 0:
                ax.set_title(f"{arch.upper()}", fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{scheme_name}\n({scheme['description'][:20]}...)", fontsize=8)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, "color_comparison_all_schemes.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def main():
    out_dir = "/root/backup/kinematics/dev_gru/color_scheme_demos"
    os.makedirs(out_dir, exist_ok=True)
    
    print("Generating color scheme demos...")
    
    # Generate individual scheme demos
    for scheme_name, scheme in COLOR_SCHEMES.items():
        create_scheme_demo(scheme_name, scheme, out_dir)
    
    # Generate comparison
    create_all_schemes_comparison(COLOR_SCHEMES, out_dir)
    
    print(f"\nAll demos saved to: {out_dir}")
    print("\nScheme descriptions:")
    for name, scheme in COLOR_SCHEMES.items():
        print(f"  {name}: {scheme['description']}")


if __name__ == "__main__":
    main()
