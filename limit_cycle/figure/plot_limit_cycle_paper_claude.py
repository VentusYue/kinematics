"""
Publication-quality limit-cycle visualization for RNN/GRU policies.
Alpha-based density: light = single pass, dark = overlapping (limit cycle)
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.collections import LineCollection

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def draw_alpha_traj_2d(ax, XY, color="#1f77b4", alpha=0.03, lw=0.8):
    """Draw 2D trajectory with fixed alpha - overlaps appear darker."""
    for i in range(len(XY) - 1):
        ax.plot([XY[i, 0], XY[i + 1, 0]], [XY[i, 1], XY[i + 1, 1]],
                color=color, alpha=alpha, linewidth=lw,
                solid_capstyle='round', solid_joinstyle='round')


def draw_alpha_traj_3d(ax, XYZ, color="#1f77b4", alpha=0.03, lw=0.8):
    """Draw 3D trajectory with fixed alpha."""
    for i in range(len(XYZ) - 1):
        ax.plot([XYZ[i, 0], XYZ[i + 1, 0]],
                [XYZ[i, 1], XYZ[i + 1, 1]],
                [XYZ[i, 2], XYZ[i + 1, 2]],
                color=color, alpha=alpha, linewidth=lw)


def draw_gradient_traj_2d(ax, XY, cmap="Blues", alpha=0.8, lw=1.0):
    """Draw 2D trajectory with time-gradient color (early=light, late=dark)."""
    if len(XY) < 2:
        return
    points = XY.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    t = np.linspace(0, 1, len(segments))
    lc = LineCollection(segments, cmap=cmap, alpha=alpha, linewidths=lw)
    lc.set_array(t)
    ax.add_collection(lc)
    ax.autoscale()


def create_2d_single(pca_data, evr, color="#2E86AB", alpha=0.025, lw=0.6,
                     figsize=(4.5, 4.0), show_markers=True, pc_pair=(0, 1),
                     n_steps=None, use_gradient=False, cmap="Blues"):
    fig, ax = plt.subplots(figsize=figsize)
    a, b = pc_pair
    
    data = pca_data if n_steps is None else pca_data[-n_steps:]
    XY = data[:, [a, b]]
    
    if use_gradient:
        draw_gradient_traj_2d(ax, XY, cmap=cmap, alpha=alpha, lw=lw)
    else:
        draw_alpha_traj_2d(ax, XY, color=color, alpha=alpha, lw=lw)
    
    if show_markers:
        ax.scatter(XY[0, 0], XY[0, 1], s=40, c='#2ECC71', edgecolors='white',
                   linewidths=1.2, zorder=10, label='Start')
        ax.scatter(XY[-1, 0], XY[-1, 1], s=40, c='#E74C3C', edgecolors='white',
                   linewidths=1.2, zorder=10, label='End')
        ax.legend(loc='upper right', framealpha=0.9, edgecolor='none')
    
    ax.set_xlabel(f'PC{a+1} ({evr[a]:.1%})', fontweight='medium')
    ax.set_ylabel(f'PC{b+1} ({evr[b]:.1%})', fontweight='medium')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5)
    plt.tight_layout()
    return fig


def create_2d_multi(pca_data, evr, color="#2E86AB", alpha=0.025, lw=0.6,
                    figsize=(12, 3.5), show_markers=True, n_steps=None,
                    use_gradient=False, cmap="Blues"):
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    pairs = [(0, 1), (1, 2), (0, 2)]
    titles = ['PC1 vs PC2', 'PC2 vs PC3', 'PC1 vs PC3']
    
    data = pca_data if n_steps is None else pca_data[-n_steps:]
    
    for ax, (a, b), title in zip(axes, pairs, titles):
        XY = data[:, [a, b]]
        
        if use_gradient:
            draw_gradient_traj_2d(ax, XY, cmap=cmap, alpha=alpha, lw=lw)
        else:
            draw_alpha_traj_2d(ax, XY, color=color, alpha=alpha, lw=lw)
        
        if show_markers:
            ax.scatter(XY[0, 0], XY[0, 1], s=35, c='#2ECC71', edgecolors='white', lw=1.0, zorder=10)
            ax.scatter(XY[-1, 0], XY[-1, 1], s=35, c='#E74C3C', edgecolors='white', lw=1.0, zorder=10)
        
        ax.set_xlabel(f'PC{a+1} ({evr[a]:.1%})', fontweight='medium')
        ax.set_ylabel(f'PC{b+1} ({evr[b]:.1%})', fontweight='medium')
        ax.set_title(title, fontweight='medium', pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    return fig


def create_3d_single(pca_data, evr, color="#2E86AB", alpha=0.015, lw=0.5,
                     figsize=(6, 5), show_markers=True, elev=25, azim=45, n_steps=None):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    data = pca_data if n_steps is None else pca_data[-n_steps:]
    XYZ = data[:, :3]
    
    draw_alpha_traj_3d(ax, XYZ, color=color, alpha=alpha, lw=lw)
    
    if show_markers:
        ax.scatter(XYZ[0, 0], XYZ[0, 1], XYZ[0, 2], s=50, c='#2ECC71',
                   edgecolors='white', linewidths=1.2, zorder=10, label='Start')
        ax.scatter(XYZ[-1, 0], XYZ[-1, 1], XYZ[-1, 2], s=50, c='#E74C3C',
                   edgecolors='white', linewidths=1.2, zorder=10, label='End')
        ax.legend(loc='upper right', framealpha=0.9, edgecolor='none')
    
    ax.set_xlabel(f'PC1 ({evr[0]:.1%})', fontweight='medium', labelpad=8)
    ax.set_ylabel(f'PC2 ({evr[1]:.1%})', fontweight='medium', labelpad=8)
    ax.set_zlabel(f'PC3 ({evr[2]:.1%})', fontweight='medium', labelpad=8)
    ax.view_init(elev=elev, azim=azim)
    
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor('gray')
        pane.set_alpha(0.1)
    
    plt.tight_layout()
    return fig


def create_3d_multi(pca_data, evr, color="#2E86AB", alpha=0.015, lw=0.5,
                    figsize=(14, 4.5), show_markers=True, n_steps=None):
    fig = plt.figure(figsize=figsize)
    views = [(25, 45), (25, 135), (60, 45)]
    names = ['View 1', 'View 2', 'Top View']
    
    data = pca_data if n_steps is None else pca_data[-n_steps:]
    XYZ = data[:, :3]
    
    for i, ((elev, azim), name) in enumerate(zip(views, names)):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        draw_alpha_traj_3d(ax, XYZ, color=color, alpha=alpha, lw=lw)
        
        if show_markers:
            ax.scatter(XYZ[0, 0], XYZ[0, 1], XYZ[0, 2], s=40, c='#2ECC71', edgecolors='white', lw=1.0, zorder=10)
            ax.scatter(XYZ[-1, 0], XYZ[-1, 1], XYZ[-1, 2], s=40, c='#E74C3C', edgecolors='white', lw=1.0, zorder=10)
        
        ax.set_xlabel('PC1', fontweight='medium', labelpad=5)
        ax.set_ylabel('PC2', fontweight='medium', labelpad=5)
        ax.set_zlabel('PC3', fontweight='medium', labelpad=5)
        ax.set_title(name, fontweight='medium', pad=10)
        ax.view_init(elev=elev, azim=azim)
        
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor('lightgray')
    
    plt.tight_layout()
    return fig


# NEW: Progressive buildup visualization for limit cycle
def create_buildup_figure(pca_data, evr, color="#2E86AB", figsize=(12, 4),
                          cycle_period=20, n_cycles_list=[1, 5, 20]):
    """Show limit cycle buildup: 1 cycle -> 5 cycles -> 20 cycles"""
    fig, axes = plt.subplots(1, len(n_cycles_list), figsize=figsize)
    
    for ax, n_cyc in zip(axes, n_cycles_list):
        n_steps = n_cyc * cycle_period
        XY = pca_data[-n_steps:, :2]
        
        alpha = 0.15 / n_cyc  # Adjust alpha based on number of cycles
        alpha = max(0.01, min(0.3, alpha))  # Clamp
        
        draw_alpha_traj_2d(ax, XY, color=color, alpha=alpha, lw=0.8)
        
        ax.scatter(XY[0, 0], XY[0, 1], s=35, c='#2ECC71', edgecolors='white', lw=1.0, zorder=10)
        ax.scatter(XY[-1, 0], XY[-1, 1], s=35, c='#E74C3C', edgecolors='white', lw=1.0, zorder=10)
        
        ax.set_xlabel(f'PC1 ({evr[0]:.1%})', fontweight='medium')
        ax.set_ylabel(f'PC2 ({evr[1]:.1%})', fontweight='medium')
        ax.set_title(f'{n_cyc} cycle{"s" if n_cyc > 1 else ""}', fontweight='medium', pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    return fig


def load_npz(path):
    data = np.load(path, allow_pickle=True)
    result = {}
    for key in data.keys():
        arr = data[key]
        result[key] = arr.item() if arr.ndim == 0 else arr
    data.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--prefix", type=str, default="paper_limit_cycle")
    parser.add_argument("--color", type=str, default="#2E86AB")
    parser.add_argument("--alpha_2d", type=float, default=0.025)
    parser.add_argument("--alpha_3d", type=float, default=0.015)
    parser.add_argument("--lw_2d", type=float, default=0.6)
    parser.add_argument("--lw_3d", type=float, default=0.5)
    parser.add_argument("--no_markers", action="store_true")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg", "both"])
    parser.add_argument("--n_steps", type=int, default=None, help="Use only last N steps")
    parser.add_argument("--n_cycles", type=int, default=None, help="Use only last N cycles")
    parser.add_argument("--gradient", action="store_true", help="Use time-gradient coloring")
    parser.add_argument("--cmap", type=str, default="Blues", help="Colormap for gradient")
    args = parser.parse_args()
    
    print(f"Loading {args.npz_path}...")
    data = load_npz(args.npz_path)
    
    if 'pca' in data:
        pca_data = data['pca']
        evr = data.get('pca_explained_variance_ratio', np.array([0.33, 0.33, 0.33]))
    else:
        hidden = data.get('hidden_plot', data.get('hidden'))
        print(f"Computing PCA on hidden (shape: {hidden.shape})...")
        pca = PCA(n_components=3)
        pca_data = pca.fit_transform(hidden)
        evr = pca.explained_variance_ratio_
    
    cycle_period = int(data.get('cycle_period', 20))
    print(f"PCA shape: {pca_data.shape}, EVR: {evr}, Cycle period: {cycle_period}")
    
    # Determine n_steps
    n_steps = args.n_steps
    if args.n_cycles is not None:
        n_steps = args.n_cycles * cycle_period
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    show = not args.no_markers
    fmts = ["png", "pdf"] if args.format == "both" else [args.format]
    
    figs = {}
    
    # Standard figures
    figs['2d_pc12'] = create_2d_single(pca_data, evr, args.color, args.alpha_2d, args.lw_2d,
                                        show_markers=show, n_steps=n_steps,
                                        use_gradient=args.gradient, cmap=args.cmap)
    figs['2d_multi'] = create_2d_multi(pca_data, evr, args.color, args.alpha_2d, args.lw_2d,
                                        show_markers=show, n_steps=n_steps,
                                        use_gradient=args.gradient, cmap=args.cmap)
    figs['3d_single'] = create_3d_single(pca_data, evr, args.color, args.alpha_3d, args.lw_3d,
                                          show_markers=show, n_steps=n_steps)
    figs['3d_multi'] = create_3d_multi(pca_data, evr, args.color, args.alpha_3d, args.lw_3d,
                                        show_markers=show, n_steps=n_steps)
    
    # Buildup figure (shows limit cycle emergence)
    figs['buildup'] = create_buildup_figure(pca_data, evr, args.color, cycle_period=cycle_period,
                                            n_cycles_list=[1, 5, 30])
    
    for name, fig in figs.items():
        for fmt in fmts:
            p = out_dir / f"{args.prefix}_{name}.{fmt}"
            fig.savefig(p, format=fmt, dpi=300, bbox_inches='tight')
            print(f"Saved: {p}")
        plt.close(fig)
    
    print(f"\nDone! Figures in {out_dir}")


if __name__ == "__main__":
    main()
