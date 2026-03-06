import os
import sys
import argparse
import csv
import json
import time
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

# ============================================================================
# Font Configuration - Use Calibri
# ============================================================================
try:
    import matplotlib.font_manager as fm
    # Try to use Calibri, fallback to sans-serif
    calibri_fonts = [f.name for f in fm.fontManager.ttflist if 'calibri' in f.name.lower()]
    if calibri_fonts:
        plt.rcParams['font.family'] = calibri_fonts[0]
    else:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Calibri', 'Arial', 'DejaVu Sans', 'Helvetica']
except Exception:
    plt.rcParams['font.family'] = 'sans-serif'

# ============================================================================
# Color Scheme Configuration (Scheme A style)
# ============================================================================
# Architecture colors (base)
ARCH_COLORS = {
    "gru": "#2E86AB",       # steel blue
    "rnn": "#A23B72",       # dark magenta (primary)
    "rnn_green": "#2E8B57", # sea green (secondary option for RNN)
    "mamba": "#F18F01",     # vivid orange
}

# Default color (fallback)
DEFAULT_CYCLE_COLOR = "#2E86AB"  # steel blue (GRU default)

# Alpha values for baseline and perturbed lines
ALPHA_BASELINE = 0.25
ALPHA_PERTURB = [0.15, 0.12, 0.10, 0.08]  # progressively lighter for variants

def get_perturb_alphas(n_variants: int) -> list[float]:
    """Return alpha values for baseline + n perturbed variants."""
    alphas = [ALPHA_BASELINE]
    for i in range(n_variants):
        alphas.append(ALPHA_PERTURB[min(i, len(ALPHA_PERTURB) - 1)])
    return alphas


def get_cycle_color(args) -> str:
    """
    Determine the cycle color from args.
    Priority: --cycle_color > --arch_color_key > DEFAULT_CYCLE_COLOR
    """
    # Explicit hex color
    cc = str(getattr(args, "cycle_color", "")).strip()
    if cc and cc.startswith("#"):
        return cc
    # Architecture key
    ack = str(getattr(args, "arch_color_key", "")).strip().lower()
    if ack and ack in ARCH_COLORS:
        return ARCH_COLORS[ack]
    # Fallback
    return DEFAULT_CYCLE_COLOR


def get_arch_name(args) -> str:
    """Get architecture name from args for file naming."""
    ack = str(getattr(args, "arch_color_key", "")).strip().lower()
    if ack in ("gru", "rnn", "rnn_green", "mamba"):
        return ack.replace("_green", "")  # rnn_green -> rnn
    # Try to infer from checkpoint path
    ckpt = str(getattr(args, "ckpt_path", "")).lower()
    if "mamba" in ckpt:
        return "mamba"
    if "rnn" in ckpt:
        return "rnn"
    if "gru" in ckpt:
        return "gru"
    return "unknown"


def save_legend_separately(
    out_png: str,
    labels: list[str],
    colors: list[str],
    title: str = "",
    orientation: str = "horizontal",
    fontsize: int = 14,
):
    """
    Save a legend as a separate image file with Calibri font and large text.
    """
    import matplotlib.patches as mpatches
    
    fig_leg = plt.figure(figsize=(len(labels) * 1.5 + 1, 0.8) if orientation == "horizontal" else (3, len(labels) * 0.5 + 0.5))
    handles = [mpatches.Patch(color=c, label=lab) for lab, c in zip(labels, colors)]
    
    ncol = len(labels) if orientation == "horizontal" else 1
    leg = fig_leg.legend(
        handles, labels, 
        loc="center", 
        fontsize=fontsize,  # Larger font
        ncol=ncol, 
        frameon=True,
        handlelength=1.5,
        handleheight=1.2,
        columnspacing=1.0,
    )
    # Try to set Calibri font for legend text
    for text in leg.get_texts():
        text.set_fontname('Calibri')
    if title:
        fig_leg.suptitle(title, fontsize=fontsize + 2, y=0.95)
    fig_leg.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig_leg)


def save_env_frame_highres(out_png: str, rgb_array: np.ndarray, scale: int = 8):
    """
    Save environment frame at high resolution by upscaling.
    
    Args:
        out_png: Output path
        rgb_array: RGB image array (H, W, 3) with values in [0, 255] or [0, 1]
        scale: Upscaling factor (default 8x for crisp pixel art)
    """
    try:
        from PIL import Image
        
        # Ensure uint8
        if rgb_array.dtype != np.uint8:
            if rgb_array.max() <= 1.0:
                rgb_array = (rgb_array * 255).astype(np.uint8)
            else:
                rgb_array = rgb_array.astype(np.uint8)
        
        img = Image.fromarray(rgb_array)
        h, w = img.size
        # Use NEAREST for pixel art (crisp edges), or LANCZOS for smooth
        img_upscaled = img.resize((w * scale, h * scale), Image.NEAREST)
        img_upscaled.save(out_png)
    except ImportError:
        # Fallback to matplotlib if PIL not available
        plt.imsave(out_png, rgb_array)


def get_env_frame_pil(rgb_array: np.ndarray, scale: int = 4):
    """Get PIL Image of env frame at given scale."""
    try:
        from PIL import Image
        if rgb_array.dtype != np.uint8:
            if rgb_array.max() <= 1.0:
                rgb_array = (rgb_array * 255).astype(np.uint8)
            else:
                rgb_array = rgb_array.astype(np.uint8)
        img = Image.fromarray(rgb_array)
        h, w = img.size
        return img.resize((w * scale, h * scale), Image.NEAREST)
    except ImportError:
        return None


def setup_minimal_ticks(ax, Z2: np.ndarray):
    """
    Set up minimal ticks: only 0 and unit distance, ticks pointing inward.
    """
    # Compute data range and unit
    x_range = Z2[:, 0].max() - Z2[:, 0].min()
    y_range = Z2[:, 1].max() - Z2[:, 1].min()
    unit = max(x_range, y_range) / 4  # Approximate unit
    
    # Round unit to nice number
    if unit > 0:
        mag = 10 ** np.floor(np.log10(unit))
        unit = np.round(unit / mag) * mag
    else:
        unit = 1.0
    
    # Set ticks at 0 and unit
    ax.set_xticks([0, unit])
    ax.set_yticks([0, unit])
    
    # Tick labels with larger font
    ax.set_xticklabels(['0', f'{unit:.1g}'], fontsize=11)
    ax.set_yticklabels(['0', f'{unit:.1g}'], fontsize=11)
    
    # Ticks pointing inward
    ax.tick_params(axis='both', direction='in', length=4, width=1, pad=2)
    
    # Position tick labels inside
    ax.xaxis.set_tick_params(pad=-15)
    ax.yaxis.set_tick_params(pad=-20)


def create_combined_perturb_figure(
    env_rgb: np.ndarray,
    Zs_list: list[list[np.ndarray]],  # List of [baseline, perturb1, perturb2, ...] for each seed
    seeds: list[int],
    env_name: str,
    arch_name: str,
    base_color: str,
    out_png: str,
    n_cols: int = 3,
    env_scale: int = 4,
):
    """
    Create a combined figure: env on left, then n_cols perturb plots on right.
    
    Args:
        env_rgb: Environment frame RGB array
        Zs_list: List of trajectory lists for each seed
        seeds: Seed numbers
        env_name: Environment name
        arch_name: Architecture name
        base_color: Color for trajectories
        out_png: Output path
        n_cols: Number of perturb plots to show (default 3)
        env_scale: Upscale factor for env (default 4x)
    """
    n_seeds = min(len(Zs_list), n_cols)
    if n_seeds == 0:
        return
    
    # Figure layout: env + n_cols cycle plots
    fig_width = 2.5 + n_cols * 2.2  # env width + cycle plots
    fig_height = 2.5
    
    fig = plt.figure(figsize=(fig_width, fig_height))
    
    # GridSpec for tight layout
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(1, n_cols + 1, figure=fig, wspace=0.08, 
                  width_ratios=[1.0] + [1.0] * n_cols)
    
    # Env subplot (leftmost)
    ax_env = fig.add_subplot(gs[0, 0])
    env_img = get_env_frame_pil(env_rgb, scale=env_scale)
    if env_img is not None:
        ax_env.imshow(env_img)
    else:
        ax_env.imshow(env_rgb)
    ax_env.axis('off')
    
    # Get perturb alphas
    n_variants = len(Zs_list[0]) - 1 if len(Zs_list) > 0 and len(Zs_list[0]) > 1 else 0
    alphas = get_perturb_alphas(n_variants)
    
    # Cycle plots
    for i in range(n_cols):
        ax = fig.add_subplot(gs[0, i + 1])
        
        if i < len(Zs_list):
            Zs = Zs_list[i]
            all_Z = np.concatenate([z for z in Zs if z.shape[0] > 1], axis=0) if Zs else np.zeros((2, 2))
            
            for j, Z in enumerate(Zs):
                if Z.shape[0] < 2:
                    continue
                alpha = alphas[j] if j < len(alphas) else ALPHA_PERTURB[-1]
                lw = 1.3 if j == 0 else 1.0
                draw_trajectory_overlap(ax, Z[:, :2], color=base_color, lw=lw, alpha=alpha)
            
            # Minimal ticks
            setup_minimal_ticks(ax, all_Z)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=0.2)
        # Remove spines for cleaner look
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
    
    plt.tight_layout(pad=0.3)
    plt.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def save_reproducibility_files(
    out_dir: str,
    env_name: str,
    arch_name: str,
    seeds: list[int],
    Zs_dict: dict,  # {seed: {"baseline": Z, "perturb": [Z1, Z2, ...]}}
    env_rgb: np.ndarray | None,
    config: dict,
):
    """
    Save all files needed to reproduce the cycle plots.
    
    Saves:
    - {env}-{arch}-data.npz: All trajectory data
    - {env}-{arch}-config.json: Configuration
    - {env}-{arch}-env.png: Environment frame (if available)
    """
    data_file = os.path.join(out_dir, f"{env_name}-{arch_name}-data.npz")
    config_file = os.path.join(out_dir, f"{env_name}-{arch_name}-config.json")
    
    # Prepare data for saving
    save_dict = {
        "env_name": env_name,
        "arch_name": arch_name,
        "seeds": np.array(seeds, dtype=np.int64),
    }
    
    for seed, data in Zs_dict.items():
        save_dict[f"seed_{seed}_baseline"] = data.get("baseline", np.zeros((0, 2)))
        for i, Z in enumerate(data.get("perturb", [])):
            save_dict[f"seed_{seed}_perturb_{i}"] = Z
    
    np.savez_compressed(data_file, **save_dict)
    
    # Save config
    config["seeds"] = list(map(int, seeds))
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    
    # Save env frame
    if env_rgb is not None:
        env_file = os.path.join(out_dir, f"{env_name}-{arch_name}-env.png")
        save_env_frame_highres(env_file, env_rgb, scale=4)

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


@dataclass
class HiddenPerturbationPlan:
    """
    A simple, visualization-oriented perturbation plan:
    add small Gaussian noise to GRU hidden state at a few pre-chosen env steps.

    NOTE: This is NOT a rigorous stability test. The main goal is to create
    several nearby-but-not-identical trajectories to better *see* the limit cycle.
    """

    steps: list[int]
    sigma_per_dim: float
    rng_seed: int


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


def build_recurrent_policy(args, obs_shape, num_actions, device):
    """
    Build a recurrent Policy matching training-time configuration.

    Supported recurrent_type: "gru", "rnn", "mamba" (see level_replay/model.py).
    For mamba, extra hyperparams are passed through (and ignored by GRU/RNN).
    """
    recurrent_type = str(getattr(args, "recurrent_type", "gru")).lower()
    base_kwargs = {
        "recurrent": True,
        "hidden_size": int(getattr(args, "hidden_size", 256)),
        "recurrent_type": recurrent_type,
        # Mamba hyperparams (only used when recurrent_type == "mamba")
        "mamba_d_state": int(getattr(args, "mamba_d_state", 4)),
        "mamba_d_conv": int(getattr(args, "mamba_d_conv", 4)),
        "mamba_n_layers": int(getattr(args, "mamba_n_layers", 1)),
        "mamba_dt_min": float(getattr(args, "mamba_dt_min", 1e-3)),
        "mamba_dt_max": float(getattr(args, "mamba_dt_max", 1e-1)),
    }
    actor_critic = Policy(obs_shape, num_actions, arch=args.arch, base_kwargs=base_kwargs)
    actor_critic.to(device)
    return actor_critic


def _as_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _safe_int(x, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def _safe_float(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _obs_to_rgb_uint8(obs: torch.Tensor, *, meta_attach_task_id: bool) -> np.ndarray:
    """
    obs: [1, C, 64, 64] float tensor (usually 0..1)
    If meta_attach_task_id=True, the first channel is seed; RGB is channels 1..3.
    Returns HWC uint8.
    """
    if obs.ndim != 4:
        raise ValueError(f"Unexpected obs shape: {tuple(obs.shape)}")
    # In this script we typically create envs with attach_task_id=False, so obs is 3ch.
    # Be defensive: if obs is actually 4ch, drop the seed channel; otherwise use RGB.
    C = int(obs.shape[1])
    c0 = 1 if (bool(meta_attach_task_id) and C >= 4) else 0
    rgb = obs[0, c0 : c0 + 3].detach().cpu().numpy()  # CHW
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb = (rgb.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)  # HWC
    return rgb


def _write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _parse_int_list_csv(s: str) -> list[int]:
    items = [x.strip() for x in str(s).split(",") if x.strip()]
    out: list[int] = []
    for x in items:
        try:
            out.append(int(x))
        except Exception:
            continue
    return out


def _choose_two_laps(*, loops: int, laps_csv: str, rng_seed: int) -> list[int]:
    """
    Return two distinct lap indices in [1..loops], used to schedule perturbations.
    If laps_csv parses to >=2 ints, use the first two (clamped).
    Otherwise pick randomly (reproducible via rng_seed).
    """
    loops = int(max(2, loops))
    laps = _parse_int_list_csv(laps_csv)
    if len(laps) >= 2:
        a, b = int(laps[0]), int(laps[1])
        a = int(min(max(1, a), loops))
        b = int(min(max(1, b), loops))
        if a == b:
            b = 1 if a != 1 else 2
        return [a, b]
    rng = np.random.default_rng(int(rng_seed))
    picks = rng.choice(np.arange(1, loops + 1, dtype=np.int64), size=2, replace=False)
    return [int(picks[0]), int(picks[1])]


def _build_hidden_perturb_plan_from_period(
    *,
    T_total: int,
    period: int,
    loops: int,
    laps: list[int],
    sigma_per_dim: float,
    rng_seed: int,
) -> HiddenPerturbationPlan | None:
    """
    Use (estimated) period to schedule perturbations at lap boundaries inside
    the last `loops` laps of the rollout.
    """
    T_total = int(T_total)
    period = int(period)
    loops = int(loops)
    if T_total <= 5 or period <= 1 or loops <= 1:
        return None
    seg_len = int(loops * period)
    if seg_len <= 2:
        return None
    start = int(max(0, T_total - seg_len))
    steps: list[int] = []
    for lap in laps:
        lap = int(lap)
        if lap < 1 or lap > loops:
            continue
        step = int(start + (lap - 1) * period)
        if 0 <= step < T_total:
            steps.append(step)
    steps = sorted(list(dict.fromkeys(steps)))
    if len(steps) == 0:
        return None
    return HiddenPerturbationPlan(steps=steps, sigma_per_dim=float(sigma_per_dim), rng_seed=int(rng_seed))


def _run_id_default(*, ckpt_path: str) -> str:
    # Try to pull the step number from "...model_step_123.tar"
    base = os.path.basename(str(ckpt_path))
    step = "unknown"
    for token in base.split("_"):
        if token.startswith("step"):
            step = token
            break
        if token.isdigit():
            step = f"step{token}"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return f"{ts}_{step}"


def detect_nan_inf(X: np.ndarray) -> bool:
    return bool(np.any(~np.isfinite(X)))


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


def compute_cycle_metrics(
    *,
    X_full: np.ndarray,
    T_total: int,
    tail_frac: float,
    score_tail_steps: int,
    min_period: int,
    max_period: int,
    close_factor: float,
    fft_on_pca: bool = True,
) -> dict:
    """
    Lightweight metrics used for sorting / debugging (kept intentionally simple).
    """
    T = int(X_full.shape[0])
    tail_steps = int(max(10, round(float(T_total) * float(tail_frac))))
    tail_steps = int(min(tail_steps, T))
    X_tail = X_full[-tail_steps:] if tail_steps > 0 else X_full

    det = detect_limit_cycle(
        X_full,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        tail_steps=int(min(int(score_tail_steps), max(10, T - 1))),
    )

    step_scale = float(det.step_scale) if np.isfinite(det.step_scale) and det.step_scale > 0 else 1.0
    closure_error = float(np.linalg.norm(X_tail[0] - X_tail[-1])) / max(1e-8, step_scale) if X_tail.shape[0] >= 2 else float("inf")

    # Tail drift: split tail into two halves and compare means.
    if X_tail.shape[0] >= 4:
        mid = X_tail.shape[0] // 2
        mu1 = X_tail[:mid].mean(axis=0)
        mu2 = X_tail[mid:].mean(axis=0)
        tail_drift = float(np.linalg.norm(mu1 - mu2)) / max(1e-8, step_scale)
    else:
        tail_drift = float("inf")

    dominant_freq_ratio = float("nan")
    if fft_on_pca and X_tail.shape[0] >= 16:
        # FFT on per-task PCA1 of the tail: simple "single-frequency-ness" proxy.
        Z1 = PCA(n_components=1).fit_transform(X_tail).reshape(-1)
        y = Z1 - float(Z1.mean())
        spec = np.abs(np.fft.rfft(y)) ** 2
        if spec.shape[0] >= 3:
            spec[0] = 0.0  # drop DC
            total = float(spec.sum())
            peak = float(spec.max())
            if total > 0:
                dominant_freq_ratio = peak / total

    return {
        "cycle_score": float(det.score),
        "cycle_is_cycle": bool(det.is_cycle),
        "period": (-1 if det.period is None else int(det.period)),
        "step_scale": float(step_scale),
        "closure_error": float(closure_error),
        "tail_drift": float(tail_drift),
        "dominant_freq_ratio": float(dominant_freq_ratio),
        "tail_steps": int(tail_steps),
        "T_collected": int(T),
    }


def _select_task_seeds(args) -> list[int]:
    if getattr(args, "task_seeds", None):
        items = [s.strip() for s in str(args.task_seeds).split(",") if s.strip()]
        return [int(x) for x in items]

    seeds_all = np.arange(int(args.seed_start), int(args.seed_end), dtype=np.int64)
    if seeds_all.size == 0:
        raise ValueError("Empty seed range: require seed_end > seed_start.")
    k = int(min(int(args.max_tasks_to_try), int(seeds_all.size)))
    if str(args.seed_mode) == "sequential":
        return list(map(int, seeds_all[:k].tolist()))
    rng = np.random.default_rng(int(args.seed_rng_seed))
    return list(map(int, rng.choice(seeds_all, size=k, replace=False).tolist()))


def rollout_collect_fixed_task_trace(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    meta_attach_task_id: bool,
    task_seed: int,
    T_total: int,
    deterministic: bool,
):
    """
    Mode A in LIMIT_CYCLE_STUDY.md: fixed single task (level_seed), collect a long trace.
    Episode done triggers env reset, but **hidden does not reset** (RL^2 masks semantics).
    """
    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    class _Args:
        pass

    args = _Args()
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    # Recurrent core (GRU/RNN/Mamba). Default stays GRU for old checkpoints.
    args.recurrent_type = str(saved_args.get("recurrent_type", "gru"))
    # Mamba hyperparams (only used if recurrent_type == "mamba")
    args.mamba_d_state = int(saved_args.get("mamba_d_state", 4))
    args.mamba_d_conv = int(saved_args.get("mamba_d_conv", 4))
    args.mamba_n_layers = int(saved_args.get("mamba_n_layers", 1))
    args.mamba_dt_min = float(saved_args.get("mamba_dt_min", 1e-3))
    args.mamba_dt_max = float(saved_args.get("mamba_dt_max", 1e-1))
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.distribution_mode = str(saved_args.get("distribution_mode", "easy"))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))
    args.reward_mode = str(saved_args.get("reward_mode", "env"))
    args.reward_step_penalty = float(saved_args.get("reward_step_penalty", 0.01))
    args.reward_success_speed_bonus = float(saved_args.get("reward_success_speed_bonus", 0.0))
    args.reward_success_speed_max_steps = int(saved_args.get("reward_success_speed_max_steps", 500))
    args.reward_success_threshold = float(saved_args.get("reward_success_threshold", 0.0))

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[task_seed],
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

    # The checkpoint may have been trained with or without the extra "task id" channel.
    # To keep the pipeline robust, try the requested setting and fallback if shapes mismatch.
    def _try_build_and_load(meta_flag: bool) -> Policy:
        obs_shape_local = (
            (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2]) if bool(meta_flag) else base_obs_shape
        )
        ac = build_recurrent_policy(args, obs_shape_local, num_actions, device)
        ac.load_state_dict(checkpoint["model_state_dict"])
        ac.eval()
        return ac

    meta_attach_task_id_used = bool(meta_attach_task_id)
    try:
        actor_critic = _try_build_and_load(meta_attach_task_id_used)
    except RuntimeError:
        actor_critic = _try_build_and_load(not meta_attach_task_id_used)
        meta_attach_task_id_used = not meta_attach_task_id_used

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    # Save the representative frame at reset.
    rgb0 = _obs_to_rgb_uint8(obs, meta_attach_task_id=bool(meta_attach_task_id_used))

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)  # task boundary at first step only

    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        if not bool(meta_attach_task_id_used):
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)

    H = np.zeros((int(T_total), actor_critic.recurrent_hidden_state_size), dtype=np.float32)
    actions = np.zeros((int(T_total),), dtype=np.int64)
    rewards = np.zeros((int(T_total),), dtype=np.float32)
    dones = np.zeros((int(T_total),), dtype=np.int8)
    episode_id = np.zeros((int(T_total),), dtype=np.int64)
    trial_boundaries: list[int] = []

    cur_ep = 0
    for t in range(int(T_total)):
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(task_seed))
            _, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=bool(deterministic))

        obs, reward, done, infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]

        H[t] = _as_numpy(rnn_h[0]).astype(np.float32, copy=False)
        actions[t] = int(action.item()) if hasattr(action, "item") else int(action[0])
        rewards[t] = float(reward[0]) if hasattr(reward, "__len__") else float(reward)
        d = bool(done[0]) if hasattr(done, "__len__") else bool(done)
        dones[t] = 1 if d else 0
        episode_id[t] = int(cur_ep)

        masks = torch.ones(1, 1, device=device)  # keep hidden across trials/episodes

        if d:
            trial_boundaries.append(int(t + 1))
            cur_ep += 1
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]

    envs.close()

    return {
        "hidden": H,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "episode_id": episode_id,
        "trial_boundaries": np.array(trial_boundaries, dtype=np.int64),
        "level_seed": int(task_seed),
        "env_frame_rgb": rgb0,
        "ckpt_args": saved_args,
        "meta_attach_task_id_used": bool(meta_attach_task_id_used),
    }


def _ckpt_args_to_env_kwargs(saved_args: dict) -> dict:
    """
    Extract the subset of ckpt args needed to reconstruct env dynamics consistently.
    Keep intentionally minimal (avoid adding complexity).
    """
    return {
        "no_ret_normalization": bool(saved_args.get("no_ret_normalization", False)),
        "distribution_mode": str(saved_args.get("distribution_mode", "easy")),
        "paint_vel_info": bool(saved_args.get("paint_vel_info", False)),
        "use_sequential_levels": bool(saved_args.get("use_sequential_levels", False)),
        "reward_mode": str(saved_args.get("reward_mode", "env")),
        "reward_step_penalty": float(saved_args.get("reward_step_penalty", 0.01)),
        "reward_success_speed_bonus": float(saved_args.get("reward_success_speed_bonus", 0.0)),
        "reward_success_speed_max_steps": int(saved_args.get("reward_success_speed_max_steps", 500)),
        "reward_success_threshold": float(saved_args.get("reward_success_threshold", 0.0)),
    }


def _ckpt_args_to_policy_args(saved_args: dict):
    class _Args:
        pass

    a = _Args()
    a.hidden_size = int(saved_args.get("hidden_size", 256))
    a.arch = str(saved_args.get("arch", "impala"))
    a.recurrent_type = str(saved_args.get("recurrent_type", "gru"))
    # Mamba hyperparams (only used if recurrent_type == "mamba")
    a.mamba_d_state = int(saved_args.get("mamba_d_state", 4))
    a.mamba_d_conv = int(saved_args.get("mamba_d_conv", 4))
    a.mamba_n_layers = int(saved_args.get("mamba_n_layers", 1))
    a.mamba_dt_min = float(saved_args.get("mamba_dt_min", 1e-3))
    a.mamba_dt_max = float(saved_args.get("mamba_dt_max", 1e-1))
    return a


def _collect_trace_fixed_task_with_model(
    *,
    actor_critic: Policy,
    env_name: str,
    device: torch.device,
    env_kwargs: dict,
    meta_attach_task_id_used: bool,
    task_seed: int,
    T_total: int,
    deterministic: bool,
    hidden_perturb: HiddenPerturbationPlan | None = None,
):
    """
    Same semantics as rollout_collect_fixed_task_trace, but reuses a pre-loaded model.
    This is much faster for batch runs.
    """
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[task_seed],
        device=device,
        num_levels=1,
        start_level=int(task_seed),
        attach_task_id=False,
        **env_kwargs,
    )

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    rgb0 = _obs_to_rgb_uint8(obs, meta_attach_task_id=bool(meta_attach_task_id_used))

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)  # task boundary at first step only

    def attach_task_channel(obs3: torch.Tensor, seed: int) -> torch.Tensor:
        if not bool(meta_attach_task_id_used):
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed))
        return torch.cat([expand, obs3], dim=1)

    H = np.zeros((int(T_total), actor_critic.recurrent_hidden_state_size), dtype=np.float32)
    actions = np.zeros((int(T_total),), dtype=np.int64)
    rewards = np.zeros((int(T_total),), dtype=np.float32)
    dones = np.zeros((int(T_total),), dtype=np.int8)
    episode_id = np.zeros((int(T_total),), dtype=np.int64)
    trial_boundaries: list[int] = []

    cur_ep = 0
    # Perturbation RNG (optional)
    perturb_rng = None
    perturb_steps = set()
    sigma = 0.0
    if hidden_perturb is not None:
        perturb_rng = torch.Generator(device=device)
        perturb_rng.manual_seed(int(hidden_perturb.rng_seed))
        perturb_steps = set(int(s) for s in hidden_perturb.steps)
        sigma = float(hidden_perturb.sigma_per_dim)

    with torch.inference_mode():
        for t in range(int(T_total)):
            # Optional: perturb hidden state BEFORE choosing action, to induce nearby trajectories.
            if perturb_rng is not None and (int(t) in perturb_steps) and np.isfinite(sigma) and sigma > 0:
                # NOTE: Some older torch versions do not support `generator=` for randn_like.
                # Use torch.randn(shape, generator=...) for broad compatibility.
                noise = torch.randn(
                    rnn_h.shape,
                    device=rnn_h.device,
                    dtype=rnn_h.dtype,
                    generator=perturb_rng,
                ) * float(sigma)
                rnn_h = rnn_h + noise

            obs_in = attach_task_channel(obs, int(task_seed))
            _, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=bool(deterministic))

            obs, reward, done, infos = envs.step(action)
            if isinstance(obs, tuple):
                obs = obs[0]

            H[t] = _as_numpy(rnn_h[0]).astype(np.float32, copy=False)
            actions[t] = int(action.item()) if hasattr(action, "item") else int(action[0])
            rewards[t] = float(reward[0]) if hasattr(reward, "__len__") else float(reward)
            d = bool(done[0]) if hasattr(done, "__len__") else bool(done)
            dones[t] = 1 if d else 0
            episode_id[t] = int(cur_ep)

            masks = torch.ones(1, 1, device=device)  # keep hidden across trials/episodes

            if d:
                trial_boundaries.append(int(t + 1))
                cur_ep += 1
                obs = envs.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]

    envs.close()
    return {
        "hidden": H,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "episode_id": episode_id,
        "trial_boundaries": np.array(trial_boundaries, dtype=np.int64),
        "level_seed": int(task_seed),
        "env_frame_rgb": rgb0,
        "meta_attach_task_id_used": bool(meta_attach_task_id_used),
        "hidden_perturb": (
            None
            if hidden_perturb is None
            else {"steps": list(map(int, hidden_perturb.steps)), "sigma_per_dim": float(hidden_perturb.sigma_per_dim), "rng_seed": int(hidden_perturb.rng_seed)}
        ),
    }


def _plot_task_cycle(
    *,
    out_png: str,
    Z_tail_2d: np.ndarray,
    evr2: tuple[float, float],
    title: str = "",
    color: str = "",
    show_title: bool = False,
    show_axis_labels: bool = False,
    show_legend: bool = False,
):
    if not color:
        color = DEFAULT_CYCLE_COLOR
    fig, ax = plt.subplots(figsize=(7, 6))
    draw_trajectory_overlap(ax, Z_tail_2d, color=color, lw=1.0, alpha=ALPHA_BASELINE)
    ax.scatter(Z_tail_2d[0, 0], Z_tail_2d[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3, label="start")
    ax.scatter(Z_tail_2d[-1, 0], Z_tail_2d[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3, label="end")
    if show_axis_labels:
        ax.set_xlabel(f"PC1 ({evr2[0]:.3f})")
        ax.set_ylabel(f"PC2 ({evr2[1]:.3f})")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(loc="upper right", fontsize=8)
    if show_title and title:
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def _plot_task_cycle_multi(
    *,
    out_png: str,
    Zs: list[np.ndarray],
    labels: list[str],
    title: str = "",
    evr2: tuple[float, float],
    colors: list,
    alphas: list[float] | None = None,
    show_title: bool = False,
    show_axis_labels: bool = False,
    show_legend: bool = False,
):
    """
    Plot several 2D trajectories in the SAME PCA space (for one seed).
    This is used to visualize the limit cycle more clearly by creating several
    nearby-but-not-identical lines (via hidden perturbations).
    
    alphas: if provided, use these alpha values per trajectory (baseline first, then perturbs).
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    # Default alphas if not provided
    if alphas is None:
        alphas = get_perturb_alphas(len(Zs) - 1)
    
    for i, (Z, lab, c) in enumerate(zip(Zs, labels, colors)):
        if Z.shape[0] < 2:
            continue
        alpha = alphas[i] if i < len(alphas) else ALPHA_PERTURB[-1]
        lw = 1.3 if i == 0 else 1.0  # baseline slightly thicker
        draw_trajectory_overlap(ax, Z[:, :2], color=c, lw=lw, alpha=alpha)
        # Mark starts for each trajectory with small dot.
        ax.scatter(Z[0, 0], Z[0, 1], s=12, c=[c], edgecolors="k", linewidths=0.25, zorder=3)
    if show_axis_labels:
        ax.set_xlabel(f"PC1 ({evr2[0]:.3f})")
        ax.set_ylabel(f"PC2 ({evr2[1]:.3f})")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.grid(True, alpha=0.3)
    if show_title and title:
        ax.set_title(title)
    if show_legend and len(labels) > 0:
        ax.legend(labels, loc="best", fontsize=7)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def _project_with_saved_pooled_basis(
    *,
    H: np.ndarray,
    center_mean: np.ndarray,
    pca_mean: np.ndarray,
    comps: np.ndarray,
) -> np.ndarray:
    """
    Match _make_overlays projection:
      X = (H - center_mean)
      Z = (X - pca_mean) @ comps.T
    """
    X = (H.astype(np.float32, copy=False) - center_mean.astype(np.float32, copy=False)).astype(np.float32, copy=False)
    Z = (X - pca_mean.astype(np.float32, copy=False)) @ comps.astype(np.float32, copy=False).T
    return Z[:, :2].astype(np.float32, copy=False)


def _load_tail_hidden_for_all_tasks(run_dir: str) -> list[dict]:
    tasks_dir = os.path.join(str(run_dir), "tasks")
    out: list[dict] = []
    if not os.path.isdir(tasks_dir):
        return out
    for name in sorted(os.listdir(tasks_dir)):
        if not name.startswith("seed_"):
            continue
        seed = _safe_int(name.replace("seed_", ""), default=-1)
        if seed < 0:
            continue
        task_dir = os.path.join(tasks_dir, name)
        tail_npz = os.path.join(task_dir, "trace_tail.npz")
        metrics_json = os.path.join(task_dir, "metrics.json")
        if not os.path.exists(tail_npz):
            continue
        data = np.load(tail_npz, allow_pickle=False)
        H_tail = data["hidden_tail"].astype(np.float32, copy=False)
        metrics = {}
        status = "ok"
        if os.path.exists(metrics_json):
            try:
                with open(metrics_json, "r", encoding="utf-8") as f:
                    mj = json.load(f)
                status = str(mj.get("status", "ok"))
                metrics = {k: mj.get(k) for k in mj.keys() if k not in ("status", "reason")}
            except Exception:
                pass
        out.append({"seed": int(seed), "task_dir": task_dir, "H_tail": H_tail, "metrics": metrics, "status": status})
    return out


def _pick_top_seeds_from_run_dir(*, run_dir: str, k: int, mode: str, close_factor: float) -> list[int]:
    """
    Reuse the same selection philosophy as overlays:
    - mode='pretty' or 'cycle_score'
    - sort by metrics loaded from run_dir/tasks/*/metrics.json + trace_tail
    """
    metas = _load_tail_hidden_for_all_tasks(run_dir)
    if len(metas) == 0:
        return []

    # Fill missing metrics in a robust way (older runs might not have all fields).
    for m in metas:
        if "cycle_score" not in m.get("metrics", {}):
            try:
                m["metrics"]["cycle_score"] = float(m.get("metrics", {}).get("cycle_score", float("inf")))
            except Exception:
                m["metrics"]["cycle_score"] = float("inf")
        if "period" not in m.get("metrics", {}):
            try:
                m["metrics"]["period"] = int(m.get("metrics", {}).get("period", -1))
            except Exception:
                m["metrics"]["period"] = -1
        if "tail_steps" not in m.get("metrics", {}):
            try:
                m["metrics"]["tail_steps"] = int(m["H_tail"].shape[0])
            except Exception:
                m["metrics"]["tail_steps"] = 0

        # This matches the 'pretty' selection used in overlays.
        m["visual_task"] = _visual_stats_from_hidden_tail_task_pca(m["H_tail"])

    picked, _ = _pick_topk(metas, k=int(k), close_factor=float(close_factor), mode=str(mode))
    return [int(m["seed"]) for m in picked]


def _run_hidden_perturb_visuals_from_run_dir(args) -> str:
    """
    Step2 (new):
    - read an existing run_dir (from --run_pipeline)
    - pick top-k seeds
    - for each seed, re-run rollout with 2 perturbations (by lap index) to produce
      multiple nearby trajectories for clearer limit-cycle visualization
    - save per-seed plots + a top-k overlay (in the SAME pooled PCA basis as step1)
    """
    run_dir = str(args.perturb_from_run_dir)
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.json in run_dir: {run_dir}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    env_name = str(cfg.get("env_name", "unknown"))
    ckpt_path = str(cfg.get("ckpt_path", ""))
    if not ckpt_path:
        raise ValueError("config.json missing ckpt_path; cannot rerun perturb step.")

    device = torch.device(str(getattr(args, "device", "")) or str(cfg.get("device", "cpu")))
    deterministic = bool(int(getattr(args, "deterministic", 1)) != 0) if hasattr(args, "deterministic") else bool(cfg.get("deterministic", True))
    T_total = int(getattr(args, "T_total", 0) or cfg.get("T_total", 1000))
    close_factor = float(getattr(args, "close_factor", 0.0) or cfg.get("close_factor", 0.75))

    overlay_center = str(cfg.get("overlay_center", "per_task"))
    overlay_topk_mode = str(getattr(args, "perturb_pick_mode", "")) or str(cfg.get("overlay_topk_mode", "pretty"))

    k = int(getattr(args, "perturb_top_k", 5))
    seeds = _pick_top_seeds_from_run_dir(run_dir=run_dir, k=k, mode=overlay_topk_mode, close_factor=close_factor)
    if len(seeds) == 0:
        raise RuntimeError(f"No seeds found in run_dir/tasks for perturb step: {run_dir}")
    seeds = seeds[: min(len(seeds), k)]

    # Load baseline tails for selected seeds (for per-task PCA and centering).
    all_metas = _load_tail_hidden_for_all_tasks(run_dir)
    seed_to_meta = {int(m["seed"]): m for m in all_metas}

    # Load pooled PCA basis from step1 overlays.
    overlays_dir = os.path.join(run_dir, "overlays")
    basis_npz = os.path.join(overlays_dir, "pooled_pca_basis.npz")
    if not os.path.exists(basis_npz):
        raise FileNotFoundError(f"Missing pooled PCA basis: {basis_npz}. Run step1 overlays first.")
    basis = np.load(basis_npz, allow_pickle=False)
    comps = basis["components"].astype(np.float32, copy=False)
    mean_ = basis["mean"].astype(np.float32, copy=False)
    evr_pool = basis["explained_variance_ratio"].astype(np.float32, copy=False)

    # Compute global mean if needed (must match step1 overlay_center='global').
    global_mean = None
    if overlay_center == "global":
        pooled = np.concatenate([m["H_tail"] for m in all_metas], axis=0) if len(all_metas) > 0 else None
        if pooled is not None and pooled.size > 0:
            global_mean = pooled.mean(axis=0).astype(np.float32, copy=False)
        else:
            global_mean = None

    # Pre-load model (same as step1).
    ckpt = torch.load(ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    env_kwargs = _ckpt_args_to_env_kwargs(saved_args)
    policy_args = _ckpt_args_to_policy_args(saved_args)

    # Probe shapes.
    probe_env, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[int(seeds[0])],
        device=device,
        num_levels=1,
        start_level=int(seeds[0]),
        attach_task_id=False,
        **env_kwargs,
    )
    num_actions = probe_env.action_space.n
    base_obs_shape = probe_env.observation_space.shape
    probe_env.close()

    def _try_build_and_load(meta_flag: bool) -> Policy:
        obs_shape_local = (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2]) if bool(meta_flag) else base_obs_shape
        ac = build_recurrent_policy(policy_args, obs_shape_local, num_actions, device)
        ac.load_state_dict(ckpt["model_state_dict"])
        ac.eval()
        return ac

    meta_attach_task_id_used = bool(cfg.get("meta_attach_task_id_used", cfg.get("meta_attach_task_id", True)))
    try:
        actor_critic = _try_build_and_load(meta_attach_task_id_used)
    except RuntimeError:
        actor_critic = _try_build_and_load(not meta_attach_task_id_used)
        meta_attach_task_id_used = not meta_attach_task_id_used

    # Output dirs for perturb step
    perturb_dir = _ensure_dir(os.path.join(run_dir, "perturb"))
    perturb_tasks_dir = _ensure_dir(os.path.join(perturb_dir, "tasks"))

    # Perturb scheduling
    loops = int(getattr(args, "perturb_loops", 10))
    laps = _choose_two_laps(loops=loops, laps_csv=str(getattr(args, "perturb_laps", "3,8")), rng_seed=int(getattr(args, "perturb_rng_seed", 0)))
    n_variants = int(getattr(args, "perturb_n_variants", 3))
    n_variants = int(max(1, n_variants))

    # Collect perturb variants for each seed
    overlay_items: list[dict] = []  # each item: {seed, Z2, variant_label}
    all_Zs_task: list[list[np.ndarray]] = []  # For combined figure
    Zs_repro_dict: dict = {}  # For reproducibility files
    first_env_rgb: np.ndarray | None = None  # First seed's env frame for combined figure
    
    for si, seed in enumerate(seeds):
        base_meta = seed_to_meta.get(int(seed))
        if base_meta is None:
            continue
        H_base_tail = base_meta["H_tail"]
        period = _safe_int(base_meta.get("metrics", {}).get("period", -1), default=-1)
        step_scale = _safe_float(base_meta.get("metrics", {}).get("step_scale", 0.0), default=0.0)
        hid_dim = int(H_base_tail.shape[1]) if H_base_tail.ndim == 2 else int(actor_critic.recurrent_hidden_state_size)

        # We'll (re)compute period/step_scale from the baseline rerun below if missing/invalid.
        plan = None

        seed_dir = _ensure_dir(os.path.join(perturb_tasks_dir, f"seed_{int(seed)}"))
        # Always save env frame (from baseline rerun without perturb)
        trace_base = _collect_trace_fixed_task_with_model(
            actor_critic=actor_critic,
            env_name=env_name,
            device=device,
            env_kwargs=env_kwargs,
            meta_attach_task_id_used=bool(meta_attach_task_id_used),
            task_seed=int(seed),
            T_total=int(T_total),
            deterministic=bool(deterministic),
            hidden_perturb=None,
        )
        # Save env frame with proper naming and high resolution (8x upscale): {env}-{arch}-seed{seed}-env.png
        arch_name = get_arch_name(args)
        env_filename = f"{env_name}-{arch_name}-seed{int(seed)}-env.png"
        save_env_frame_highres(os.path.join(seed_dir, env_filename), trace_base["env_frame_rgb"], scale=8)

        # Fit per-task PCA on baseline tail (for per-seed multi-line plot).
        # Use tail length from step1, so the comparison focuses on the converged part.
        tail_steps = int(H_base_tail.shape[0])
        H_base = trace_base["hidden"]
        H_base_tail_rerun = H_base[-tail_steps:] if H_base.shape[0] >= tail_steps else H_base

        # If step1 metrics are missing/invalid, recompute quick period/scale from baseline rerun.
        if int(period) <= 1 or (not np.isfinite(float(step_scale))) or float(step_scale) <= 0:
            det0 = detect_limit_cycle(
                H_base,
                min_period=int(cfg.get("min_period", 5)),
                max_period=int(cfg.get("max_period", 400)),
                close_factor=float(close_factor),
                tail_steps=int(min(int(cfg.get("score_tail_steps", 300)), max(10, H_base.shape[0] - 1))),
            )
            if int(period) <= 1 and det0.period is not None:
                period = int(det0.period)
            if (not np.isfinite(float(step_scale))) or float(step_scale) <= 0:
                step_scale = float(det0.step_scale) if np.isfinite(det0.step_scale) and det0.step_scale > 0 else 1.0

        # Choose sigma per dimension from step_scale for "not too far" perturbation.
        # step_scale is per-step L2; convert to per-dim std by dividing sqrt(dim).
        sigma_per_dim = float(getattr(args, "perturb_sigma_mult", 2.0)) * float(step_scale) / float(max(1.0, np.sqrt(float(hid_dim))))

        # Build plan (None if period still invalid).
        plan = _build_hidden_perturb_plan_from_period(
            T_total=int(T_total),
            period=int(period),
            loops=int(loops),
            laps=list(laps),
            sigma_per_dim=float(sigma_per_dim),
            rng_seed=int(getattr(args, "perturb_rng_seed", 0)),
        )
        pca_task = PCA(n_components=2)
        Z_base_task = pca_task.fit_transform(H_base_tail_rerun).astype(np.float32, copy=False)
        evr_task = pca_task.explained_variance_ratio_

        # Use configured cycle color (same for baseline and perturb, different alpha)
        base_color = get_cycle_color(args)
        perturb_alphas = get_perturb_alphas(n_variants)

        Zs_task = [Z_base_task]
        labels = ["baseline"]
        colors = [base_color]

        # Also compute pooled-basis Z for baseline variant (for top-k overlay).
        if overlay_center == "per_task":
            center_mean = H_base_tail.mean(axis=0).astype(np.float32, copy=False)
        elif overlay_center == "global" and global_mean is not None:
            center_mean = global_mean
        else:
            center_mean = np.zeros((H_base_tail.shape[1],), dtype=np.float32)
        Z_base_pooled = _project_with_saved_pooled_basis(H=H_base_tail_rerun, center_mean=center_mean, pca_mean=mean_, comps=comps)
        overlay_items.append({"seed": int(seed), "variant": "baseline", "Z2": Z_base_pooled})

        # Perturbed variants
        for vi in range(n_variants):
            # per-variant RNG seed: stable across runs, different across seeds and variants
            plan_vi = None
            if plan is not None:
                plan_vi = HiddenPerturbationPlan(
                    steps=list(plan.steps),
                    sigma_per_dim=float(plan.sigma_per_dim),
                    rng_seed=int(plan.rng_seed + 1000 * int(seed) + 17 * int(vi)),
                )
            trace_p = _collect_trace_fixed_task_with_model(
                actor_critic=actor_critic,
                env_name=env_name,
                device=device,
                env_kwargs=env_kwargs,
                meta_attach_task_id_used=bool(meta_attach_task_id_used),
                task_seed=int(seed),
                T_total=int(T_total),
                deterministic=bool(deterministic),
                hidden_perturb=plan_vi,
            )
            H_p = trace_p["hidden"]
            H_p_tail = H_p[-tail_steps:] if H_p.shape[0] >= tail_steps else H_p
            Z_p_task = pca_task.transform(H_p_tail).astype(np.float32, copy=False)
            Zs_task.append(Z_p_task)
            labels.append(f"perturb#{vi+1}")
            colors.append(base_color)  # Same base color, alpha handled in draw function

            Z_p_pooled = _project_with_saved_pooled_basis(H=H_p_tail, center_mean=center_mean, pca_mean=mean_, comps=comps)
            overlay_items.append({"seed": int(seed), "variant": f"perturb#{vi+1}", "Z2": Z_p_pooled})

        # Save per-seed multi-line plot with proper naming: {env}-{arch}-seed{seed}-cycle-perturb.png
        arch_name = get_arch_name(args)
        plot_filename = f"{env_name}-{arch_name}-seed{int(seed)}-cycle-perturb.png"
        _plot_task_cycle_multi(
            out_png=os.path.join(seed_dir, plot_filename),
            Zs=Zs_task,
            labels=labels,
            title="",  # No title
            evr2=(float(evr_task[0]), float(evr_task[1])),
            colors=colors,
            alphas=perturb_alphas,
            show_title=False,
            show_axis_labels=False,
            show_legend=False,
        )
        _write_json(
            os.path.join(seed_dir, "perturb_plan.json"),
            {
                "seed": int(seed),
                "period": int(period),
                "loops": int(loops),
                "laps": list(map(int, laps)),
                "sigma_per_dim": float(sigma_per_dim),
                "T_total": int(T_total),
                "tail_steps_used": int(tail_steps),
                "plan_steps": ([] if plan is None else list(map(int, plan.steps))),
                "n_variants": int(n_variants),
                "deterministic": bool(deterministic),
            },
        )
        
        # Store data for combined figure and reproducibility
        if si == 0:
            first_env_rgb = trace_base["env_frame_rgb"]
        all_Zs_task.append(Zs_task)
        Zs_repro_dict[int(seed)] = {
            "baseline": Z_base_task,
            "perturb": Zs_task[1:],  # exclude baseline
        }

    # ========================================================================
    # Create combined figure: env (left) + 3 perturb plots (right)
    # ========================================================================
    arch_name = get_arch_name(args)
    base_color = get_cycle_color(args)
    
    if len(all_Zs_task) > 0 and first_env_rgb is not None:
        combined_filename = f"{env_name}-{arch_name}-combined.png"
        create_combined_perturb_figure(
            env_rgb=first_env_rgb,
            Zs_list=all_Zs_task[:3],  # Use first 3 seeds for combined figure
            seeds=seeds[:3],
            env_name=env_name,
            arch_name=arch_name,
            base_color=base_color,
            out_png=os.path.join(perturb_dir, combined_filename),
            n_cols=min(3, len(all_Zs_task)),
            env_scale=4,
        )

    # ========================================================================
    # Save reproducibility files
    # ========================================================================
    repro_config = {
        "env_name": env_name,
        "arch_name": arch_name,
        "base_color": base_color,
        "ckpt_path": ckpt_path,
        "T_total": int(T_total),
        "loops": int(loops),
        "laps": list(map(int, laps)),
        "n_variants": int(n_variants),
        "sigma_mult": float(getattr(args, "perturb_sigma_mult", 2.0)),
    }
    save_reproducibility_files(
        out_dir=perturb_dir,
        env_name=env_name,
        arch_name=arch_name,
        seeds=seeds,
        Zs_dict=Zs_repro_dict,
        env_rgb=first_env_rgb if len(seeds) > 0 else None,
        config=repro_config,
    )

    # ========================================================================
    # Top-K overlay plot in pooled PCA space
    # ========================================================================
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")
    seed_to_color = {int(s): cmap(i % 20) for i, s in enumerate(seeds)}
    for item in overlay_items:
        seed = int(item["seed"])
        color = seed_to_color.get(seed, cmap(seed % 20))
        alpha = 0.22 if str(item["variant"]) == "baseline" else 0.14
        lw = 1.3 if str(item["variant"]) == "baseline" else 1.0
        draw_trajectory_overlap(ax, item["Z2"], color=color, lw=lw, alpha=float(alpha))
    # No axis labels, no title, no legend on main plot
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    # Save with proper naming: {env}-{arch}-overlay-perturb.png
    overlay_filename = f"{env_name}-{arch_name}-overlay-perturb.png"
    plt.savefig(os.path.join(perturb_dir, overlay_filename), dpi=300)
    plt.close(fig)
    
    # Save legend separately (one per experiment) - larger font
    legend_labels = [f"seed {int(s)}" for s in seeds]
    legend_colors = [seed_to_color.get(int(s), cmap(int(s) % 20)) for s in seeds]
    legend_filename = f"{env_name}-{arch_name}-legend.png"
    save_legend_separately(
        out_png=os.path.join(perturb_dir, legend_filename),
        labels=legend_labels,
        colors=legend_colors,
        title="",
        orientation="horizontal",
    )

    # Also save a tiny config for step2 outputs.
    _write_json(
        os.path.join(perturb_dir, "config_perturb.json"),
        {
            "source_run_dir": run_dir,
            "env_name": env_name,
            "ckpt_path": ckpt_path,
            "picked_seeds": list(map(int, seeds)),
            "pick_mode": str(overlay_topk_mode),
            "overlay_center": str(overlay_center),
            "loops": int(loops),
            "laps": list(map(int, laps)),
            "n_variants": int(n_variants),
            "sigma_mult": float(getattr(args, "perturb_sigma_mult", 2.0)),
            "perturb_rng_seed": int(getattr(args, "perturb_rng_seed", 0)),
            "T_total": int(T_total),
            "deterministic": bool(deterministic),
        },
    )
    return perturb_dir


def _find_latest_complete_run_dir(*, run_root: str, env_name: str) -> str:
    """
    Find the latest run_dir under {run_root}/{env_name}/ that is "complete enough"
    for Step2 (i.e., has the pooled PCA basis saved by Step1 overlays).
    """
    root = os.path.join(str(run_root), str(env_name))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Missing env runs dir: {root}")

    candidates: list[tuple[float, str]] = []
    for name in os.listdir(root):
        run_dir = os.path.join(root, name)
        if not os.path.isdir(run_dir):
            continue
        basis = os.path.join(run_dir, "overlays", "pooled_pca_basis.npz")
        if not os.path.exists(basis):
            continue
        try:
            mtime = float(os.stat(run_dir).st_mtime)
        except Exception:
            mtime = 0.0
        candidates.append((mtime, run_dir))
    if len(candidates) == 0:
        raise FileNotFoundError(f"No complete run_dir found for env={env_name} under {root} (missing overlays/pooled_pca_basis.npz).")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def run_limit_cycle_pipeline(args) -> str:
    """
    Implements the minimal "new pipeline" described in LIMIT_CYCLE_STUDY.md,
    but intentionally keeps complexity low and stays in a single file.
    """
    device = torch.device(args.device)

    run_root = _ensure_dir(str(args.run_root))
    run_id = str(args.run_id) if str(getattr(args, "run_id", "")).strip() else _run_id_default(ckpt_path=args.ckpt_path)
    run_dir = _ensure_dir(os.path.join(run_root, args.env_name, run_id))
    tasks_dir = _ensure_dir(os.path.join(run_dir, "tasks"))
    overlays_dir = _ensure_dir(os.path.join(run_dir, "overlays"))

    # Mirror "old" behavior: prefer ckpt-saved flags when present.
    ckpt = torch.load(args.ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    meta_attach_cli = bool(args.meta_attach_task_id)
    if "meta_attach_task_id" in saved_args:
        args.meta_attach_task_id = bool(saved_args["meta_attach_task_id"])

    task_seeds = _select_task_seeds(args)
    if len(task_seeds) == 0:
        raise ValueError("No task seeds selected.")

    # Pre-load model ONCE (major speedup)
    env_kwargs = _ckpt_args_to_env_kwargs(saved_args)
    policy_args = _ckpt_args_to_policy_args(saved_args)

    # Build a temporary env just to get shapes / action space.
    _probe_seed = int(task_seeds[0])
    probe_env, _ = make_lr_venv(
        num_envs=1,
        env_name=args.env_name,
        seeds=[_probe_seed],
        device=device,
        num_levels=1,
        start_level=_probe_seed,
        attach_task_id=False,
        **env_kwargs,
    )
    num_actions = probe_env.action_space.n
    base_obs_shape = probe_env.observation_space.shape
    probe_env.close()

    def _try_build_and_load(meta_flag: bool) -> Policy:
        obs_shape_local = (
            (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2]) if bool(meta_flag) else base_obs_shape
        )
        ac = build_recurrent_policy(policy_args, obs_shape_local, num_actions, device)
        ac.load_state_dict(ckpt["model_state_dict"])
        ac.eval()
        return ac

    meta_attach_task_id_used = bool(args.meta_attach_task_id)
    try:
        actor_critic = _try_build_and_load(meta_attach_task_id_used)
    except RuntimeError:
        actor_critic = _try_build_and_load(not meta_attach_task_id_used)
        meta_attach_task_id_used = not meta_attach_task_id_used

    # Write config
    _write_json(
        os.path.join(run_dir, "config.json"),
        {
            "env_name": str(args.env_name),
            "ckpt_path": str(args.ckpt_path),
            "device": str(args.device),
            "deterministic": bool(args.deterministic),
            "T_total": int(args.T_total),
            "tail_frac": float(args.tail_frac),
            "score_tail_steps": int(args.score_tail_steps),
            "min_period": int(args.min_period),
            "max_period": int(args.max_period),
            "close_factor": float(args.close_factor),
            "meta_attach_task_id": bool(args.meta_attach_task_id),
            "meta_attach_task_id_cli": bool(meta_attach_cli),
            "meta_attach_task_id_used": bool(meta_attach_task_id_used),
            "seed_mode": str(args.seed_mode),
            "seed_start": int(args.seed_start),
            "seed_end": int(args.seed_end),
            "max_tasks_to_try": int(args.max_tasks_to_try),
            "seed_rng_seed": int(args.seed_rng_seed),
            "task_seeds": task_seeds,
            "overlay_center": str(args.overlay_center),
            "overlay_top_k": int(args.overlay_top_k),
            "overlay_topk_mode": str(getattr(args, "overlay_topk_mode", "pretty")),
            "overlay_method": str(getattr(args, "overlay_method", "pooled_pca")),
            "procrustes_ref_seed": int(getattr(args, "procrustes_ref_seed", -1)),
            "procrustes_allow_scaling": int(getattr(args, "procrustes_allow_scaling", 1)),
            "max_seconds": float(getattr(args, "max_seconds", 0.0)),
            "save_full": int(getattr(args, "save_full", 1)),
            "plot_per_task": int(getattr(args, "plot_per_task", 1)),
        },
    )

    # Collect traces
    summary_rows: list[dict] = []
    failures: list[dict] = []
    tail_meta: list[dict] = []  # keep per-task info for overlays (H_tail + metrics)

    # Progress / ETA
    t0 = time.time()
    use_pbar = bool(int(getattr(args, "progress", 1)) != 0 and tqdm is not None)
    iterator = task_seeds
    if use_pbar:
        iterator = tqdm(task_seeds, desc=f"collect ({args.env_name})", unit="task")  # type: ignore[assignment]

    best_score_so_far = float("inf")
    last_fallback_print = t0
    for idx, seed in enumerate(iterator):
        # Optional time budget: stop early but still write overlays/summaries for what we have.
        max_seconds = float(getattr(args, "max_seconds", 0.0))
        if max_seconds > 0 and (time.time() - t0) > max_seconds:
            if use_pbar:
                iterator.set_postfix(msg="stop:max_seconds")  # type: ignore[attr-defined]
            break

        task_dir = _ensure_dir(os.path.join(tasks_dir, f"seed_{int(seed)}"))
        status = "ok"
        fail_reason = ""
        try:
            trace = _collect_trace_fixed_task_with_model(
                actor_critic=actor_critic,
                env_name=str(args.env_name),
                device=device,
                env_kwargs=env_kwargs,
                meta_attach_task_id_used=bool(meta_attach_task_id_used),
                task_seed=int(seed),
                T_total=int(args.T_total),
                deterministic=bool(args.deterministic),
            )

            H = trace["hidden"]
            if detect_nan_inf(H):
                status = "fail_nan"
                fail_reason = "nan_hidden"

            metrics = compute_cycle_metrics(
                X_full=H,
                T_total=int(args.T_total),
                tail_frac=float(args.tail_frac),
                score_tail_steps=int(args.score_tail_steps),
                min_period=int(args.min_period),
                max_period=int(args.max_period),
                close_factor=float(args.close_factor),
            )

            tail_steps = int(metrics["tail_steps"])
            H_tail = H[-tail_steps:]
            tail_meta.append({"seed": int(seed), "H_tail": H_tail.astype(np.float32, copy=False), "metrics": metrics, "status": status, "task_dir": task_dir})

            # Save env frame with proper naming and high resolution (8x upscale): {env}-{arch}-seed{seed}-env.png
            arch_name = get_arch_name(args)
            env_filename = f"{args.env_name}-{arch_name}-seed{int(seed)}-env.png"
            save_env_frame_highres(os.path.join(task_dir, env_filename), trace["env_frame_rgb"], scale=8)

            # Save trace_full optionally (npz compression can dominate runtime)
            if int(getattr(args, "save_full", 1)) != 0:
                np.savez_compressed(
                    os.path.join(task_dir, "trace_full.npz"),
                    env_name=str(args.env_name),
                    level_seed=int(seed),
                    ckpt_path=str(args.ckpt_path),
                    deterministic=bool(args.deterministic),
                    meta_attach_task_id=bool(trace.get("meta_attach_task_id_used", args.meta_attach_task_id)),
                    hidden=trace["hidden"],
                    actions=trace["actions"],
                    rewards=trace["rewards"],
                    dones=trace["dones"],
                    episode_id=trace["episode_id"],
                    trial_boundaries=trace["trial_boundaries"],
                )
            np.savez_compressed(
                os.path.join(task_dir, "trace_tail.npz"),
                env_name=str(args.env_name),
                level_seed=int(seed),
                ckpt_path=str(args.ckpt_path),
                deterministic=bool(args.deterministic),
                meta_attach_task_id=bool(trace.get("meta_attach_task_id_used", args.meta_attach_task_id)),
                hidden_tail=H_tail.astype(np.float32, copy=False),
                metrics=json.dumps(metrics),
            )

            # Per-task plot optionally (matplotlib can be slow for large batch)
            # Naming: {env}-{arch}-seed{seed}-cycle.png
            if int(getattr(args, "plot_per_task", 1)) != 0:
                pca_task = PCA(n_components=2)
                Z2 = pca_task.fit_transform(H_tail)
                evr = pca_task.explained_variance_ratio_
                cycle_plot_filename = f"{args.env_name}-{arch_name}-seed{int(seed)}-cycle.png"
                _plot_task_cycle(
                    out_png=os.path.join(task_dir, cycle_plot_filename),
                    Z_tail_2d=Z2,
                    evr2=(float(evr[0]), float(evr[1])),
                    title="",
                    color=get_cycle_color(args),
                    show_title=False,
                    show_axis_labels=False,
                    show_legend=False,
                )

            # Metrics JSON
            _write_json(os.path.join(task_dir, "metrics.json"), {"status": status, "reason": fail_reason, **metrics})

            # Episode length stats
            done_idx = np.where(trace["dones"] > 0)[0]
            if done_idx.size > 0:
                boundaries = np.concatenate([[-1], done_idx]).astype(np.int64)
                ep_lens = np.diff(boundaries)
                ep_len_mean = float(np.mean(ep_lens))
            else:
                ep_len_mean = float(trace["dones"].shape[0])

            summary_rows.append(
                {
                    "env_name": str(args.env_name),
                    "level_seed": int(seed),
                    "steps_collected": int(metrics["T_collected"]),
                    "tail_steps": int(metrics["tail_steps"]),
                    "cycle_score": float(metrics["cycle_score"]),
                    "period": int(metrics["period"]),
                    "closure_error": float(metrics["closure_error"]),
                    "tail_drift": float(metrics["tail_drift"]),
                    "dominant_freq_ratio": float(metrics["dominant_freq_ratio"]),
                    "ep_len_mean": float(ep_len_mean),
                    "deterministic": bool(args.deterministic),
                    "ckpt_path": str(args.ckpt_path),
                    "status": str(status),
                }
            )

            if status.startswith("fail"):
                failures.append({"env_name": str(args.env_name), "level_seed": int(seed), "reason": str(fail_reason)})

            # Update progress postfix
            if np.isfinite(float(metrics["cycle_score"])):
                best_score_so_far = min(best_score_so_far, float(metrics["cycle_score"]))
            if use_pbar:
                iterator.set_postfix(  # type: ignore[attr-defined]
                    best=f"{best_score_so_far:.3f}" if np.isfinite(best_score_so_far) else "inf",
                    score=f"{float(metrics['cycle_score']):.3f}",
                    per=int(metrics["period"]),
                    ep=f"{float(ep_len_mean):.0f}",
                )
            else:
                # Fallback ETA print every ~30s
                now = time.time()
                if now - last_fallback_print >= 30.0:
                    done = idx + 1
                    total = len(task_seeds)
                    rate = done / max(1e-6, now - t0)
                    eta_s = (total - done) / max(1e-6, rate)
                    print(
                        f"[pipeline] {done}/{total} done | elapsed={now - t0:.1f}s | eta={eta_s:.1f}s | best={best_score_so_far:.3f}"
                    )
                    last_fallback_print = now

        except Exception as e:
            failures.append({"env_name": str(args.env_name), "level_seed": int(seed), "reason": f"exception: {e}"})
            _write_json(os.path.join(task_dir, "metrics.json"), {"status": "fail_env", "reason": str(e)})
            if use_pbar:
                iterator.set_postfix(err="1")  # type: ignore[attr-defined]

    # Overlays (pooled PCA + optional Procrustes)
    if len(tail_meta) > 0:
        _make_overlays(
            env_name=str(args.env_name),
            overlays_dir=str(overlays_dir),
            tail_meta=tail_meta,
            overlay_center=str(args.overlay_center),
            overlay_top_k=int(args.overlay_top_k),
            overlay_method=str(getattr(args, "overlay_method", "pooled_pca")),
            procrustes_ref_seed=int(getattr(args, "procrustes_ref_seed", -1)),
            procrustes_allow_scaling=bool(int(getattr(args, "procrustes_allow_scaling", 1))),
            overlay_topk_mode=str(getattr(args, "overlay_topk_mode", "pretty")),
            close_factor=float(args.close_factor),
            procrustes_phase_align=bool(int(getattr(args, "procrustes_phase_align", 1))),
        )

    # Write summaries
    fieldnames = [
        "env_name",
        "level_seed",
        "steps_collected",
        "tail_steps",
        "cycle_score",
        "period",
        "closure_error",
        "tail_drift",
        "dominant_freq_ratio",
        "ep_len_mean",
        "deterministic",
        "ckpt_path",
        "status",
    ]
    _write_csv(os.path.join(run_dir, "summary.csv"), summary_rows, fieldnames)
    sorted_rows = sorted(summary_rows, key=lambda r: float(r.get("cycle_score", float("inf"))))
    _write_csv(os.path.join(run_dir, "summary_sorted_by_score.csv"), sorted_rows, fieldnames)
    _write_csv(os.path.join(run_dir, "failures.csv"), failures, ["env_name", "level_seed", "reason"])

    if use_pbar:
        try:
            iterator.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    t1 = time.time()
    print(f"[pipeline] finished {len(task_seeds)} tasks in {t1 - t0:.1f}s")

    return run_dir


def _orthogonal_procrustes_2d(
    A: np.ndarray, B: np.ndarray, *, allow_scaling: bool = True
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """
    Align A to B with an orthogonal Procrustes transform in 2D.

    Returns:
      A_aligned, R, s, t, rmse
    such that A_aligned ~= s * (A - mean(A)) @ R + mean(B) + t

    Notes:
    - R is 2x2 orthogonal, s is scalar.
    - We compute t as (mean(B) - s*mean(A)@R) so the final formula is:
        A_aligned = s*A@R + t
      after centering handled inside.
    """
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 2 or B.shape[1] != 2:
        raise ValueError(f"Expected A,B to be (N,2). Got {A.shape} and {B.shape}.")
    n = int(min(A.shape[0], B.shape[0]))
    if n < 2:
        R = np.eye(2, dtype=np.float32)
        s = 1.0
        t = np.zeros((2,), dtype=np.float32)
        return A.astype(np.float32, copy=False), R, s, t, float("inf")

    A0 = A[:n].astype(np.float64, copy=False)
    B0 = B[:n].astype(np.float64, copy=False)
    muA = A0.mean(axis=0, keepdims=True)
    muB = B0.mean(axis=0, keepdims=True)
    Ac = A0 - muA
    Bc = B0 - muB

    # Solve: min_R ||Ac R - Bc||_F, R^T R = I
    M = Ac.T @ Bc
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = (U @ Vt).astype(np.float32)
    # Ensure a proper rotation (avoid reflection) for nicer visuals.
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = (U @ Vt).astype(np.float32)

    if bool(allow_scaling):
        denom = float(np.sum(Ac**2))
        s = float(np.sum(S) / max(1e-12, denom))
    else:
        s = 1.0

    t = (muB - (s * (muA @ R.astype(np.float64)))).reshape(-1).astype(np.float32, copy=False)
    A_aligned = (s * (A0 @ R.astype(np.float64)) + t.reshape(1, 2)).astype(np.float32, copy=False)

    err = A_aligned[:n] - B0[:n].astype(np.float32, copy=False)
    rmse = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    return A_aligned, R, float(s), t, rmse


def _resample_by_index(Z2: np.ndarray, n: int) -> np.ndarray:
    """Resample a 2D sequence to length n using linear interpolation over index."""
    n = int(max(2, n))
    if Z2.ndim != 2 or Z2.shape[1] != 2:
        raise ValueError(f"Expected (T,2), got {Z2.shape}")
    T = int(Z2.shape[0])
    if T == n:
        return Z2.astype(np.float32, copy=False)
    if T < 2:
        return np.repeat(Z2.astype(np.float32, copy=False), repeats=n, axis=0)
    x_old = np.linspace(0.0, 1.0, T, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n, dtype=np.float64)
    out = np.zeros((n, 2), dtype=np.float32)
    for d in range(2):
        out[:, d] = np.interp(x_new, x_old, Z2[:, d].astype(np.float64, copy=False)).astype(np.float32)
    return out


def _center_and_normalize(Z2: np.ndarray, *, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (Zc_norm, mean, scale) where Zc_norm = (Z-mean)/scale and scale is RMS."""
    mu = Z2.mean(axis=0, keepdims=True).astype(np.float32, copy=False)
    Zc = (Z2.astype(np.float32, copy=False) - mu).astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.sum(Zc**2, axis=1))))
    scale = float(max(eps, rms))
    return (Zc / scale).astype(np.float32, copy=False), mu.reshape(-1).astype(np.float32, copy=False), scale


def _circular_phase_procrustes_align(
    Z2: np.ndarray,
    Z2_ref: np.ndarray,
    *,
    n_resample: int = 200,
    allow_scaling: bool = False,
    allow_reverse: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Better-looking alignment for limit cycles:
    - resample both to n_resample
    - center + RMS-normalize (prevents collapse-to-point)
    - search over circular shifts (phase) to best match
    - then do orthogonal Procrustes (optionally try reversed time)

    Returns aligned Z2 in the *reference* scale (pooled-PCA units), plus info.
    """
    A = _resample_by_index(Z2, int(n_resample))
    B = _resample_by_index(Z2_ref, int(n_resample))

    A_n, muA, sA = _center_and_normalize(A)
    B_n, muB, sB = _center_and_normalize(B)

    # Precompute ref (kept centered at 0 in normalized space).
    B0 = B_n
    n = int(B0.shape[0])

    best = {"err": float("inf"), "shift": 0, "reverse": False, "R": np.eye(2, dtype=np.float32), "scale": 1.0}

    def _best_for_series(Aseries: np.ndarray, reverse_flag: bool) -> None:
        nonlocal best
        # Brute-force shifts (n<=200, tasks<=~50 => fast enough, and reliable).
        for k in range(n):
            X = np.roll(Aseries, -k, axis=0)
            # Orthogonal Procrustes in normalized space.
            M = X.T @ B0
            U, _S, Vt = np.linalg.svd(M, full_matrices=False)
            R = (U @ Vt).astype(np.float32)
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1.0
                R = (U @ Vt).astype(np.float32)
            if allow_scaling:
                denom = float(np.sum(X**2))
                sc = float(np.sum(_S) / max(1e-12, denom))
            else:
                sc = 1.0
            Xal = (sc * (X @ R)).astype(np.float32, copy=False)
            err = float(np.mean(np.sum((Xal - B0) ** 2, axis=1)))
            if err < float(best["err"]):
                best = {"err": err, "shift": int(k), "reverse": bool(reverse_flag), "R": R, "scale": float(sc)}

    _best_for_series(A_n, False)
    if allow_reverse:
        _best_for_series(A_n[::-1].copy(), True)

    # Apply best transform back to the *original* (non-normalized) resampled A,
    # but we keep the reference's scale/centering for visual comparability.
    A_use = A_n[::-1].copy() if bool(best["reverse"]) else A_n
    A_use = np.roll(A_use, -int(best["shift"]), axis=0)
    A_aligned_norm = (float(best["scale"]) * (A_use @ best["R"])).astype(np.float32, copy=False)

    # Put into reference pooled-PCA units: scale by ref RMS and add ref mean.
    A_aligned = (A_aligned_norm * float(sB) + muB.reshape(1, 2)).astype(np.float32, copy=False)

    info = {
        "phase_shift": int(best["shift"]),
        "reverse": bool(best["reverse"]),
        "mse": float(best["err"]),
        "ref_rms": float(sB),
        "src_rms": float(sA),
    }
    return A_aligned, info


def _compute_pooled_pca_2d(
    tail_meta: list[dict],
    *,
    overlay_center: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """
    Compute pooled PCA basis for overlay, returning (components, mean, evr, meta_with_center_mean).
    Each meta dict is mutated to include "center_mean".
    """
    if len(tail_meta) == 0:
        raise ValueError("No tasks to overlay.")

    overlay_center = str(overlay_center)
    if overlay_center not in ("none", "per_task", "global"):
        overlay_center = "per_task"

    # Fill per-task center means, and collect pool.
    if overlay_center == "global":
        pooled = np.concatenate([m["H_tail"] for m in tail_meta], axis=0)
        global_mean = pooled.mean(axis=0).astype(np.float32, copy=False)
        for m in tail_meta:
            m["center_mean"] = global_mean
        X_pool = np.concatenate([(m["H_tail"] - global_mean).astype(np.float32, copy=False) for m in tail_meta], axis=0)
    elif overlay_center == "per_task":
        for m in tail_meta:
            m["center_mean"] = m["H_tail"].mean(axis=0).astype(np.float32, copy=False)
        X_pool = np.concatenate([(m["H_tail"] - m["center_mean"]).astype(np.float32, copy=False) for m in tail_meta], axis=0)
    else:  # none
        for m in tail_meta:
            m["center_mean"] = np.zeros((m["H_tail"].shape[1],), dtype=np.float32)
        X_pool = np.concatenate([m["H_tail"].astype(np.float32, copy=False) for m in tail_meta], axis=0)

    pca_pool = PCA(n_components=2)
    pca_pool.fit(X_pool)
    comps = pca_pool.components_.astype(np.float32, copy=False)
    mean_ = pca_pool.mean_.astype(np.float32, copy=False)
    evr_pool = pca_pool.explained_variance_ratio_.astype(np.float32, copy=False)
    return comps, mean_, evr_pool, tail_meta


def _plot_overlay_from_Z(
    *,
    out_png: str,
    metas: list[dict],
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    alpha: float,
    lw: float,
    legend: bool = False,
    legend_fontsize: int = 7,
    legend_title: str | None = None,
    show_title: bool = False,
    show_axis_labels: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")
    handles: list = []
    labels: list[str] = []
    for i, m in enumerate(metas):
        Z = m["Z2"]
        color = cmap(i % 20)
        draw_trajectory_overlap(ax, Z[:, :2], color=color, lw=float(lw), alpha=float(alpha))
        if legend:
            (h,) = ax.plot([], [], color=color, lw=3)
            handles.append(h)
            labels.append(m.get("label", f"seed={int(m['seed'])}"))
    if show_axis_labels:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    if show_title and title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    if legend and handles:
        ax.legend(handles, labels, fontsize=int(legend_fontsize), loc="best", title=legend_title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def _turning_angle_stats(Z2: np.ndarray) -> dict:
    """
    "Visual smoothness" proxy in 2D:
    - compute turning angles between consecutive velocity vectors
    - report mean + percentiles (smaller => fewer sharp kinks)

    NOTE:
    We compute these stats on a *resampled* trajectory (default 64 points) to
    reduce step-to-step jitter, making the metric closer to what humans see in
    `plot_task_cycle.png`.
    """
    if Z2.ndim != 2 or Z2.shape[0] < 4 or Z2.shape[1] != 2:
        return {
            "turn_mean": float("inf"),
            "turn_p50": float("inf"),
            "turn_p95": float("inf"),
            "turn_p99": float("inf"),
            "turn_max": float("inf"),
            "corner_peaks": 0,
            "corner_peaks_frac": float("inf"),
        }

    # Resample to stabilize angle statistics (reduces spurious near-pi flips).
    try:
        Z = _resample_by_index(Z2, 64)
    except Exception:
        Z = Z2

    corner_angle_thresh = 0.9  # radians (~52°): used to count salient "corners"

    V = np.diff(Z, axis=0)
    n = np.linalg.norm(V, axis=1)
    good = n > 1e-8
    if int(np.sum(good)) < 3:
        return {
            "turn_mean": float("inf"),
            "turn_p50": float("inf"),
            "turn_p95": float("inf"),
            "turn_p99": float("inf"),
            "turn_max": float("inf"),
            "corner_peaks": 0,
            "corner_peaks_frac": float("inf"),
        }
    Vn = V[good] / n[good][:, None]
    dots = np.sum(Vn[1:] * Vn[:-1], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    ang = np.arccos(dots)  # radians, in [0, pi]

    # Count salient "corners" as local maxima above a threshold.
    if ang.shape[0] >= 3:
        mid = ang[1:-1]
        peaks = (mid >= ang[:-2]) & (mid >= ang[2:]) & (mid >= float(corner_angle_thresh))
        corner_peaks = int(np.sum(peaks))
    else:
        corner_peaks = 0
    corner_frac = float(corner_peaks) / float(max(1, ang.shape[0]))
    return {
        "turn_mean": float(np.mean(ang)),
        "turn_p50": float(np.percentile(ang, 50)),
        "turn_p95": float(np.percentile(ang, 95)),
        "turn_p99": float(np.percentile(ang, 99)),
        "turn_max": float(np.max(ang)),
        "corner_peaks": int(corner_peaks),
        "corner_peaks_frac": float(corner_frac),
    }


def _shape_isotropy_ratio(Z2: np.ndarray) -> float:
    """
    Avoid "collapsed to a line" overlays in 2D.
    Return ratio in (0,1]: small => very line-like, large => more 2D loop-like.
    """
    if Z2.ndim != 2 or Z2.shape[0] < 4 or Z2.shape[1] != 2:
        return 0.0
    C = np.cov(Z2.T)
    if C.shape != (2, 2) or not np.all(np.isfinite(C)):
        return 0.0
    w = np.linalg.eigvalsh(C)
    w = np.sort(np.maximum(w, 0.0))
    if float(w[1]) <= 1e-12:
        return 0.0
    return float(w[0] / w[1])


def _visual_stats_from_hidden_tail_task_pca(H_tail: np.ndarray) -> dict:
    """
    Compute "human pretty" stats in the SAME space as plot_task_cycle.png:
    per-task PCA(2) on H_tail, then measure turning + isotropy in that 2D.

    Rationale:
    pooled PCA can distort an individual task's ring (projection artifact),
    so selecting top-k based on pooled PCA tends to miss visually clean rings.
    """
    if H_tail.ndim != 2 or H_tail.shape[0] < 8:
        return {
            "turn_mean": float("inf"),
            "turn_p50": float("inf"),
            "turn_p95": float("inf"),
            "turn_p99": float("inf"),
            "turn_max": float("inf"),
            "corner_peaks": 0,
            "corner_peaks_frac": float("inf"),
            "isotropy_ratio": 0.0,
        }
    Z2 = PCA(n_components=2).fit_transform(H_tail).astype(np.float32, copy=False)
    v = _turning_angle_stats(Z2)
    v["isotropy_ratio"] = float(_shape_isotropy_ratio(Z2))
    return v


def _pick_topk(
    metas: list[dict],
    *,
    k: int,
    close_factor: float,
    mode: str,
) -> tuple[list[dict], int]:
    """
    Select top-k tasks to show in legends.

    - mode='cycle_score': old behavior (lowest cycle_score).
    - mode='pretty': human-facing visual standard:
        1) must be cycle-like (cycle_score <= close_factor) when possible
        2) prefer MORE repeated loops for the same num_steps (approx tail_steps / period)
        3) prefer trajectories with ~few salient corners (closer to a quadrilateral),
           and avoid very sharp zig-zags (turn_p99 / turn_max)
        4) penalize degenerate line-collapse only (isotropy_ratio extremely small)
        5) then prefer low drift/closure, with cycle_score as a tie-breaker.
    """
    k = int(max(1, k))
    mode = str(mode)

    def _cs(m: dict) -> float:
        try:
            return float(m.get("metrics", {}).get("cycle_score", float("inf")))
        except Exception:
            return float("inf")

    def _td(m: dict) -> float:
        try:
            return float(m.get("metrics", {}).get("tail_drift", float("inf")))
        except Exception:
            return float("inf")

    def _cl(m: dict) -> float:
        try:
            return float(m.get("metrics", {}).get("closure_error", float("inf")))
        except Exception:
            return float("inf")

    def _loops(m: dict) -> float:
        """Estimated number of laps in the tail: tail_steps / period."""
        try:
            per = float(m.get("metrics", {}).get("period", -1))
            tail_steps = float(m.get("metrics", {}).get("tail_steps", 0))
            if per <= 0 or not np.isfinite(per) or not np.isfinite(tail_steps):
                return 0.0
            return float(tail_steps / per)
        except Exception:
            return 0.0

    if mode == "cycle_score":
        sorted_meta = sorted(metas, key=_cs)
        return sorted_meta[: min(k, len(sorted_meta))], min(k, len(sorted_meta))

    # pretty mode
    # Prefer tasks that are already cycle-like under the scoring threshold.
    good = [m for m in metas if np.isfinite(_cs(m)) and (_cs(m) <= float(close_factor))]
    rest = [m for m in metas if m not in good]

    def _pretty_key(m: dict) -> tuple:
        # Prefer per-task PCA visual stats (matches plot_task_cycle.png).
        v = m.get("visual_task", m.get("visual", {}))
        iso = float(v.get("isotropy_ratio", 0.0))
        # Only penalize true line-collapse; allow elongated rectangles (user preference).
        line_pen = 0.0 if iso >= 0.05 else (10.0 + 1.0 / max(1e-6, iso))

        loops = float(_loops(m))
        corners = int(v.get("corner_peaks", 0))
        corner_pen = float(abs(corners - 4))

        turn_p95 = float(v.get("turn_p95", float("inf")))
        turn_p99 = float(v.get("turn_p99", float("inf")))
        turn_max = float(v.get("turn_max", float("inf")))

        # Primary: avoid line-collapse; then prefer MORE laps; then quadrilateral-ish;
        # finally avoid sharp zig-zags and drift/closure.
        return (line_pen, -loops, corner_pen, turn_p99, turn_max, turn_p95, _td(m), _cl(m), _cs(m))

    good_sorted = sorted(good, key=_pretty_key)
    picked = good_sorted[: min(k, len(good_sorted))]
    if len(picked) < k:
        # Fallback-fill with best cycle_score among remaining.
        rest_sorted = sorted(rest, key=_cs)
        need = k - len(picked)
        picked += rest_sorted[:need]

    return picked, min(k, len(picked))


def _make_overlays(
    *,
    env_name: str,
    overlays_dir: str,
    tail_meta: list[dict],
    overlay_center: str,
    overlay_top_k: int,
    overlay_method: str,
    procrustes_ref_seed: int,
    procrustes_allow_scaling: bool,
    overlay_topk_mode: str,
    close_factor: float,
    procrustes_phase_align: bool,
) -> None:
    """
    Create overlay images under overlays_dir.
    Methods:
      - pooled_pca: existing behavior
      - procrustes: pooled PCA first, then per-task Procrustes-align to a reference task for prettier overlays.
    """
    _ensure_dir(overlays_dir)
    if len(tail_meta) == 0:
        return

    # Compute pooled PCA basis (always, since it's also used as the Procrustes input space).
    comps, mean_, evr_pool, tail_meta = _compute_pooled_pca_2d(tail_meta, overlay_center=str(overlay_center))

    # Save pooled basis
    np.savez_compressed(
        os.path.join(overlays_dir, "pooled_pca_basis.npz"),
        components=comps,
        mean=mean_,
        explained_variance_ratio=evr_pool,
        overlay_center=str(overlay_center),
    )

    # Build pooled-PCA projected trajectories for every task
    pooled_metas: list[dict] = []
    for m in tail_meta:
        # Per-task PCA visual stats for selecting "human-pretty" rings.
        visual_task = _visual_stats_from_hidden_tail_task_pca(m["H_tail"])

        X = (m["H_tail"] - m["center_mean"]).astype(np.float32, copy=False)
        Z = (X - mean_) @ comps.T
        Z2 = Z[:, :2].astype(np.float32, copy=False)
        visual_pooled = _turning_angle_stats(Z2)
        visual_pooled["isotropy_ratio"] = float(_shape_isotropy_ratio(Z2))
        pooled_metas.append(
            {
                "seed": int(m["seed"]),
                "metrics": m["metrics"],
                "status": str(m.get("status", "ok")),
                "Z2": Z2,
                "visual": visual_pooled,
                "visual_task": visual_task,
                "label": (
                    f"seed={int(m['seed'])} "
                    f"score={float(m['metrics'].get('cycle_score', float('inf'))):.3f} "
                    f"loops={(float(m['metrics'].get('tail_steps', 0.0)) / max(1.0, float(m['metrics'].get('period', 0.0)))):.2f} "
                    f"corners={int(visual_task.get('corner_peaks', 0))} "
                    f"turn99={float(visual_task.get('turn_p99', float('inf'))):.2f} "
                    f"iso={float(visual_task.get('isotropy_ratio', 0.0)):.2f}"
                ),
            }
        )

    # Sort by cycle score for top-K
    def _score(mm: dict) -> float:
        try:
            return float(mm["metrics"].get("cycle_score", float("inf")))
        except Exception:
            return float("inf")

    pooled_sorted = sorted(pooled_metas, key=_score)
    top_k = int(max(1, min(int(overlay_top_k), len(pooled_sorted))))
    pooled_top, _ = _pick_topk(
        pooled_metas,
        k=top_k,
        close_factor=float(close_factor),
        mode=str(overlay_topk_mode),
    )

    # 1) Pooled PCA overlays (existing outputs) - no titles, no axis labels, no inline legends
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"{env_name}-overlay-all.png"),
        metas=pooled_metas,
        title="",
        xlabel="",
        ylabel="",
        alpha=0.12,
        lw=1.0,
        legend=False,
        show_title=False,
        show_axis_labels=False,
    )
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"{env_name}-overlay-top{len(pooled_top)}.png"),
        metas=pooled_top,
        title="",
        xlabel="",
        ylabel="",
        alpha=0.18,
        lw=1.2,
        legend=False,  # No inline legend, saved separately
        show_title=False,
        show_axis_labels=False,
    )

    # Save legend separately (pooled PCA top-K)
    cmap = plt.get_cmap("tab20")
    legend_labels = [m["label"] for m in pooled_top]
    legend_colors = [cmap(i % 20) for i in range(len(pooled_top))]
    save_legend_separately(
        out_png=os.path.join(overlays_dir, f"{env_name}-legend.png"),
        labels=legend_labels,
        colors=legend_colors,
        title="",
        orientation="horizontal",
    )

    # 2) Optional: Procrustes-aligned overlays for prettiness
    if str(overlay_method) != "procrustes":
        return

    # Pick reference task in pooled PCA space.
    ref = None
    if int(procrustes_ref_seed) >= 0:
        for m in pooled_sorted:
            if int(m["seed"]) == int(procrustes_ref_seed):
                ref = m
                break
    if ref is None:
        # Default ref should also be "pretty" for human-facing visuals.
        # Use the first element of pooled_top (already selected by overlay_topk_mode).
        ref = pooled_top[0] if len(pooled_top) > 0 else pooled_sorted[0]
    Z_ref = ref["Z2"]
    ref_seed = int(ref["seed"])

    pro_metas: list[dict] = []
    align_rows: list[dict] = []
    for m in pooled_metas:
        Z = m["Z2"]
        if bool(procrustes_phase_align):
            Z_aligned, info = _circular_phase_procrustes_align(
                Z,
                Z_ref,
                n_resample=min(200, int(Z.shape[0])),
                allow_scaling=bool(procrustes_allow_scaling),
                allow_reverse=True,
            )
            # For CSV compatibility, keep rmse-like metric as sqrt(mse)
            rmse = float(np.sqrt(float(info.get("mse", float("inf")))))
            R = np.eye(2, dtype=np.float32)
            s = 1.0
            t = np.zeros((2,), dtype=np.float32)
            phase_shift = int(info.get("phase_shift", 0))
            rev = bool(info.get("reverse", False))
        else:
            Z_aligned, R, s, t, rmse = _orthogonal_procrustes_2d(Z, Z_ref, allow_scaling=bool(procrustes_allow_scaling))
            phase_shift = 0
            rev = False
        pro_metas.append({**m, "Z2": Z_aligned})
        align_rows.append(
            {
                "seed": int(m["seed"]),
                "ref_seed": int(ref_seed),
                "rmse": float(rmse),
                "scale": float(s),
                "R00": float(R[0, 0]),
                "R01": float(R[0, 1]),
                "R10": float(R[1, 0]),
                "R11": float(R[1, 1]),
                "t0": float(t[0]),
                "t1": float(t[1]),
                "phase_shift": int(phase_shift),
                "reverse": int(rev),
            }
        )

    pro_sorted = sorted(pro_metas, key=_score)
    # Use the SAME seed set as pooled_top for fair side-by-side comparisons.
    pooled_top_seeds = {int(m["seed"]) for m in pooled_top}
    pro_top = [m for m in pro_metas if int(m["seed"]) in pooled_top_seeds]
    if len(pro_top) == 0:
        pro_top, _ = _pick_topk(
            pro_metas,
            k=top_k,
            close_factor=float(close_factor),
            mode=str(overlay_topk_mode),
        )

    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"{env_name}-overlay-all-procrustes.png"),
        metas=pro_metas,
        title="",
        xlabel="",
        ylabel="",
        alpha=0.12,
        lw=1.0,
        legend=False,
        show_title=False,
        show_axis_labels=False,
    )
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"{env_name}-overlay-top{len(pro_top)}-procrustes.png"),
        metas=pro_top,
        title="",
        xlabel="",
        ylabel="",
        alpha=0.18,
        lw=1.2,
        legend=False,
        show_title=False,
        show_axis_labels=False,
    )

    # Side-by-side comparison (top-K): pooled PCA vs Procrustes - no titles, no legends
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap("tab20")
    # Use consistent color mapping by seed for the top-K set.
    seeds_top = [int(m["seed"]) for m in pooled_top]
    seed_to_color = {s: cmap(i % 20) for i, s in enumerate(seeds_top)}

    for ax, metas in [
        (axes[0], pooled_top),
        (axes[1], pro_top),
    ]:
        for m in metas:
            seed = int(m["seed"])
            color = seed_to_color.get(seed, cmap(seed % 20))
            draw_trajectory_overlap(ax, m["Z2"], color=color, lw=1.2, alpha=0.18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(os.path.join(overlays_dir, f"{env_name}-compare-pooled-vs-procrustes.png"), dpi=250)
    plt.close(fig)

    # Save alignment params/errors
    _write_csv(
        os.path.join(overlays_dir, "procrustes_alignment.csv"),
        align_rows,
        ["seed", "ref_seed", "rmse", "scale", "R00", "R01", "R10", "R11", "t0", "t1", "phase_shift", "reverse"],
    )

    # Quick error bar plot (sorted by rmse) - minimal styling
    try:
        rows_sorted = sorted(align_rows, key=lambda r: float(r["rmse"]))
        fig, ax = plt.subplots(figsize=(10, 4))
        xs = np.arange(len(rows_sorted))
        ys = np.array([float(r["rmse"]) for r in rows_sorted], dtype=np.float32)
        labels = [str(int(r["seed"])) for r in rows_sorted]
        ax.bar(xs, ys, color="gray", alpha=0.8)
        # No title, minimal labels
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(overlays_dir, f"{env_name}-procrustes-rmse.png"), dpi=250)
        plt.close(fig)
    except Exception:
        pass


def _postprocess_existing_run_dir(args) -> str:
    """
    Load an existing run_dir (produced by --run_pipeline) and (re)generate overlays.
    This allows adding new overlay styles (e.g. Procrustes) without re-collecting rollouts.
    """
    run_dir = str(args.postprocess_run_dir)
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.json in run_dir: {run_dir}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    env_name = str(cfg.get("env_name", "unknown"))
    tasks_dir = os.path.join(run_dir, "tasks")
    overlays_dir = _ensure_dir(os.path.join(run_dir, "overlays"))

    # Load per-task tail traces + metrics.
    tail_meta: list[dict] = []
    if not os.path.isdir(tasks_dir):
        raise FileNotFoundError(f"Missing tasks/ in run_dir: {run_dir}")

    for name in sorted(os.listdir(tasks_dir)):
        if not name.startswith("seed_"):
            continue
        seed_str = name.replace("seed_", "")
        seed = _safe_int(seed_str, default=-1)
        if seed < 0:
            continue
        task_dir = os.path.join(tasks_dir, name)
        tail_npz = os.path.join(task_dir, "trace_tail.npz")
        metrics_json = os.path.join(task_dir, "metrics.json")
        if not os.path.exists(tail_npz):
            continue

        data = np.load(tail_npz, allow_pickle=False)
        H_tail = data["hidden_tail"].astype(np.float32, copy=False)

        metrics = {}
        status = "ok"
        if os.path.exists(metrics_json):
            try:
                with open(metrics_json, "r", encoding="utf-8") as f:
                    mj = json.load(f)
                status = str(mj.get("status", "ok"))
                # store numeric-only metrics
                metrics = {k: mj.get(k) for k in mj.keys() if k not in ("status", "reason")}
                # Ensure cycle_score exists (used for sorting)
                if "cycle_score" not in metrics:
                    try:
                        metrics["cycle_score"] = float(mj.get("cycle_score", float("inf")))
                    except Exception:
                        metrics["cycle_score"] = float("inf")
            except Exception:
                status = "ok"
                metrics = {}
        else:
            # Fallback: metrics string embedded in trace_tail.npz (older runs)
            try:
                metrics = json.loads(str(data.get("metrics", "{}")))
            except Exception:
                metrics = {}

        tail_meta.append({"seed": int(seed), "H_tail": H_tail, "metrics": metrics, "status": status, "task_dir": task_dir})

    # Use config defaults if CLI didn't specify
    overlay_center = str(getattr(args, "overlay_center", "")) or str(cfg.get("overlay_center", "per_task"))
    overlay_top_k = int(getattr(args, "overlay_top_k", 0)) or int(cfg.get("overlay_top_k", 5))
    overlay_topk_mode = str(getattr(args, "overlay_topk_mode", "")) or str(cfg.get("overlay_topk_mode", "pretty"))
    close_factor = float(getattr(args, "close_factor", 0.0)) or float(cfg.get("close_factor", 0.75))

    _make_overlays(
        env_name=env_name,
        overlays_dir=overlays_dir,
        tail_meta=tail_meta,
        overlay_center=overlay_center,
        overlay_top_k=int(overlay_top_k),
        overlay_method=str(getattr(args, "overlay_method", "pooled_pca")),
        procrustes_ref_seed=int(getattr(args, "procrustes_ref_seed", -1)),
        procrustes_allow_scaling=bool(int(getattr(args, "procrustes_allow_scaling", 1))),
        overlay_topk_mode=str(overlay_topk_mode),
        close_factor=float(close_factor),
        procrustes_phase_align=bool(int(getattr(args, "procrustes_phase_align", 1))),
    )
    return run_dir


def rollout_collect_trial_hiddens(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    meta_trials_per_task: int,
    meta_attach_task_id: bool,
    task_seed: int,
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
    args.recurrent_type = str(saved_args.get("recurrent_type", "gru"))
    args.mamba_d_state = int(saved_args.get("mamba_d_state", 4))
    args.mamba_d_conv = int(saved_args.get("mamba_d_conv", 4))
    args.mamba_n_layers = int(saved_args.get("mamba_n_layers", 1))
    args.mamba_dt_min = float(saved_args.get("mamba_dt_min", 1e-3))
    args.mamba_dt_max = float(saved_args.get("mamba_dt_max", 1e-1))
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
    # This makes "task = seed" deterministic across resets.
    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[task_seed],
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

    actor_critic = build_recurrent_policy(args, obs_shape, num_actions, device)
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

    # New pipeline switch (kept optional; default keeps old behavior)
    parser.add_argument(
        "--run_pipeline",
        action="store_true",
        default=False,
        help="Run the LIMIT_CYCLE_STUDY.md batch pipeline (per-task traces + pooled overlay + summary).",
    )
    parser.add_argument(
        "--run_pipeline_and_perturb",
        action="store_true",
        default=False,
        help="Run Step1 (--run_pipeline) and then Step2 (hidden perturb visuals) on the freshly created run_dir.",
    )
    parser.add_argument(
        "--postprocess_run_dir",
        type=str,
        default="",
        help="If set, skip rollout collection and (re)generate overlays for an existing run_dir from --run_pipeline.",
    )
    parser.add_argument(
        "--perturb_from_run_dir",
        type=str,
        default="",
        help="Step2: read an existing run_dir and generate clearer limit-cycle visuals by perturbing hidden state at a few laps (top seeds only).",
    )
    parser.add_argument(
        "--perturb_latest",
        action="store_true",
        default=False,
        help="Step2 convenience: use the latest completed run_dir under {run_root}/{env_name}/ (must contain overlays/pooled_pca_basis.npz).",
    )
    parser.add_argument(
        "--run_root",
        type=str,
        default="/root/backup/kinematics/dev_gru/limit_cycle_runs",
        help="Root output directory. Final run_dir = {run_root}/{env_name}/{run_id}.",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default="",
        help="Optional run_id folder name. If empty, use timestamp + ckpt step.",
    )
    parser.add_argument(
        "--task_seeds",
        type=str,
        default="",
        help="Optional comma-separated task seeds. If provided, overrides seed range selection.",
    )
    parser.add_argument("--T_total", type=int, default=1000, help="Total steps to collect per task (Mode A).")
    parser.add_argument("--tail_frac", type=float, default=0.2, help="Keep last tail_frac of steps as tail.")
    parser.add_argument(
        "--score_tail_steps",
        type=int,
        default=300,
        help="Tail window size for cycle scoring (separate from tail_frac slicing).",
    )
    parser.add_argument(
        "--overlay_center",
        type=str,
        default="per_task",
        choices=["none", "per_task", "global"],
        help="Centering for pooled PCA overlay.",
    )
    parser.add_argument("--overlay_top_k", type=int, default=5, help="Top-K tasks to show with legend in overlay.")
    parser.add_argument(
        "--overlay_topk_mode",
        type=str,
        default="pretty",
        choices=["pretty", "cycle_score"],
        help="How to pick the Top-K tasks: 'pretty' prefers low-kink + non-line-collapsed loops; 'cycle_score' is the old behavior.",
    )
    parser.add_argument(
        "--overlay_method",
        type=str,
        default="pooled_pca",
        choices=["pooled_pca", "procrustes"],
        help="Overlay style. 'procrustes' generates extra Procrustes-aligned overlay images for prettier results.",
    )
    parser.add_argument(
        "--procrustes_ref_seed",
        type=int,
        default=-1,
        help="Reference seed for Procrustes alignment. If -1, uses the best (lowest cycle_score) task.",
    )
    parser.add_argument(
        "--procrustes_allow_scaling",
        type=int,
        default=1,
        choices=[0, 1],
        help="Whether Procrustes is allowed to isotropically scale trajectories (1=yes, 0=no).",
    )
    parser.add_argument(
        "--procrustes_phase_align",
        type=int,
        default=1,
        choices=[0, 1],
        help="If 1, do phase-aligned (circular-shift) Procrustes in pooled-PCA 2D before overlay (recommended).",
    )

    # Speed controls for pipeline iteration
    parser.add_argument(
        "--save_full",
        type=int,
        default=1,
        choices=[0, 1],
        help="If 0, do not save trace_full.npz (faster). trace_tail.npz is still saved.",
    )
    parser.add_argument(
        "--plot_per_task",
        type=int,
        default=1,
        choices=[0, 1],
        help="If 0, do not save per-task plot_task_cycle.png (faster).",
    )
    parser.add_argument(
        "--max_seconds",
        type=float,
        default=0.0,
        help="If >0, stop collecting new tasks after this many seconds (still writes summary/overlays).",
    )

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
    # Note: step2 also uses deterministic; keep it shared.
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

    # === Step2 (hidden perturb visualization) ===
    parser.add_argument("--perturb_top_k", type=int, default=5, help="In step2, pick top-K seeds from run_dir.")
    parser.add_argument(
        "--perturb_pick_mode",
        type=str,
        default="",
        choices=["", "pretty", "cycle_score"],
        help="Override step1 overlay_topk_mode for selecting top seeds in step2. Empty uses the run_dir config.",
    )
    parser.add_argument("--perturb_loops", type=int, default=10, help="How many laps (loops) to consider in the tail segment.")
    parser.add_argument(
        "--perturb_laps",
        type=str,
        default="3,8",
        help="Comma-separated lap indices (1-based) where hidden perturbations are applied. If empty/invalid, two laps are chosen randomly.",
    )
    parser.add_argument("--perturb_n_variants", type=int, default=3, help="Number of perturbed trajectories per seed (in addition to baseline).")
    parser.add_argument(
        "--perturb_sigma_mult",
        type=float,
        default=2.0,
        help="Perturb strength multiplier: sigma_per_dim = sigma_mult * step_scale / sqrt(hidden_dim).",
    )
    parser.add_argument("--perturb_rng_seed", type=int, default=0, help="RNG seed for choosing laps (if needed) and perturb noise.")

    # Cycle detection / plotting
    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300, help="Tail window size for cycle scoring.")
    
    # Color scheme
    parser.add_argument(
        "--cycle_color",
        type=str,
        default="",
        help="Base color for limit cycle plots (hex code like #2E86AB). If empty, uses arch-based default or steel blue.",
    )
    parser.add_argument(
        "--arch_color_key",
        type=str,
        default="",
        choices=["", "gru", "rnn", "rnn_green", "mamba"],
        help="Select predefined architecture color: gru=#2E86AB, rnn=#A23B72, rnn_green=#2E8B57, mamba=#F18F01.",
    )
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

    # Step2 convenience: choose latest completed run_dir automatically.
    if bool(getattr(args, "perturb_latest", False)) and (not str(getattr(args, "perturb_from_run_dir", "")).strip()):
        args.perturb_from_run_dir = _find_latest_complete_run_dir(run_root=str(args.run_root), env_name=str(args.env_name))

    if str(getattr(args, "perturb_from_run_dir", "")).strip():
        out_dir = _run_hidden_perturb_visuals_from_run_dir(args)
        print(f"[perturb] outputs saved under: {out_dir}")
        return

    if str(getattr(args, "postprocess_run_dir", "")).strip():
        run_dir = _postprocess_existing_run_dir(args)
        print(f"[postprocess] overlays updated under: {os.path.join(run_dir, 'overlays')}")
        return

    if bool(getattr(args, "run_pipeline_and_perturb", False)):
        run_dir = run_limit_cycle_pipeline(args)
        print(f"[run_pipeline] outputs saved under: {run_dir}")
        args.perturb_from_run_dir = str(run_dir)
        out_dir = _run_hidden_perturb_visuals_from_run_dir(args)
        print(f"[perturb] outputs saved under: {out_dir}")
        return

    if bool(args.run_pipeline):
        run_dir = run_limit_cycle_pipeline(args)
        print(f"[run_pipeline] outputs saved under: {run_dir}")
        return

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
