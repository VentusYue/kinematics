import os
import sys
import argparse
import csv
import json
import time
import shutil
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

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


def build_gru_policy(args, obs_shape, num_actions, device):
    # Backward-compat shim: keep the name, but support multiple recurrent cores.
    recurrent_type = str(getattr(args, "recurrent_type", "gru"))
    base_kwargs = {
        "recurrent": True,
        "hidden_size": args.hidden_size,
        "recurrent_type": recurrent_type,
        # Mamba hyperparams (only used when recurrent_type == "mamba"; ignored otherwise)
        "mamba_d_state": int(getattr(args, "mamba_d_state", 4)),
        "mamba_d_conv": int(getattr(args, "mamba_d_conv", 4)),
        "mamba_n_layers": int(getattr(args, "mamba_n_layers", 1)),
        "mamba_dt_min": float(getattr(args, "mamba_dt_min", 1e-3)),
        "mamba_dt_max": float(getattr(args, "mamba_dt_max", 1e-1)),
    }
    actor_critic = Policy(obs_shape, num_actions, arch=args.arch, base_kwargs=base_kwargs)
    actor_critic.to(device)
    return actor_critic


def _policy_step_with_features(
    actor_critic: Policy,
    *,
    obs_in: torch.Tensor,
    rnn_h: torch.Tensor,
    masks: torch.Tensor,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Like Policy.act, but also returns actor_features.
    Returns: (action, next_rnn_h, actor_features)
    """
    value, actor_features, next_rnn_h = actor_critic.base(obs_in, rnn_h, masks)
    dist = actor_critic.dist(actor_features)
    action = dist.mode() if bool(deterministic) else dist.sample()
    return action, next_rnn_h, actor_features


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


def _upscale_nearest(rgb: np.ndarray, *, scale: int) -> np.ndarray:
    """
    Nearest-neighbor upscaling for presentation-quality PNGs.
    Keeps the original pixel values (no blur), just bigger.
    """
    s = int(scale)
    if s <= 1:
        return rgb
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return rgb
    return np.repeat(np.repeat(rgb, s, axis=0), s, axis=1)


def _write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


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


# Custom color palette for phase portrait (user-specified aesthetic colors)
# ==============================================================================
# Phase Portrait Color Schemes by Model Type
# ==============================================================================
# Each scheme: (tail_color, cycle_color, scheme_name)
# Default color palette (A): deep, saturated, high contrast.
# Use a lighter tint for the faint/tail traces, and a saturated color for the cycle ring.
# Requested defaults:
# - GRU: steel blue  #2E86AB
# - RNN: dark magenta #A23B72
# - Mamba: vivid orange #F18F01
# Plus: an additional green variant that pairs well with the palette.
COLOR_SCHEME_GRU = ("#9CC7D8", "#2E86AB", "steelblue")     # GRU: steel blue
COLOR_SCHEME_MAMBA = ("#F7C47A", "#F18F01", "orange")      # Mamba: vivid orange
COLOR_SCHEME_RNN_BLUE = ("#E3B0C9", "#A23B72", "magenta")  # RNN: dark magenta (kept var name for compatibility)
COLOR_SCHEME_RNN_GREEN = ("#A8D5BC", "#2E8B57", "green")   # RNN alt: sea green (paired)

def get_color_scheme(recurrent_type: str, variant: str = "default"):
    """Get (tail_color, cycle_color, scheme_name) based on model type."""
    rtype = str(recurrent_type).lower()
    if rtype == "gru":
        return COLOR_SCHEME_GRU
    elif rtype == "mamba":
        return COLOR_SCHEME_MAMBA
    elif rtype == "rnn":
        if variant == "green":
            return COLOR_SCHEME_RNN_GREEN
        return COLOR_SCHEME_RNN_BLUE  # default to blue
    else:
        return COLOR_SCHEME_RNN_BLUE  # fallback

# Legacy: keep for backward compatibility (not actively used anymore)
PHASE_PORTRAIT_COLORS = [
    "#9CC7D8",  # tail tint (steel blue)
    "#2E86AB",  # cycle (steel blue)
    "#F7C47A",  # tail tint (orange)
    "#F18F01",  # cycle (orange)
]


def _make_custom_cmap(colors: list[str], n_bins: int = 256):
    """Create a smooth colormap from a list of hex colors."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("custom", colors, N=n_bins)


def _split_into_trials(
    n_steps: int,
    trial_boundaries: list[int] | np.ndarray | None,
    *,
    tail_start: int,
) -> list[tuple[int, int, int]]:
    """
    Return list of (trial_index, start_tail, end_tail) segments in tail coordinates.
    trial_boundaries are global step indices (end-exclusive) in [0, n_steps].
    tail_start is global index for the first tail step (inclusive).
    """
    n_steps = int(n_steps)
    tail_start = int(max(0, min(tail_start, n_steps)))

    if trial_boundaries is None:
        # Single segment
        return [(0, 0, n_steps - tail_start)]

    b = np.asarray(trial_boundaries, dtype=np.int64).reshape(-1)
    b = b[np.isfinite(b)]
    b = np.unique(np.clip(b, 0, n_steps))
    # Ensure endpoints
    if b.size == 0 or b[0] != 0:
        b = np.concatenate([[0], b])
    if b[-1] != n_steps:
        b = np.concatenate([b, [n_steps]])

    segs: list[tuple[int, int, int]] = []
    trial_idx = 0
    for s_g, e_g in zip(b[:-1], b[1:]):
        s_g = int(s_g)
        e_g = int(e_g)
        if e_g <= s_g:
            continue
        # Intersect with tail window [tail_start, n_steps)
        s_tg = max(s_g, tail_start)
        e_tg = min(e_g, n_steps)
        if e_tg - s_tg < 2:
            trial_idx += 1
            continue
        segs.append((trial_idx, int(s_tg - tail_start), int(e_tg - tail_start)))
        trial_idx += 1
    return segs


def draw_phase_portrait(
    ax,
    Z2: np.ndarray,
    *,
    trial_boundaries: list[int] | np.ndarray | None = None,
    tail_start: int = 0,
    total_steps: int | None = None,
    seed: int = 0,
    lw_faint: float = 0.6,
    alpha_faint: float = 0.8,
    lw_ring: float = 1.6,
    alpha_ring: float = 0.9,
    ring_last_n_trials: int = 3,
    connect_resets: bool = True,
    reset_alpha_scale: float = 0.85,
    jitter_frac: float = 0.015,
    title: str = "",
    show_labels: bool = True,
    color_tail: str | None = None,
    color_cycle: str | None = None,
):
    """
    Phase portrait in the style user requested:
    - Background: thin lines (full tail frac traj), each trial with tiny jitter so they don't fully overlap.
      You can see many thin lines stacked to form a "thick ring" when zoomed out.
    - Foreground: one darker/thicker ring (the main trajectory).

    Colors can be overridden via color_tail and color_cycle parameters.
    """
    T = len(Z2)
    if T < 2:
        return

    # Use provided colors or fall back to legacy defaults
    tail_color = color_tail if color_tail else PHASE_PORTRAIT_COLORS[0]
    cycle_color = color_cycle if color_cycle else PHASE_PORTRAIT_COLORS[1]

    Z2 = Z2.astype(np.float32, copy=False)
    x_rng = float(np.ptp(Z2[:, 0])) + 1e-8
    y_rng = float(np.ptp(Z2[:, 1])) + 1e-8
    base_scale = float(max(x_rng, y_rng))
    jitter_scale = float(jitter_frac) * base_scale

    # Trial segments in tail coordinates.
    if total_steps is None:
        total_steps = int(tail_start) + int(T)
    segs = _split_into_trials(int(total_steps), trial_boundaries, tail_start=int(tail_start))
    if len(segs) == 0:
        segs = [(0, 0, T)]

    # 1) Background: thin multi-trial traces (full tail, with tiny jitter per trial)
    rng = np.random.default_rng(int(seed))
    trial_to_offset: dict[int, np.ndarray] = {}
    for (trial_id, _s, _e) in segs:
        if trial_id in trial_to_offset:
            continue
        ang = float(rng.uniform(0.0, 2 * np.pi))
        mag = float(rng.uniform(0.3, 1.0)) * jitter_scale
        trial_to_offset[trial_id] = np.array([np.cos(ang) * mag, np.sin(ang) * mag], dtype=np.float32)

    for (trial_id, s, e) in segs:
        s2 = int(max(int(s), 0))
        e2 = int(min(int(e), int(T)))
        if e2 - s2 < 2:
            continue
        Zs = Z2[s2:e2]
        if Zs.shape[0] < 2:
            continue
        off = trial_to_offset.get(trial_id, np.zeros((2,), dtype=np.float32))
        Zp = Zs + off.reshape(1, 2)
        ax.plot(Zp[:, 0], Zp[:, 1], color=tail_color, alpha=float(alpha_faint), lw=float(lw_faint), solid_capstyle="round")

    # Optional: draw reset "jump" connectors so thin traces match thick semantics.
    # This draws a segment between end of trial i and start of trial i+1 in tail coordinates.
    if bool(connect_resets) and len(segs) >= 2:
        for (trial_id_a, s_a, e_a), (trial_id_b, s_b, e_b) in zip(segs[:-1], segs[1:]):
            # Use last point of A and first point of B, each with its own jitter offset.
            ea = int(min(int(e_a), int(T))) - 1
            sb = int(max(int(s_b), 0))
            if ea < 0 or sb >= int(T):
                continue
            if ea == sb:
                continue
            off_a = trial_to_offset.get(trial_id_a, np.zeros((2,), dtype=np.float32))
            off_b = trial_to_offset.get(trial_id_b, np.zeros((2,), dtype=np.float32))
            p0 = Z2[ea] + off_a
            p1 = Z2[sb] + off_b
            ax.plot(
                [float(p0[0]), float(p1[0])],
                [float(p0[1]), float(p1[1])],
                color=tail_color,
                alpha=float(alpha_faint) * float(reset_alpha_scale),
                lw=float(lw_faint),
                solid_capstyle="round",
            )

    # 2) Foreground: the main "ring" (darker, thicker)
    #
    # IMPORTANT (bugfix):
    # Z2 often contains multiple episodes/trials inside the tail window.
    # If we plot Z2 as one polyline, matplotlib will connect the end of one episode
    # to the start of the next with an artificial "jump segment". Background traces
    # are already split by trial, so that jump segment incorrectly appears as
    # "only thick line, no thin lines".
    #
    # Fix: draw the ring *also split by trial*, and by default only show the
    # last N episodes to match the paper convention ("last 3 episodes").
    ring_last_n_trials = int(max(0, ring_last_n_trials))
    ring_segs = segs if ring_last_n_trials == 0 else segs[-ring_last_n_trials:]
    for (_trial_id, s, e) in ring_segs:
        s2 = int(max(int(s), 0))
        e2 = int(min(int(e), int(T)))
        if e2 - s2 < 2:
            continue
        Zr = Z2[s2:e2]
        if Zr.shape[0] < 2:
            continue
        ax.plot(
            Zr[:, 0],
            Zr[:, 1],
            color=cycle_color,
            alpha=float(alpha_ring),
            lw=float(lw_ring),
            solid_capstyle="round",
            zorder=3,
        )

    # Also connect ring segments across resets (so thick and thin both show the jump).
    if bool(connect_resets) and len(ring_segs) >= 2:
        for (_ta, _sa, ea), (_tb, sb, _eb) in zip(ring_segs[:-1], ring_segs[1:]):
            ea2 = int(min(int(ea), int(T))) - 1
            sb2 = int(max(int(sb), 0))
            if ea2 < 0 or sb2 >= int(T):
                continue
            if ea2 == sb2:
                continue
            p0 = Z2[ea2]
            p1 = Z2[sb2]
            ax.plot(
                [float(p0[0]), float(p1[0])],
                [float(p0[1]), float(p1[1])],
                color=cycle_color,
                alpha=float(alpha_ring) * float(reset_alpha_scale),
                lw=float(lw_ring),
                solid_capstyle="round",
                zorder=3,
            )

    # Removed axis labels and title per user request (clean plots, separate legend)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)


def plot_phase_portrait(
    *,
    out_png: str,
    Z_tail_2d: np.ndarray,
    evr2: tuple[float, float],
    title: str,
    trial_boundaries: list[int] | np.ndarray | None = None,
    tail_start: int = 0,
    total_steps: int | None = None,
    seed: int = 0,
    figsize: tuple[float, float] = (7, 6),
    show_legend: bool = True,
    color_tail: str | None = None,
    color_cycle: str | None = None,
    ring_last_n_trials: int = 3,
    connect_resets: bool = True,
):
    """
    Save a standalone phase portrait figure.
    - Background: thin jittered lines (tail trajectory)
    - Foreground: darker ring (cycle)
    """
    # Use provided colors or fall back to legacy defaults
    tail_c = color_tail if color_tail else PHASE_PORTRAIT_COLORS[0]
    cycle_c = color_cycle if color_cycle else PHASE_PORTRAIT_COLORS[1]

    fig, ax = plt.subplots(figsize=figsize)
    draw_phase_portrait(
        ax,
        Z_tail_2d,
        trial_boundaries=trial_boundaries,
        tail_start=int(tail_start),
        total_steps=total_steps,
        seed=int(seed),
        color_tail=tail_c,
        color_cycle=cycle_c,
        ring_last_n_trials=int(ring_last_n_trials),
        connect_resets=bool(connect_resets),
    )
    # Removed axis labels, title, and legend per user request (clean plots, separate legend)

    plt.tight_layout()
    plt.savefig(out_png, dpi=250, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def plot_traj_only(
    *,
    out_png: str,
    Z_tail_2d: np.ndarray,
    trial_boundaries: list[int] | np.ndarray | None = None,
    tail_start: int = 0,
    total_steps: int | None = None,
    seed: int = 0,
    figsize: tuple[float, float] = (7, 6),
    color_tail: str | None = None,
    color_cycle: str | None = None,
    ring_last_n_trials: int = 3,
    connect_resets: bool = True,
):
    """
    Save a minimal trajectory-only figure (no labels, no legend, no title, no grid).
    Just the thin lines background + darker ring.
    """
    fig, ax = plt.subplots(figsize=figsize)
    draw_phase_portrait(
        ax,
        Z_tail_2d,
        trial_boundaries=trial_boundaries,
        tail_start=int(tail_start),
        total_steps=total_steps,
        seed=int(seed),
        show_labels=False,
        color_tail=color_tail,
        color_cycle=color_cycle,
        ring_last_n_trials=int(ring_last_n_trials),
        connect_resets=bool(connect_resets),
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def save_phase_legend(
    *,
    out_png: str,
    tail_color: str,
    cycle_color: str,
    tail_frac: float,
    ring_last_n_trials: int = 3,
    lw_faint: float = 0.6,
    alpha_faint: float = 0.8,
    lw_ring: float = 1.6,
    alpha_ring: float = 0.9,
):
    """
    Save a standalone legend panel (for paper layouts).
    - thick line: last N episodes
    - thin line: tail trajectories (last tail_frac fraction of steps)
    """
    from matplotlib.lines import Line2D

    tail_pct = int(round(float(tail_frac) * 100.0))
    fig = plt.figure(figsize=(6.0, 1.0))
    ax = fig.add_subplot(111)
    ax.axis("off")

    handles = [
        Line2D([0], [0], color=cycle_color, lw=float(lw_ring), alpha=float(alpha_ring), label=f"last {int(ring_last_n_trials)} episodes"),
        Line2D([0], [0], color=tail_color, lw=float(lw_faint), alpha=float(alpha_faint), label=f"{tail_pct}% tail trajectories"),
    ]
    ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=True,
        fontsize=11,
        handlelength=3.0,
        columnspacing=1.5,
    )
    plt.tight_layout(pad=0.2)
    plt.savefig(out_png, dpi=250, facecolor="white", bbox_inches="tight")
    plt.close(fig)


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
        ac = build_gru_policy(args, obs_shape_local, num_actions, device)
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

    latent_mode = str(getattr(args, "latent", "state"))
    latent_dim = (
        int(actor_critic.recurrent_hidden_state_size)
        if latent_mode == "state"
        else int(getattr(args, "hidden_size", actor_critic.recurrent_hidden_state_size))
    )
    H = np.zeros((int(T_total), int(latent_dim)), dtype=np.float32)
    actions = np.zeros((int(T_total),), dtype=np.int64)
    rewards = np.zeros((int(T_total),), dtype=np.float32)
    dones = np.zeros((int(T_total),), dtype=np.int8)
    episode_id = np.zeros((int(T_total),), dtype=np.int64)
    trial_boundaries: list[int] = []

    cur_ep = 0
    for t in range(int(T_total)):
        with torch.no_grad():
            obs_in = attach_task_channel(obs, int(task_seed))
            action, rnn_h_next, actor_features = _policy_step_with_features(
                actor_critic,
                obs_in=obs_in,
                rnn_h=rnn_h,
                masks=masks,
                deterministic=bool(deterministic),
            )

        obs, reward, done, infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]

        # Store latent AFTER consuming obs_t (same semantics as old rnn_h capture).
        if latent_mode == "output":
            H[t] = _as_numpy(actor_features[0]).astype(np.float32, copy=False)
        else:
            H[t] = _as_numpy(rnn_h_next[0]).astype(np.float32, copy=False)
        rnn_h = rnn_h_next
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
    # Recurrent core selection (GRU/Mamba/RNN). Many older ckpts may not have this.
    a.recurrent_type = str(saved_args.get("recurrent_type", "gru"))
    # Mamba hyperparams (shape-critical for mamba checkpoints)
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
    latent_mode: str,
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

    latent_mode = str(latent_mode)
    latent_dim = (
        int(actor_critic.recurrent_hidden_state_size)
        if latent_mode == "state"
        else int(getattr(actor_critic.base, "output_size", actor_critic.recurrent_hidden_state_size))
    )
    H = np.zeros((int(T_total), int(latent_dim)), dtype=np.float32)
    actions = np.zeros((int(T_total),), dtype=np.int64)
    rewards = np.zeros((int(T_total),), dtype=np.float32)
    dones = np.zeros((int(T_total),), dtype=np.int8)
    episode_id = np.zeros((int(T_total),), dtype=np.int64)
    trial_boundaries: list[int] = []

    cur_ep = 0
    with torch.inference_mode():
        for t in range(int(T_total)):
            obs_in = attach_task_channel(obs, int(task_seed))
            action, rnn_h_next, actor_features = _policy_step_with_features(
                actor_critic,
                obs_in=obs_in,
                rnn_h=rnn_h,
                masks=masks,
                deterministic=bool(deterministic),
            )

            obs, reward, done, infos = envs.step(action)
            if isinstance(obs, tuple):
                obs = obs[0]

            if latent_mode == "output":
                H[t] = _as_numpy(actor_features[0]).astype(np.float32, copy=False)
            else:
                H[t] = _as_numpy(rnn_h_next[0]).astype(np.float32, copy=False)
            rnn_h = rnn_h_next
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
    }


def _plot_task_cycle(
    *,
    out_png: str,
    Z_tail_2d: np.ndarray,
    evr2: tuple[float, float],
    title: str,
    color: str = "blue",
):
    """Plot single task cycle without labels, title, or legend (clean plot for paper)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    draw_trajectory_overlap(ax, Z_tail_2d, color=color, lw=1.0, alpha=0.15)
    ax.scatter(Z_tail_2d[0, 0], Z_tail_2d[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
    ax.scatter(Z_tail_2d[-1, 0], Z_tail_2d[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3)
    # No axis labels, title, or legend per user request
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def run_limit_cycle_pipeline(args) -> str:
    """
    Implements the minimal "new pipeline" described in LIMIT_CYCLE_STUDY.md,
    but intentionally keeps complexity low and stays in a single file.
    """
    device = torch.device(args.device)

    run_root = _ensure_dir(str(args.run_root))
    run_id = str(args.run_id) if str(getattr(args, "run_id", "")).strip() else _run_id_default(ckpt_path=args.ckpt_path)
    # New convention: limit_cycle_runs/{recurrent_type}/{env_name}/{run_id}/...
    arch_dir = str(getattr(args, "recurrent_type", "gru"))
    run_dir = _ensure_dir(os.path.join(run_root, arch_dir, args.env_name, run_id))
    tasks_dir = _ensure_dir(os.path.join(run_dir, "tasks"))
    overlays_dir = _ensure_dir(os.path.join(run_dir, "overlays"))

    # Per-experiment legend panel (saved once per run directory).
    recurrent_type = str(getattr(args, "recurrent_type", "gru"))
    scheme = get_color_scheme(recurrent_type)
    save_phase_legend(
        out_png=os.path.join(run_dir, "legend.png"),
        tail_color=str(scheme[0]),
        cycle_color=str(scheme[1]),
        tail_frac=float(getattr(args, "tail_frac", 0.2)),
        ring_last_n_trials=3,
    )
    if recurrent_type == "rnn":
        scheme_g = get_color_scheme("rnn", variant="green")
        save_phase_legend(
            out_png=os.path.join(run_dir, "legend_green.png"),
            tail_color=str(scheme_g[0]),
            cycle_color=str(scheme_g[1]),
            tail_frac=float(getattr(args, "tail_frac", 0.2)),
            ring_last_n_trials=3,
        )

    # Per-experiment legend panel (one file per run).
    recurrent_type = str(getattr(args, "recurrent_type", "gru"))
    color_scheme = get_color_scheme(recurrent_type)
    save_phase_legend(
        out_png=os.path.join(run_dir, "legend.png"),
        tail_color=str(color_scheme[0]),
        cycle_color=str(color_scheme[1]),
        tail_frac=float(getattr(args, "tail_frac", 0.2)),
        ring_last_n_trials=3,
    )
    if recurrent_type == "rnn":
        color_scheme_green = get_color_scheme("rnn", variant="green")
        save_phase_legend(
            out_png=os.path.join(run_dir, "legend_green.png"),
            tail_color=str(color_scheme_green[0]),
            cycle_color=str(color_scheme_green[1]),
            tail_frac=float(getattr(args, "tail_frac", 0.2)),
            ring_last_n_trials=3,
        )

    # Mirror "old" behavior: prefer ckpt-saved flags when present.
    ckpt = torch.load(args.ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    meta_attach_cli = bool(args.meta_attach_task_id)
    if "meta_attach_task_id" in saved_args:
        args.meta_attach_task_id = bool(saved_args["meta_attach_task_id"])
    if "recurrent_type" in saved_args:
        args.recurrent_type = str(saved_args["recurrent_type"])
    # Mamba hyperparams are shape-critical; only apply when provided in ckpt args.
    for k in ("mamba_d_state", "mamba_d_conv", "mamba_n_layers", "mamba_dt_min", "mamba_dt_max"):
        if k in saved_args:
            setattr(args, k, saved_args[k])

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
        ac = build_gru_policy(policy_args, obs_shape_local, num_actions, device)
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
            "recurrent_type": str(getattr(args, "recurrent_type", "gru")),
            "latent": str(getattr(args, "latent", "state")),
            "mamba_d_state": int(getattr(args, "mamba_d_state", 4)),
            "mamba_d_conv": int(getattr(args, "mamba_d_conv", 4)),
            "mamba_n_layers": int(getattr(args, "mamba_n_layers", 1)),
            "mamba_dt_min": float(getattr(args, "mamba_dt_min", 1e-3)),
            "mamba_dt_max": float(getattr(args, "mamba_dt_max", 1e-1)),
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
                latent_mode=str(getattr(args, "latent", "state")),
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

            recurrent_type = str(getattr(args, "recurrent_type", "gru"))
            name_tag = f"{str(args.env_name)}-{recurrent_type}-seed{int(seed)}"

            # Save env frame at "highest resolution" for presentation.
            # Procgen observations are natively 64x64; we keep a raw copy and also save
            # an upscaled (nearest neighbor) version as the default `env.png`.
            env_raw = trace["env_frame_rgb"]
            env_up = _upscale_nearest(env_raw, scale=int(getattr(args, "env_upscale", 8)))

            env_raw_path = os.path.join(task_dir, "env_raw.png")
            plt.imsave(env_raw_path, env_raw)

            env_path = os.path.join(task_dir, "env.png")
            plt.imsave(env_path, env_up)
            try:
                shutil.copyfile(env_path, os.path.join(task_dir, f"env_{name_tag}.png"))
                shutil.copyfile(env_raw_path, os.path.join(task_dir, f"env_raw_{name_tag}.png"))
            except Exception:
                pass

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
            if int(getattr(args, "plot_per_task", 1)) != 0:
                pca_task = PCA(n_components=2)
                Z2 = pca_task.fit_transform(H_tail)
                evr = pca_task.explained_variance_ratio_
                _plot_task_cycle(
                    out_png=os.path.join(task_dir, "plot_task_cycle.png"),
                    Z_tail_2d=Z2,
                    evr2=(float(evr[0]), float(evr[1])),
                    title=f"task seed={int(seed)} | cycle_score={metrics['cycle_score']:.3f} | period={metrics['period']}",
                )
                # Also save clean phase portrait with model-specific colors
                color_scheme = get_color_scheme(recurrent_type)
                phase_path = os.path.join(task_dir, "phase_portrait.png")
                plot_phase_portrait(
                    out_png=phase_path,
                    Z_tail_2d=Z2,
                    evr2=(float(evr[0]), float(evr[1])),
                    title=f"seed={int(seed)} | period={metrics['period']} | cycles={metrics['tail_steps']/max(1, metrics['period']):.1f}",
                    trial_boundaries=trace.get("trial_boundaries", []),
                    tail_start=int(metrics["T_collected"]) - int(metrics["tail_steps"]),
                    total_steps=int(metrics["T_collected"]),
                    seed=int(seed),
                    color_tail=color_scheme[0],
                    color_cycle=color_scheme[1],
                    ring_last_n_trials=3,
                )
                try:
                    shutil.copyfile(phase_path, os.path.join(task_dir, f"phase_{name_tag}.png"))
                except Exception:
                    pass
                # For RNN: also generate green version
                if recurrent_type == "rnn":
                    color_scheme_green = get_color_scheme("rnn", variant="green")
                    phase_g_path = os.path.join(task_dir, "phase_portrait_green.png")
                    plot_phase_portrait(
                        out_png=phase_g_path,
                        Z_tail_2d=Z2,
                        evr2=(float(evr[0]), float(evr[1])),
                        title=f"seed={int(seed)} | period={metrics['period']} | cycles={metrics['tail_steps']/max(1, metrics['period']):.1f}",
                        trial_boundaries=trace.get("trial_boundaries", []),
                        tail_start=int(metrics["T_collected"]) - int(metrics["tail_steps"]),
                        total_steps=int(metrics["T_collected"]),
                        seed=int(seed),
                        color_tail=color_scheme_green[0],
                        color_cycle=color_scheme_green[1],
                        ring_last_n_trials=3,
                    )
                    try:
                        shutil.copyfile(phase_g_path, os.path.join(task_dir, f"phase_{name_tag}_green.png"))
                    except Exception:
                        pass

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
    alpha: float,
    lw: float,
    # Removed: title, xlabel, ylabel, legend, legend_fontsize, legend_title (per user request)
) -> None:
    """Plot overlay without labels, title, or legend (clean plot for paper)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(metas):
        Z = m["Z2"]
        color = cmap(i % 20)
        draw_trajectory_overlap(ax, Z[:, :2], color=color, lw=float(lw), alpha=float(alpha))
    # No axis labels, title, or legend per user request
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def _turning_angle_stats(Z2: np.ndarray) -> dict:
    """
    "Visual smoothness" proxy in 2D:
    - compute turning angles between consecutive velocity vectors
    - report mean and p95 (smaller p95 => fewer sharp kinks)
    """
    if Z2.ndim != 2 or Z2.shape[0] < 4 or Z2.shape[1] != 2:
        return {"turn_mean": float("inf"), "turn_p95": float("inf"), "turn_p50": float("inf")}
    V = np.diff(Z2, axis=0)
    n = np.linalg.norm(V, axis=1)
    good = n > 1e-8
    if int(np.sum(good)) < 3:
        return {"turn_mean": float("inf"), "turn_p95": float("inf"), "turn_p50": float("inf")}
    Vn = V[good] / n[good][:, None]
    dots = np.sum(Vn[1:] * Vn[:-1], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    ang = np.arccos(dots)  # radians, in [0, pi]
    return {
        "turn_mean": float(np.mean(ang)),
        "turn_p50": float(np.percentile(ang, 50)),
        "turn_p95": float(np.percentile(ang, 95)),
    }


def _bbox_area(Z2: np.ndarray) -> float:
    """
    Compute bounding box area in 2D.
    Smaller area = more compact cycle = visually better for limit cycle display.
    """
    if Z2.ndim != 2 or Z2.shape[0] < 2 or Z2.shape[1] != 2:
        return float("inf")
    xmin, xmax = float(Z2[:, 0].min()), float(Z2[:, 0].max())
    ymin, ymax = float(Z2[:, 1].min()), float(Z2[:, 1].max())
    return (xmax - xmin) * (ymax - ymin)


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
    - mode='pretty': human-facing visual standard based on user feedback:
    
        Key insight from user observation: **Good limit cycles** are characterized by:
        1) **Many loop passes** (short period → more cycles → darker overlap → better visual)
           e.g., period=20 with tail=200 gives 10 cycles, much better than period=100 (2 cycles)
        2) **Quadrilateral-like shape** (fewer sharp turns/angles)
        3) **Stable** (low drift, consistent periodicity)
        
        The user explicitly identified seeds like 322 (period=21), 80 (period=20), 61 (period=19)
        as excellent because they show many overlapping loops.
        
        Priority order (updated based on user feedback):
        1) Must be cycle-like (cycle_score <= close_factor) when possible
        2) **PRIMARY**: More cycles per tail (shorter period → more passes → darker overlap)
        3) **SECONDARY**: High dominant_freq_ratio (cleaner single-frequency periodicity)
        4) **TERTIARY**: Low tail_drift (stable, not drifting)
        5) Low closure_error (closes back on itself)
        6) cycle_score as final tie-breaker
        
        REMOVED: bbox_area and isotropy_ratio filters that incorrectly penalized compact cycles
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

    def _period(m: dict) -> int:
        try:
            p = int(m.get("metrics", {}).get("period", -1))
            return p if p > 0 else 9999
        except Exception:
            return 9999

    def _tail_steps(m: dict) -> int:
        try:
            return int(m.get("metrics", {}).get("tail_steps", 200))
        except Exception:
            return 200

    def _dfr(m: dict) -> float:
        """Get dominant_freq_ratio from metrics (higher = cleaner periodicity)."""
        try:
            return float(m.get("metrics", {}).get("dominant_freq_ratio", 0.0))
        except Exception:
            return 0.0

    if mode == "cycle_score":
        sorted_meta = sorted(metas, key=_cs)
        return sorted_meta[: min(k, len(sorted_meta))], min(k, len(sorted_meta))

    # pretty mode (updated based on user feedback)
    # Prefer tasks that are cycle-like under the scoring threshold.
    # REMOVED: isotropy filter that was incorrectly excluding good compact cycles
    good = [
        m for m in metas 
        if np.isfinite(_cs(m)) 
        and (_cs(m) <= float(close_factor))
    ]
    rest = [m for m in metas if m not in good]

    def _pretty_key(m: dict) -> tuple:
        # Key insight from user: more cycles per tail = better visual limit cycle
        # cycles_per_tail = tail_steps / period
        # We want this HIGH, so use negative or reciprocal as penalty
        period = _period(m)
        tail_steps = _tail_steps(m)
        cycles_per_tail = tail_steps / max(1, period)
        
        # PRIMARY: Penalty for fewer cycles (lower cycles_per_tail → higher penalty)
        # A cycle with 10 passes (period=20, tail=200) should beat one with 2 passes (period=100)
        # Use reciprocal so that more cycles = lower penalty = higher priority
        cycles_penalty = 1.0 / max(0.1, cycles_per_tail)
        
        # SECONDARY: Prefer high dominant_freq_ratio (cleaner single-frequency = better shape)
        # Invert so higher ratio = lower penalty = higher priority
        dfr = _dfr(m)
        freq_penalty = 1.0 / max(0.01, dfr) if dfr > 0 else 100.0
        
        # TERTIARY: Low tail_drift (stable)
        td = _td(m)
        
        # Then: closure_error, cycle_score
        cl = _cl(m)
        cs = _cs(m)
        
        # Sort order: cycles_penalty (primary), freq_penalty (secondary), 
        # tail_drift (tertiary), closure_error, cycle_score
        return (cycles_penalty, freq_penalty, td, cl, cs)

    good_sorted = sorted(good, key=_pretty_key)
    picked = good_sorted[: min(k, len(good_sorted))]
    if len(picked) < k:
        # Fallback-fill with best by same criteria among remaining.
        rest_sorted = sorted(rest, key=_pretty_key)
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
        X = (m["H_tail"] - m["center_mean"]).astype(np.float32, copy=False)
        Z = (X - mean_) @ comps.T
        Z2 = Z[:, :2].astype(np.float32, copy=False)
        visual = _turning_angle_stats(Z2)
        visual["isotropy_ratio"] = float(_shape_isotropy_ratio(Z2))
        visual["bbox_area"] = float(_bbox_area(Z2))
        
        # Compute cycles_per_tail for label display (key metric per user feedback)
        period = int(m["metrics"].get("period", -1)) if m["metrics"].get("period", -1) > 0 else 9999
        tail_steps = int(m["metrics"].get("tail_steps", 200))
        cycles_per_tail = tail_steps / max(1, period)
        
        # Get dominant_freq_ratio (cleaner = more quadrilateral-like)
        dfr = float(m["metrics"].get("dominant_freq_ratio", 0.0))
        
        pooled_metas.append(
            {
                "seed": int(m["seed"]),
                "metrics": m["metrics"],
                "status": str(m.get("status", "ok")),
                "Z2": Z2,
                "visual": visual,
                "label": (
                    f"seed={int(m['seed'])} "
                    f"per={period} "
                    f"cyc={cycles_per_tail:.1f} "
                    f"dfr={dfr:.2f}"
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

    # 1) Pooled PCA overlays (clean plots without labels/title/legend)
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, "overlay_all_tasks_pooled_pca.png"),
        metas=pooled_metas,
        alpha=0.12,
        lw=1.0,
    )
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"overlay_top{len(pooled_top)}_tasks.png"),
        metas=pooled_top,
        alpha=0.18,
        lw=1.2,
    )

    # Save legend only (pooled PCA top-K)
    fig_leg = plt.figure(figsize=(8, max(2.0, 0.25 * len(pooled_top))))
    handles = []
    labels = []
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(pooled_top):
        (h,) = plt.plot([], [], color=cmap(i % 20), lw=3)
        handles.append(h)
        labels.append(m["label"])
    fig_leg.legend(handles, labels, loc="center", fontsize=8)
    fig_leg.tight_layout()
    plt.savefig(os.path.join(overlays_dir, "legend.png"), dpi=250, bbox_inches="tight")
    plt.close(fig_leg)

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
        out_png=os.path.join(overlays_dir, "overlay_all_tasks_procrustes.png"),
        metas=pro_metas,
        alpha=0.12,
        lw=1.0,
    )
    _plot_overlay_from_Z(
        out_png=os.path.join(overlays_dir, f"overlay_top{len(pro_top)}_tasks_procrustes.png"),
        metas=pro_top,
        alpha=0.18,
        lw=1.2,
    )

    # Side-by-side comparison (top-K): pooled PCA vs Procrustes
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
        # No title, legend, or axis labels per user request
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
    # No suptitle per user request
    plt.tight_layout()
    plt.savefig(os.path.join(overlays_dir, f"overlay_top{len(pooled_top)}_compare_pooled_vs_procrustes.png"), dpi=250)
    plt.close(fig)

    # Save alignment params/errors
    _write_csv(
        os.path.join(overlays_dir, "procrustes_alignment.csv"),
        align_rows,
        ["seed", "ref_seed", "rmse", "scale", "R00", "R01", "R10", "R11", "t0", "t1", "phase_shift", "reverse"],
    )

    # Quick error bar plot (sorted by rmse)
    try:
        rows_sorted = sorted(align_rows, key=lambda r: float(r["rmse"]))
        fig, ax = plt.subplots(figsize=(10, 4))
        xs = np.arange(len(rows_sorted))
        ys = np.array([float(r["rmse"]) for r in rows_sorted], dtype=np.float32)
        labels = [str(int(r["seed"])) for r in rows_sorted]
        ax.bar(xs, ys, color="gray", alpha=0.8)
        ax.set_title(f"Procrustes RMSE to ref seed {ref_seed} | env={env_name}")
        ax.set_ylabel("RMSE (in pooled-PCA 2D units)")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(overlays_dir, "procrustes_rmse.png"), dpi=250)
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

    # Ensure legend exists for this run_dir as well (postprocess mode).
    recurrent_type_cfg = str(cfg.get("recurrent_type", "gru"))
    scheme = get_color_scheme(recurrent_type_cfg)
    save_phase_legend(
        out_png=os.path.join(run_dir, "legend.png"),
        tail_color=str(scheme[0]),
        cycle_color=str(scheme[1]),
        tail_frac=float(cfg.get("tail_frac", 0.2)),
        ring_last_n_trials=3,
    )
    if recurrent_type_cfg == "rnn":
        scheme_g = get_color_scheme("rnn", variant="green")
        save_phase_legend(
            out_png=os.path.join(run_dir, "legend_green.png"),
            tail_color=str(scheme_g[0]),
            cycle_color=str(scheme_g[1]),
            tail_frac=float(cfg.get("tail_frac", 0.2)),
            ring_last_n_trials=3,
        )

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
        full_npz = os.path.join(task_dir, "trace_full.npz")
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

        # Regenerate per-task phase portrait using the new style (overlap + last-3-trials highlight).
        try:
            trial_boundaries = []
            T_collected = int(metrics.get("T_collected", H_tail.shape[0]))
            tail_steps_here = int(metrics.get("tail_steps", H_tail.shape[0]))
            tail_start_here = int(T_collected - tail_steps_here)
            if os.path.exists(full_npz):
                d_full = np.load(full_npz, allow_pickle=False)
                if "trial_boundaries" in d_full:
                    trial_boundaries = d_full["trial_boundaries"].astype(np.int64, copy=False).tolist()
            # PCA per task (tail) for phase portrait
            pca_task = PCA(n_components=2)
            Z2 = pca_task.fit_transform(H_tail)
            evr = pca_task.explained_variance_ratio_
            # Get model-specific colors from config
            recurrent_type = str(cfg.get("recurrent_type", "gru"))
            color_scheme = get_color_scheme(recurrent_type)
            name_tag = f"{env_name}-{recurrent_type}-seed{int(seed)}"
            phase_path = os.path.join(task_dir, "phase_portrait.png")
            plot_phase_portrait(
                out_png=phase_path,
                Z_tail_2d=Z2,
                evr2=(float(evr[0]), float(evr[1])),
                title=f"seed={int(seed)} | period={int(metrics.get('period', -1))} | cycles={float(metrics.get('tail_steps', tail_steps_here))/max(1, int(metrics.get('period', 1))):.1f}",
                trial_boundaries=trial_boundaries,
                tail_start=int(tail_start_here),
                total_steps=int(T_collected),
                seed=int(seed),
                color_tail=color_scheme[0],
                color_cycle=color_scheme[1],
                ring_last_n_trials=3,
                connect_resets=True,
            )
            try:
                shutil.copyfile(phase_path, os.path.join(task_dir, f"phase_{name_tag}.png"))
            except Exception:
                pass
            # For RNN: also generate green version
            if recurrent_type == "rnn":
                color_scheme_green = get_color_scheme("rnn", variant="green")
                phase_g_path = os.path.join(task_dir, "phase_portrait_green.png")
                plot_phase_portrait(
                    out_png=phase_g_path,
                    Z_tail_2d=Z2,
                    evr2=(float(evr[0]), float(evr[1])),
                    title=f"seed={int(seed)} | period={int(metrics.get('period', -1))} | cycles={float(metrics.get('tail_steps', tail_steps_here))/max(1, int(metrics.get('period', 1))):.1f}",
                    trial_boundaries=trial_boundaries,
                    tail_start=int(tail_start_here),
                    total_steps=int(T_collected),
                    seed=int(seed),
                    color_tail=color_scheme_green[0],
                    color_cycle=color_scheme_green[1],
                    ring_last_n_trials=3,
                    connect_resets=True,
                )
                try:
                    shutil.copyfile(phase_g_path, os.path.join(task_dir, f"phase_{name_tag}_green.png"))
                except Exception:
                    pass
        except Exception:
            pass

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

    actor_critic = build_gru_policy(args, obs_shape, num_actions, device)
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
    parser.add_argument(
        "--recurrent_type",
        type=str,
        default="gru",
        choices=["gru", "mamba", "rnn"],
        help="Recurrent core type (affects both model reconstruction and output folder under run_root).",
    )
    parser.add_argument(
        "--latent",
        type=str,
        default="state",
        choices=["state", "output"],
        help="Which latent to record for cycle analysis: 'state' uses recurrent state hxs; 'output' uses actor_features (d_model).",
    )
    # Mamba hyperparams (only used when --recurrent_type=mamba; important for ckpt shape matching)
    parser.add_argument("--mamba_d_state", type=int, default=4)
    parser.add_argument("--mamba_d_conv", type=int, default=4)
    parser.add_argument("--mamba_n_layers", type=int, default=1)
    parser.add_argument("--mamba_dt_min", type=float, default=1e-3)
    parser.add_argument("--mamba_dt_max", type=float, default=1e-1)

    # New pipeline switch (kept optional; default keeps old behavior)
    parser.add_argument(
        "--run_pipeline",
        action="store_true",
        default=False,
        help="Run the LIMIT_CYCLE_STUDY.md batch pipeline (per-task traces + pooled overlay + summary).",
    )
    parser.add_argument(
        "--postprocess_run_dir",
        type=str,
        default="",
        help="If set, skip rollout collection and (re)generate overlays for an existing run_dir from --run_pipeline.",
    )
    parser.add_argument(
        "--run_root",
        type=str,
        default="/root/backup/kinematics/dev_gru_claude/limit_cycle_runs",
        help="Root output directory. Final run_dir = {run_root}/{recurrent_type}/{env_name}/{run_id}.",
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
        "--env_upscale",
        type=int,
        default=8,
        help="Upscale factor for saved env.png (nearest neighbor). Raw 64x64 is also saved as env_raw.png.",
    )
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

    # Cycle detection / plotting
    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300, help="Tail window size for cycle scoring.")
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

    if str(getattr(args, "postprocess_run_dir", "")).strip():
        run_dir = _postprocess_existing_run_dir(args)
        print(f"[postprocess] overlays updated under: {os.path.join(run_dir, 'overlays')}")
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

        # Plot with FIXED color + LOW alpha (clean plot: no labels, title, or legend)
        if pca_dim == 2:
            fig, ax = plt.subplots(figsize=(7, 6))
            draw_trajectory_overlap(ax, Z[:, :2], color="blue", lw=1.0, alpha=0.15)
            ax.scatter(Z[0, 0], Z[0, 1], s=30, c="lime", edgecolors="k", linewidths=0.5, zorder=3)
            ax.scatter(Z[-1, 0], Z[-1, 1], s=30, c="red", edgecolors="k", linewidths=0.5, zorder=3)
            # No axis labels, title, or legend per user request
            ax.grid(True, alpha=0.3)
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
                # No axis labels or title per user request
                ax.grid(True, alpha=0.3)
            # No suptitle per user request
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
