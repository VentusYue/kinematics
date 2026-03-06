#!/usr/bin/env python3
"""
Generate cross-architecture comparison panels for the same task/seed.

Layout: 4-column panel
  - Col 0: Environment image (upscaled)
  - Col 1: RNN phase plot
  - Col 2: GRU phase plot
  - Col 3: Mamba phase plot

Targets:
  - jumper seed 240
  - heist seed 10
  - heist seed 44
  - maze seed 259

Usage:
  conda run -n ede python plot_cross_arch_comparison.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ARCHES = ("rnn", "gru", "mamba")
ARCH_LABELS = {"rnn": "RNN", "gru": "GRU", "mamba": "Mamba"}

# Color schemes per architecture
COLOR_SCHEME_GRU = ("#9CC7D8", "#2E86AB")  # tail, cycle
COLOR_SCHEME_MAMBA = ("#F7C47A", "#F18F01")  # tail, cycle
COLOR_SCHEME_RNN = ("#E3B0C9", "#A23B72")  # tail, cycle


def _resolve_font_family(requested: str) -> str:
    req = str(requested).strip()
    if not req:
        return "DejaVu Sans"
    try:
        name_map = {f.name.lower(): f.name for f in font_manager.fontManager.ttflist}
        return name_map.get(req.lower(), "DejaVu Sans")
    except Exception:
        return req


def _get_color_scheme(arch: str) -> tuple[str, str]:
    a = str(arch).lower()
    if a == "gru":
        return COLOR_SCHEME_GRU
    if a == "mamba":
        return COLOR_SCHEME_MAMBA
    return COLOR_SCHEME_RNN


def _find_latest_run_dir(limit_cycle_runs: Path, arch: str, env: str) -> Path | None:
    """Pick most recent run under limit_cycle_runs/<arch>/<env>/<timestamp>_step."""
    base = limit_cycle_runs / arch / env
    if not base.exists() or not base.is_dir():
        return None
    dirs = [d for d in base.iterdir() if d.is_dir()]
    if not dirs:
        return None
    step_dirs = [d for d in dirs if d.name.endswith("_step")]
    return max(step_dirs or dirs, key=lambda d: d.name)


def _pca_2d(X: np.ndarray) -> np.ndarray:
    """Simple PCA to 2D via SVD. X: [T, D] -> [T, 2]."""
    X = np.asarray(X, dtype=np.float32)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:2].T
    return Xc @ W


def _parse_metrics_from_trace_tail_npz(npz_path: Path) -> dict:
    try:
        with np.load(npz_path, allow_pickle=True) as d:
            if "metrics" in d:
                m = d["metrics"]
                m0 = m.tolist() if isinstance(m, np.ndarray) else m
                if isinstance(m0, (bytes, bytearray)):
                    m0 = m0.decode("utf-8", errors="ignore")
                if isinstance(m0, str):
                    return json.loads(m0)
    except Exception:
        pass
    return {}


def _split_into_trials(
    n_steps: int,
    trial_boundaries: list[int] | np.ndarray | None,
    *,
    tail_start: int,
) -> list[tuple[int, int, int]]:
    """Return list of (trial_index, start_tail, end_tail) segments."""
    n_steps = int(n_steps)
    tail_start = int(max(0, min(tail_start, n_steps)))

    if trial_boundaries is None:
        return [(0, 0, n_steps - tail_start)]

    b = np.asarray(trial_boundaries, dtype=np.int64).reshape(-1)
    b = b[np.isfinite(b)]
    b = np.unique(np.clip(b, 0, n_steps))
    if b.size == 0 or b[0] != 0:
        b = np.concatenate([[0], b])
    if b[-1] != n_steps:
        b = np.concatenate([b, [n_steps]])

    segs: list[tuple[int, int, int]] = []
    trial_idx = 0
    for s_g, e_g in zip(b[:-1], b[1:]):
        s_g, e_g = int(s_g), int(e_g)
        if e_g <= s_g:
            continue
        s_tg = max(s_g, tail_start)
        e_tg = min(e_g, n_steps)
        if e_tg - s_tg < 2:
            trial_idx += 1
            continue
        segs.append((trial_idx, int(s_tg - tail_start), int(e_tg - tail_start)))
        trial_idx += 1
    return segs


def _format_tick(v: float) -> str:
    av = abs(float(v))
    if av >= 10:
        return f"{v:.0f}"
    if av >= 1:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _get_uniform_grid_ticks(vmin: float, vmax: float, *, nbins: int = 5) -> list[float]:
    loc = mticker.MaxNLocator(nbins=int(nbins), integer=False, min_n_ticks=3)
    ticks = [float(t) for t in loc.tick_values(float(vmin), float(vmax))]
    ticks_in = [t for t in ticks if float(vmin) <= t <= float(vmax)]
    if len(ticks_in) >= 2:
        return ticks_in
    return [float(vmin), float(vmax)]


def _style_phase_axes(
    ax: plt.Axes,
    *,
    fontname: str,
    tick_labelsize: int,
    tail_color: str,
    cycle_color: str,
    show_legend: bool,
    legend_fontsize: int,
) -> None:
    ax.set_aspect("equal", adjustable="datalim")

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    xticks = _get_uniform_grid_ticks(xmin, xmax, nbins=4)
    yticks = _get_uniform_grid_ticks(ymin, ymax, nbins=4)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.tick_params(axis="both", which="major", direction="in", pad=1, length=3, width=0.8)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.grid(True, which="major", alpha=0.22, linewidth=0.8)
    ax.minorticks_off()

    def _pick_center_two(ts: list[float], *, vmin: float, vmax: float) -> list[float]:
        ts2 = sorted({float(t) for t in ts})
        if not ts2:
            return []
        in_range = lambda v: float(vmin) <= float(v) <= float(vmax)
        has0 = in_range(0.0)
        if has0:
            others = [t for t in ts2 if abs(t) > 1e-9 and in_range(t)]
            if others:
                t1 = min(others, key=lambda t: abs(t))
                return [0.0, float(t1)]
            return [0.0]
        mid = 0.5 * (float(vmin) + float(vmax))
        ts_in = [t for t in ts2 if in_range(t)]
        ts_in.sort(key=lambda t: abs(t - mid))
        return ts_in[:2]

    x_lbls = _pick_center_two(list(xticks), vmin=float(xmin), vmax=float(xmax))
    y_lbls = _pick_center_two(list(yticks), vmin=float(ymin), vmax=float(ymax))

    for xv in x_lbls:
        ax.text(
            float(xv), 0.02, _format_tick(float(xv)),
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=int(tick_labelsize), fontname=fontname, color="black",
        )

    for yv in y_lbls:
        ax.text(
            0.02, float(yv), _format_tick(float(yv)),
            transform=ax.get_yaxis_transform(),
            ha="left", va="center",
            fontsize=int(tick_labelsize), fontname=fontname, color="black",
        )

    ax.text(0.985, 0.02, "pc1", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=tick_labelsize, fontname=fontname, fontweight="normal", color="black")
    ax.text(0.02, 0.985, "pc2", transform=ax.transAxes, ha="left", va="top",
            fontsize=tick_labelsize, fontname=fontname, fontweight="normal", color="black")

    if show_legend:
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=cycle_color, lw=2.2, alpha=0.95),
            Line2D([0], [0], color=tail_color, lw=0.9, alpha=0.45),
        ]
        labels = ["last 3 episodes", "20% tail"]
        ax.legend(handles, labels, loc="upper right", frameon=True, framealpha=0.9,
                  fontsize=int(legend_fontsize), handlelength=1.6, borderpad=0.3, labelspacing=0.2)


def _draw_phase_like_original(
    ax: plt.Axes,
    *,
    Z2: np.ndarray,
    trial_boundaries: list[int] | np.ndarray | None,
    tail_start: int,
    total_steps: int,
    seed: int,
    arch: str,
    fontname: str,
    tick_labelsize: int,
    show_legend: bool,
    ring_last_n_trials: int = 3,
    connect_resets: bool = True,
    reset_alpha_scale: float = 0.85,
    jitter_frac: float = 0.02,
    lw_faint: float = 0.9,
    alpha_faint: float = 0.45,
    lw_ring: float = 2.2,
    alpha_ring: float = 0.95,
) -> None:
    Z2 = np.asarray(Z2, dtype=np.float32)
    T = int(Z2.shape[0])
    if T < 2:
        return

    tail_c, cycle_c = _get_color_scheme(arch)

    x_rng = float(np.ptp(Z2[:, 0])) + 1e-8
    y_rng = float(np.ptp(Z2[:, 1])) + 1e-8
    base_scale = float(max(x_rng, y_rng))
    jitter_scale = float(jitter_frac) * base_scale

    segs = _split_into_trials(int(total_steps), trial_boundaries, tail_start=int(tail_start))
    if not segs:
        segs = [(0, 0, T)]

    rng = np.random.default_rng(int(seed))
    trial_to_offset: dict[int, np.ndarray] = {}
    for (trial_id, _s, _e) in segs:
        if trial_id in trial_to_offset:
            continue
        ang = float(rng.uniform(0.0, 2 * np.pi))
        mag = float(rng.uniform(0.3, 1.0)) * jitter_scale
        trial_to_offset[trial_id] = np.array([np.cos(ang) * mag, np.sin(ang) * mag], dtype=np.float32)

    # Background: thin jittered segments
    for (trial_id, s, e) in segs:
        s2 = int(max(int(s), 0))
        e2 = int(min(int(e), T))
        if e2 - s2 < 2:
            continue
        off = trial_to_offset.get(trial_id, np.zeros((2,), dtype=np.float32))
        Zp = Z2[s2:e2] + off.reshape(1, 2)
        ax.plot(Zp[:, 0], Zp[:, 1], color=tail_c, alpha=float(alpha_faint), lw=float(lw_faint), solid_capstyle="round")

    # Reset connectors for thin traces
    if bool(connect_resets) and len(segs) >= 2:
        for (trial_id_a, _sa, e_a), (trial_id_b, s_b, _eb) in zip(segs[:-1], segs[1:]):
            ea = int(min(int(e_a), T)) - 1
            sb = int(max(int(s_b), 0))
            if ea < 0 or sb >= T or ea == sb:
                continue
            off_a = trial_to_offset.get(trial_id_a, np.zeros((2,), dtype=np.float32))
            off_b = trial_to_offset.get(trial_id_b, np.zeros((2,), dtype=np.float32))
            p0 = Z2[ea] + off_a
            p1 = Z2[sb] + off_b
            ax.plot([float(p0[0]), float(p1[0])], [float(p0[1]), float(p1[1])],
                    color=tail_c, alpha=float(alpha_faint) * float(reset_alpha_scale),
                    lw=float(lw_faint), solid_capstyle="round")

    # Foreground ring: last N trials
    ring_segs = segs if ring_last_n_trials == 0 else segs[-ring_last_n_trials:]
    for (_trial_id, s, e) in ring_segs:
        s2 = int(max(int(s), 0))
        e2 = int(min(int(e), T))
        if e2 - s2 < 2:
            continue
        Zr = Z2[s2:e2]
        ax.plot(Zr[:, 0], Zr[:, 1], color=cycle_c, alpha=float(alpha_ring),
                lw=float(lw_ring), solid_capstyle="round", zorder=3)

    # Reset connectors for thick ring
    if bool(connect_resets) and len(ring_segs) >= 2:
        for (_ta, _sa, ea), (_tb, sb, _eb) in zip(ring_segs[:-1], ring_segs[1:]):
            ea2 = int(min(int(ea), T)) - 1
            sb2 = int(max(int(sb), 0))
            if ea2 < 0 or sb2 >= T or ea2 == sb2:
                continue
            p0 = Z2[ea2]
            p1 = Z2[sb2]
            ax.plot([float(p0[0]), float(p1[0])], [float(p0[1]), float(p1[1])],
                    color=cycle_c, alpha=float(alpha_ring) * float(reset_alpha_scale),
                    lw=float(lw_ring), solid_capstyle="round", zorder=3)

    _style_phase_axes(
        ax, fontname=fontname, tick_labelsize=int(tick_labelsize),
        tail_color=tail_c, cycle_color=cycle_c,
        show_legend=bool(show_legend), legend_fontsize=int(tick_labelsize),
    )


def draw_phase_from_trace(
    ax: plt.Axes,
    *,
    trace_tail_npz: Path | None,
    trace_full_npz: Path | None,
    arch: str,
    seed: int,
    fontname: str,
    tick_labelsize: int,
    show_legend: bool,
) -> bool:
    if trace_tail_npz is None or (not trace_tail_npz.exists()):
        return False
    try:
        metrics = _parse_metrics_from_trace_tail_npz(trace_tail_npz)
        tail_steps = int(metrics.get("tail_steps", 0) or 0)

        if trace_full_npz is not None and trace_full_npz.exists():
            with np.load(trace_full_npz, allow_pickle=True) as d:
                Hfull = d["hidden"] if "hidden" in d else None
                tb = d["trial_boundaries"] if "trial_boundaries" in d else None
            if Hfull is not None:
                Hfull = np.asarray(Hfull)
                total_steps = int(len(Hfull))
                start = (total_steps - tail_steps) if (tail_steps > 0 and tail_steps < total_steps) else int(max(0, round(0.8 * total_steps)))
                H_tail = Hfull[int(start):]
                Z2 = _pca_2d(H_tail)
                _draw_phase_like_original(
                    ax, Z2=Z2, trial_boundaries=tb, tail_start=int(start),
                    total_steps=int(total_steps), seed=int(seed), arch=str(arch),
                    fontname=str(fontname), tick_labelsize=int(tick_labelsize),
                    show_legend=bool(show_legend),
                )
                return True

        # Fallback: tail only
        with np.load(trace_tail_npz, allow_pickle=True) as d:
            if "hidden_tail" not in d:
                return False
            H_tail = np.asarray(d["hidden_tail"])
        Z2 = _pca_2d(H_tail)
        _draw_phase_like_original(
            ax, Z2=Z2, trial_boundaries=None, tail_start=0,
            total_steps=int(len(H_tail)), seed=int(seed), arch=str(arch),
            fontname=str(fontname), tick_labelsize=int(tick_labelsize),
            show_legend=bool(show_legend),
        )
        return True
    except Exception as e:
        print(f"[warn] draw_phase_from_trace failed: {e}")
        return False


@dataclass
class TaskSpec:
    env: str
    seed: int


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit_cycle_runs", type=str, default="limit_cycle_runs")
    ap.add_argument("--output_dir", type=str, default="cross_arch_comparison")
    ap.add_argument("--panel_font", type=str, default="Calibri")
    ap.add_argument("--panel_seed_fontsize", type=int, default=16)
    ap.add_argument("--panel_tick_fontsize", type=int, default=14)
    ap.add_argument("--panel_arch_fontsize", type=int, default=18)
    ap.add_argument("--panel_dpi", type=int, default=250)
    ap.add_argument("--env_upscale", type=int, default=4, help="Upscale factor for env images")
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parent
    limit_cycle_runs = (repo_root / args.limit_cycle_runs).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Configure font
    args.panel_font = _resolve_font_family(str(args.panel_font))
    matplotlib.rcParams["font.family"] = str(args.panel_font)
    matplotlib.rcParams["font.weight"] = "normal"

    # Define tasks
    tasks = [
        TaskSpec(env="jumper", seed=240),
        TaskSpec(env="heist", seed=10),
        TaskSpec(env="heist", seed=44),
        TaskSpec(env="maze", seed=259),
    ]

    # Cache for latest run directories
    latest_cache: dict[tuple[str, str], Path | None] = {}

    for task in tasks:
        env, seed = task.env, task.seed
        print(f"[info] Processing {env} seed {seed}...")

        # Find data for each architecture
        arch_data: dict[str, dict] = {}
        for arch in ARCHES:
            cache_key = (arch, env)
            if cache_key not in latest_cache:
                latest_cache[cache_key] = _find_latest_run_dir(limit_cycle_runs, arch, env)
            latest_run = latest_cache[cache_key]
            if latest_run is None:
                print(f"  [warn] No run found for {arch}/{env}")
                continue

            task_dir = latest_run / "tasks" / f"seed_{seed}"
            if not task_dir.exists():
                print(f"  [warn] No task dir for {arch}/{env}/seed_{seed}")
                continue

            env_png = task_dir / "env.png"
            trace_tail = task_dir / "trace_tail.npz"
            trace_full = task_dir / "trace_full.npz"

            arch_data[arch] = {
                "env_png": env_png if env_png.exists() else None,
                "trace_tail": trace_tail if trace_tail.exists() else None,
                "trace_full": trace_full if trace_full.exists() else None,
            }

        if not arch_data:
            print(f"  [error] No data found for {env} seed {seed}, skipping.")
            continue

        # Create figure: 1 row, 4 columns (env + 3 arches)
        fig_w = 5.0 * 4
        fig_h = 5.0
        fig, axs = plt.subplots(1, 4, figsize=(fig_w, fig_h))
        fig.subplots_adjust(left=0.02, right=0.99, bottom=0.08, top=0.92, wspace=0.05)

        # Column 0: Environment image (use any available)
        ax_env = axs[0]
        ax_env.axis("off")
        env_img = None
        for arch in ARCHES:
            if arch in arch_data and arch_data[arch]["env_png"] is not None:
                env_img = arch_data[arch]["env_png"]
                break

        if env_img is not None:
            img = Image.open(env_img)
            # Upscale using nearest neighbor for pixel art
            new_size = (img.width * args.env_upscale, img.height * args.env_upscale)
            img_upscaled = img.resize(new_size, Image.NEAREST)
            ax_env.imshow(img_upscaled, interpolation="nearest")
        
        ax_env.set_title(f"Procgen-{env}", fontsize=args.panel_arch_fontsize, fontname=args.panel_font, pad=10)
        ax_env.text(
            0.98, 0.98, f"seed {seed}",
            transform=ax_env.transAxes, ha="right", va="top",
            fontsize=int(args.panel_seed_fontsize), fontname=str(args.panel_font),
            fontweight="normal", color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.2"),
        )

        # Columns 1-3: Phase plots for RNN, GRU, Mamba
        for i, arch in enumerate(ARCHES):
            ax_phase = axs[i + 1]
            show_legend = (i == len(ARCHES) - 1)  # Only on rightmost

            if arch not in arch_data:
                ax_phase.axis("off")
                ax_phase.set_title(ARCH_LABELS[arch], fontsize=args.panel_arch_fontsize, fontname=args.panel_font, pad=10)
                ax_phase.text(0.5, 0.5, "No data", transform=ax_phase.transAxes, ha="center", va="center",
                              fontsize=14, color="gray")
                continue

            data = arch_data[arch]
            ok = draw_phase_from_trace(
                ax_phase,
                trace_tail_npz=data["trace_tail"],
                trace_full_npz=data["trace_full"],
                arch=arch,
                seed=seed,
                fontname=str(args.panel_font),
                tick_labelsize=int(args.panel_tick_fontsize),
                show_legend=show_legend,
            )
            if not ok:
                ax_phase.axis("off")
                ax_phase.text(0.5, 0.5, "Failed", transform=ax_phase.transAxes, ha="center", va="center",
                              fontsize=14, color="gray")

            ax_phase.set_title(ARCH_LABELS[arch], fontsize=args.panel_arch_fontsize, fontname=args.panel_font, pad=10)

        # Save
        out_png = output_dir / f"cross_arch_{env}_seed{seed}.png"
        fig.savefig(out_png, dpi=int(args.panel_dpi), facecolor="white")
        plt.close(fig)
        print(f"  [done] Saved: {out_png}")

    print(f"\n[done] All panels saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
