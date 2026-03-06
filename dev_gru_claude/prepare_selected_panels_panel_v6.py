#!/usr/bin/env python3
"""
Regenerate 2x3 (or 2xN) panels inside an *existing* `selected_work/<work_name>/` folder.

User requests (2026-01-28):
- Env row: make it bigger, and visually align with phase row size.
- Seed label: use "seed XX" (NOT "seed id XX").
- Phase row:
  - Restore reset connectors (thin + thick) like the original phase plots.
  - Make thin lines more separable (use per-trial jitter offsets; do NOT scale phase).
  - Ensure grid exists.
  - Keep legends ONLY on the rightmost phase subplot (avoid crowding).
  - Ticks should be inside; tick labels should be minimal and not crowded.

Typical run:
  conda run -n ede python prepare_selected_panels_panel_v6.py --work_name 2026-01-28_selected_all_full_v5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ARCHES = ("gru", "rnn", "mamba")
_SEED_DIR_RE = re.compile(r"^seed_(?P<seed>\d+)$")


def _resolve_font_family(requested: str) -> str:
    """
    Resolve a requested font family to an installed font name to avoid Matplotlib
    "findfont" warnings (e.g., Calibri on Linux).
    """
    req = str(requested).strip()
    if not req:
        return "DejaVu Sans"
    try:
        name_map = {f.name.lower(): f.name for f in font_manager.fontManager.ttflist}
        return name_map.get(req.lower(), "DejaVu Sans")
    except Exception:
        return req

COLOR_SCHEME_GRU = ("#9CC7D8", "#2E86AB")  # tail, cycle
COLOR_SCHEME_MAMBA = ("#F7C47A", "#F18F01")  # tail, cycle
COLOR_SCHEME_RNN_BLUE = ("#E3B0C9", "#A23B72")  # tail, cycle
COLOR_SCHEME_RNN_GREEN = ("#A8D5BC", "#2E8B57")  # tail, cycle


def _get_color_scheme(arch: str, *, variant: str = "") -> tuple[str, str]:
    # Green variant is used for the extra "maze green" panels (all arches).
    if str(variant) == "_green":
        return COLOR_SCHEME_RNN_GREEN
    a = str(arch).lower()
    if a == "gru":
        return COLOR_SCHEME_GRU
    if a == "mamba":
        return COLOR_SCHEME_MAMBA
    if a == "rnn":
        return COLOR_SCHEME_RNN_BLUE
    return COLOR_SCHEME_RNN_BLUE


def _find_latest_run_dir(limit_cycle_runs: Path, arch: str, env: str) -> Path | None:
    """
    Pick most recent run under:
      limit_cycle_runs/<arch>/<env>/<timestamp>_step
    Uses lexicographic max; timestamps are YYYY-MM-DD_HHMMSS_step.
    """
    base = limit_cycle_runs / arch / env
    if not base.exists() or not base.is_dir():
        return None
    dirs = [d for d in base.iterdir() if d.is_dir()]
    if not dirs:
        return None
    step_dirs = [d for d in dirs if d.name.endswith("_step")]
    return max(step_dirs or dirs, key=lambda d: d.name)


def _pca_2d(X: np.ndarray) -> np.ndarray:
    """Simple PCA to 2D via SVD (no sklearn dependency). X: [T, D] -> [T, 2]."""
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
    """
    Return list of (trial_index, start_tail, end_tail) segments in tail coordinates.
    trial_boundaries are global step indices (end-exclusive) in [0, n_steps].
    tail_start is global index for the first tail step (inclusive).
    """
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
        s_g = int(s_g)
        e_g = int(e_g)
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


def _get_two_nice_ticks(vmin: float, vmax: float) -> list[float]:
    """
    Get TWO nicely spaced tick values spanning [vmin, vmax].
    (Avoid dense ticks / crowded numbers.)
    """
    loc = mticker.MaxNLocator(nbins=5, integer=False)
    ticks = loc.tick_values(vmin, vmax)
    ticks_in = [t for t in ticks if vmin <= t <= vmax]
    if len(ticks_in) >= 2:
        return [float(ticks_in[0]), float(ticks_in[-1])]
    if len(ticks_in) == 1:
        return [float(ticks_in[0]), float(vmax)]
    return [float(vmin), float(vmax)]


def _get_uniform_grid_ticks(vmin: float, vmax: float, *, nbins: int = 5) -> list[float]:
    """
    Get evenly spaced "nice" ticks for a uniform grid.
    We will label only the two ends to avoid clutter, but we keep intermediate ticks for grid lines.
    """
    loc = mticker.MaxNLocator(nbins=int(nbins), integer=False, min_n_ticks=3)
    ticks = [float(t) for t in loc.tick_values(float(vmin), float(vmax))]
    # Keep only ticks that are actually within the view
    ticks_in = [t for t in ticks if float(vmin) <= t <= float(vmax)]
    # Ensure we have at least 2 ticks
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

    # Uniform grid (full, evenly spaced), but label sparsely (only ends).
    # Slightly less dense than before (avoid "too dense" grid).
    xticks = _get_uniform_grid_ticks(xmin, xmax, nbins=4)
    yticks = _get_uniform_grid_ticks(ymin, ymax, nbins=4)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    # Tick marks inside, but we render tick *numbers* manually inside the frame
    # so they never overlap the spines (and can align visually with pc1/pc2).
    ax.tick_params(axis="both", which="major", direction="in", pad=1, length=3, width=0.8)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # Grid (uniform but not overly dense): major grid only.
    ax.grid(True, which="major", alpha=0.22, linewidth=0.8)
    ax.minorticks_off()

    # Manual tick numbers: show the two "central" ticks = {0, nearest-to-0}.
    # Place them *at the actual tick locations* (data coords) but inside the frame.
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

        # If 0 not in range, fall back to the two ticks closest to the center of the range.
        mid = 0.5 * (float(vmin) + float(vmax))
        ts_in = [t for t in ts2 if in_range(t)]
        ts_in.sort(key=lambda t: abs(t - mid))
        return ts_in[:2]

    x_lbls = _pick_center_two(list(xticks), vmin=float(xmin), vmax=float(xmax))
    y_lbls = _pick_center_two(list(yticks), vmin=float(ymin), vmax=float(ymax))

    # x tick labels (bottom, inside) at actual x positions
    for xv in x_lbls:
        ax.text(
            float(xv),
            0.02,
            _format_tick(float(xv)),
            transform=ax.get_xaxis_transform(),  # x in data, y in axes-fraction
            ha="center",
            va="bottom",
            fontsize=int(tick_labelsize),
            fontname=fontname,
            color="black",
        )

    # y tick labels (left, inside) at actual y positions
    for yv in y_lbls:
        ax.text(
            0.02,
            float(yv),
            _format_tick(float(yv)),
            transform=ax.get_yaxis_transform(),  # x in axes-fraction, y in data
            ha="left",
            va="center",
            fontsize=int(tick_labelsize),
            fontname=fontname,
            color="black",
        )

    # PC labels inside
    ax.text(
        0.985,
        0.02,
        "pc1",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=tick_labelsize,
        fontname=fontname,
        fontweight="normal",
        color="black",
    )
    ax.text(
        0.02,
        0.985,
        "pc2",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=tick_labelsize,
        fontname=fontname,
        fontweight="normal",
        color="black",
    )

    # Legend ONLY on rightmost subplot
    if show_legend:
        from matplotlib.lines import Line2D

        handles = [
            Line2D([0], [0], color=cycle_color, lw=2.2, alpha=0.95),
            Line2D([0], [0], color=tail_color, lw=0.9, alpha=0.45),
        ]
        labels = ["last 3 episodes", "20% tail"]
        ax.legend(
            handles,
            labels,
            loc="upper right",
            frameon=True,
            framealpha=0.9,
            fontsize=int(legend_fontsize),
            handlelength=1.6,
            borderpad=0.3,
            labelspacing=0.2,
        )


def _draw_phase_like_original(
    ax: plt.Axes,
    *,
    Z2: np.ndarray,
    trial_boundaries: list[int] | np.ndarray | None,
    tail_start: int,
    total_steps: int,
    seed: int,
    arch: str,
    variant: str,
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
    """
    Match the original phase look (from plot_gru_limit_cycle_claude.py):
    - Split tail into trials, per-trial tiny jitter offsets (thin lines become separable).
    - Connect resets (thin + thick) so reset jumps are visible.
    - Foreground ring is last-N trials (thicker).
    """
    Z2 = np.asarray(Z2, dtype=np.float32)
    T = int(Z2.shape[0])
    if T < 2:
        return

    tail_c, cycle_c = _get_color_scheme(arch, variant=variant)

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

    # 1) Background: thin jittered segments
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
            ax.plot(
                [float(p0[0]), float(p1[0])],
                [float(p0[1]), float(p1[1])],
                color=tail_c,
                alpha=float(alpha_faint) * float(reset_alpha_scale),
                lw=float(lw_faint),
                solid_capstyle="round",
            )

    # 2) Foreground ring: last N trials, drawn per-trial to avoid artificial cross-reset jumps
    ring_last_n_trials = int(max(0, ring_last_n_trials))
    ring_segs = segs if ring_last_n_trials == 0 else segs[-ring_last_n_trials:]
    for (_trial_id, s, e) in ring_segs:
        s2 = int(max(int(s), 0))
        e2 = int(min(int(e), T))
        if e2 - s2 < 2:
            continue
        Zr = Z2[s2:e2]
        ax.plot(
            Zr[:, 0],
            Zr[:, 1],
            color=cycle_c,
            alpha=float(alpha_ring),
            lw=float(lw_ring),
            solid_capstyle="round",
            zorder=3,
        )

    # Reset connectors for thick ring
    if bool(connect_resets) and len(ring_segs) >= 2:
        for (_ta, _sa, ea), (_tb, sb, _eb) in zip(ring_segs[:-1], ring_segs[1:]):
            ea2 = int(min(int(ea), T)) - 1
            sb2 = int(max(int(sb), 0))
            if ea2 < 0 or sb2 >= T or ea2 == sb2:
                continue
            p0 = Z2[ea2]
            p1 = Z2[sb2]
            ax.plot(
                [float(p0[0]), float(p1[0])],
                [float(p0[1]), float(p1[1])],
                color=cycle_c,
                alpha=float(alpha_ring) * float(reset_alpha_scale),
                lw=float(lw_ring),
                solid_capstyle="round",
                zorder=3,
            )

    _style_phase_axes(
        ax,
        fontname=fontname,
        tick_labelsize=int(tick_labelsize),
        tail_color=tail_c,
        cycle_color=cycle_c,
        show_legend=bool(show_legend),
        legend_fontsize=int(tick_labelsize),
    )


def draw_phase_from_trace(
    ax: plt.Axes,
    *,
    trace_tail_npz: Path | None,
    trace_full_npz: Path | None,
    arch: str,
    variant: str,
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

        # Prefer full trace for trial boundaries to match original look
        if trace_full_npz is not None and trace_full_npz.exists():
            with np.load(trace_full_npz, allow_pickle=True) as d:
                Hfull = d["hidden"] if "hidden" in d else None
                tb = d["trial_boundaries"] if "trial_boundaries" in d else None
            if Hfull is not None:
                Hfull = np.asarray(Hfull)
                total_steps = int(len(Hfull))
                start = (total_steps - tail_steps) if (tail_steps > 0 and tail_steps < total_steps) else int(max(0, round(0.8 * total_steps)))
                H_tail = Hfull[int(start) :]
                Z2 = _pca_2d(H_tail)
                _draw_phase_like_original(
                    ax,
                    Z2=Z2,
                    trial_boundaries=tb,
                    tail_start=int(start),
                    total_steps=int(total_steps),
                    seed=int(seed),
                    arch=str(arch),
                    variant=str(variant),
                    fontname=str(fontname),
                    tick_labelsize=int(tick_labelsize),
                    show_legend=bool(show_legend),
                )
                return True

        # Fallback: tail only, no trial boundaries (still draw ring + grid)
        with np.load(trace_tail_npz, allow_pickle=True) as d:
            if "hidden_tail" not in d:
                return False
            H_tail = np.asarray(d["hidden_tail"])
        Z2 = _pca_2d(H_tail)
        _draw_phase_like_original(
            ax,
            Z2=Z2,
            trial_boundaries=None,
            tail_start=0,
            total_steps=int(len(H_tail)),
            seed=int(seed),
            arch=str(arch),
            variant=str(variant),
            fontname=str(fontname),
            tick_labelsize=int(tick_labelsize),
            show_legend=bool(show_legend),
        )
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class SeedAssets:
    seed: int
    env_png: Path | None
    phase_png: Path | None
    variant: str  # "" | "_green"


def _pick_work_dir(selected_work_root: Path, work_name: str) -> Path:
    if work_name.strip():
        return (selected_work_root / work_name).resolve()
    # Default: latest lexicographic directory
    dirs = [d for d in selected_work_root.iterdir() if d.is_dir()]
    if not dirs:
        raise FileNotFoundError(f"No work directories under: {selected_work_root}")
    return max(dirs, key=lambda d: d.name).resolve()


def _collect_groups(work_dir: Path) -> dict[tuple[str, str], list[SeedAssets]]:
    groups: dict[tuple[str, str], list[SeedAssets]] = {}
    for arch in ARCHES:
        arch_dir = work_dir / arch
        if not arch_dir.exists():
            continue
        for env_dir in [d for d in arch_dir.iterdir() if d.is_dir()]:
            env = env_dir.name
            seeds: list[SeedAssets] = []
            for sd in [d for d in env_dir.iterdir() if d.is_dir()]:
                m = _SEED_DIR_RE.match(sd.name)
                if not m:
                    continue
                seed = int(m.group("seed"))
                env_png = (sd / "env_raw.png") if (sd / "env_raw.png").exists() else ((sd / "env.png") if (sd / "env.png").exists() else None)
                phase_png = (sd / "phase.png") if (sd / "phase.png").exists() else None
                phase_g = (sd / "phase_green.png") if (sd / "phase_green.png").exists() else None
                if phase_png is None and phase_g is not None:
                    phase_png = phase_g
                variant = "_green" if (phase_g is not None and phase_png == phase_g) else ""
                seeds.append(SeedAssets(seed=seed, env_png=env_png, phase_png=phase_png, variant=variant))
            seeds.sort(key=lambda s: s.seed)
            if seeds:
                groups[(arch, env)] = seeds
    return groups


def _seed_combo_indices(
    n: int,
    *,
    k: int,
    combo_i: int,
    combo_count: int,
) -> list[int]:
    """
    Deterministically pick k unique indices from [0, n).

    Goal: produce multiple "different enough" seed sets for quick visual selection,
    while keeping output stable across reruns (no true randomness).
    """
    n = int(n)
    k = int(k)
    combo_i = int(combo_i)
    combo_count = int(max(1, combo_count))

    if n <= 0:
        return []
    if k >= n:
        return list(range(n))

    # Base step tries to spread picks across the list.
    step = max(1, n // max(1, k))
    start = (combo_i * max(1, n // combo_count)) % n

    picked: list[int] = []
    seen: set[int] = set()
    idx = start
    guard = 0
    while len(picked) < k and guard < (n * 3):
        if idx not in seen:
            picked.append(idx)
            seen.add(idx)
        idx = (idx + step) % n
        guard += 1

    # If collisions happened (e.g., small n), fill sequentially.
    if len(picked) < k:
        for j in range(n):
            jj = (start + j) % n
            if jj in seen:
                continue
            picked.append(jj)
            seen.add(jj)
            if len(picked) >= k:
                break

    return picked[:k]


def _make_seed_combos(
    assets_all: list[SeedAssets],
    *,
    k: int,
    combo_count: int,
) -> list[list[SeedAssets]]:
    """
    Build multiple seed combinations from the available seeds (sorted by seed).
    """
    k = int(max(1, k))
    combo_count = int(max(1, combo_count))
    n = len(assets_all)
    if n == 0:
        return []

    combos: list[list[SeedAssets]] = []
    for ci in range(combo_count):
        idxs = _seed_combo_indices(n, k=k, combo_i=ci, combo_count=combo_count)
        picked = [assets_all[i] for i in idxs]
        picked = sorted(picked, key=lambda a: a.seed)  # stable visual ordering
        combos.append(picked)
    return combos


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected_work_root", type=str, default="selected_work")
    ap.add_argument("--work_name", type=str, default="", help="Existing folder name under selected_work/. If empty, use latest.")
    ap.add_argument("--work_dir", type=str, default="", help="Optional full path to a selected_work run dir (overrides --work_name).")
    ap.add_argument("--limit_cycle_runs", type=str, default="limit_cycle_runs")
    ap.add_argument("--panel_seeds_per_group", type=int, default=3)
    ap.add_argument(
        "--panel_seed_combo_count",
        type=int,
        default=1,
        help="How many different seed-combination panels to generate per (arch, env).",
    )
    ap.add_argument(
        "--env_row_ratio",
        type=float,
        default=1.25,
        help="Minimum env-row height ratio vs phase-row height.",
    )
    ap.add_argument(
        "--env_row_ratio_cap",
        type=float,
        default=2.5,
        help="Maximum env-row height ratio (useful when env images are very wide).",
    )
    ap.add_argument("--panel_font", type=str, default="Calibri")
    ap.add_argument("--panel_font_path", type=str, default="")
    # Unify and enlarge typography by default (seed / pc1pc2 / ticks / legend).
    ap.add_argument("--panel_seed_fontsize", type=int, default=16)
    ap.add_argument("--panel_tick_fontsize", type=int, default=16)
    ap.add_argument("--panel_dpi", type=int, default=250)
    ap.add_argument(
        "--save_panel_legend",
        action="store_true",
        help="Also save standalone legend PNG(s) under <work_dir>/_panel/.",
    )
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parent
    selected_work_root = (repo_root / args.selected_work_root).resolve()
    limit_cycle_runs = (repo_root / args.limit_cycle_runs).resolve()

    if str(args.work_dir).strip():
        work_dir = Path(str(args.work_dir)).expanduser().resolve()
    else:
        work_dir = _pick_work_dir(selected_work_root, str(args.work_name))
    if not work_dir.exists():
        print(f"[error] work_dir does not exist: {work_dir}", file=sys.stderr)
        return 2

    # Matplotlib font config (Calibri requested; will fallback if missing)
    if str(args.panel_font_path).strip():
        try:
            font_manager.fontManager.addfont(str(args.panel_font_path))
            fp = font_manager.FontProperties(fname=str(args.panel_font_path))
            args.panel_font = fp.get_name()
            matplotlib.rcParams["font.family"] = str(args.panel_font)
        except Exception:
            args.panel_font = _resolve_font_family(str(args.panel_font))
            matplotlib.rcParams["font.family"] = str(args.panel_font)
    else:
        args.panel_font = _resolve_font_family(str(args.panel_font))
        matplotlib.rcParams["font.family"] = str(args.panel_font)
    matplotlib.rcParams["font.weight"] = "normal"

    groups = _collect_groups(work_dir)
    if not groups:
        print(f"[error] no (arch, env) groups found under: {work_dir}", file=sys.stderr)
        return 3

    latest_cache: dict[tuple[str, str], Path | None] = {}
    panel_dir = work_dir / "_panel"
    panel_dir.mkdir(parents=True, exist_ok=True)

    def _save_phase_legend_png(*, out_png: Path, arch: str, variant: str) -> None:
        from matplotlib.lines import Line2D

        tail_c, cycle_c = _get_color_scheme(arch, variant=variant)
        fig = plt.figure(figsize=(3.8, 1.1))
        ax = fig.add_subplot(111)
        ax.axis("off")
        handles = [
            Line2D([0], [0], color=cycle_c, lw=2.2, alpha=0.95, label="last 3 episodes"),
            Line2D([0], [0], color=tail_c, lw=0.9, alpha=0.45, label="20% tail"),
        ]
        ax.legend(
            handles=handles,
            loc="center",
            ncol=2,
            frameon=True,
            framealpha=0.9,
            fontsize=int(args.panel_tick_fontsize),
            handlelength=2.8,
            columnspacing=1.2,
        )
        fig.tight_layout(pad=0.2)
        fig.savefig(out_png, dpi=int(args.panel_dpi), facecolor="white")
        plt.close(fig)

    if bool(args.save_panel_legend):
        # Save per-arch legends (and rnn green if present in any selected seeds).
        arches_present = sorted({a for (a, _e) in groups.keys()})
        for a in arches_present:
            _save_phase_legend_png(out_png=(panel_dir / f"legend_{a}.png"), arch=a, variant="")
        # Also provide a generic green legend for the extra "maze green" panels.
        _save_phase_legend_png(out_png=(panel_dir / "legend_green.png"), arch="rnn", variant="_green")

    for (arch, env), assets_all in sorted(groups.items()):
        combos = _make_seed_combos(
            assets_all,
            k=int(args.panel_seeds_per_group),
            combo_count=int(args.panel_seed_combo_count),
        )
        if not combos:
            continue

        if (arch, env) not in latest_cache:
            latest_cache[(arch, env)] = _find_latest_run_dir(limit_cycle_runs, arch, env)
        latest_run = latest_cache[(arch, env)]

        out_pdir = panel_dir / arch / env
        out_pdir.mkdir(parents=True, exist_ok=True)

        for combo_idx, assets in enumerate(combos, start=1):
            if not assets:
                continue

            n = len(assets)
            seeds_tag = "_".join(str(a.seed) for a in assets)

            # If env images are wide, keeping aspect="equal" will letterbox them (shorter height).
            # To "align" env visual height with phase, increase the env-row height based on max (w/h).
            wh_ratios: list[float] = []
            for a in assets:
                if a.env_png is None or (not a.env_png.exists()):
                    continue
                try:
                    with Image.open(a.env_png) as im:
                        w, h = im.size
                    if w > 0 and h > 0:
                        wh_ratios.append(float(w) / float(h))
                except Exception:
                    continue
            max_wh = max(wh_ratios) if wh_ratios else 1.0
            env_ratio = max(float(args.env_row_ratio), min(float(args.env_row_ratio_cap), float(max_wh)))

            # Make the whole panel bigger (text/legend size unchanged).
            fig_w = 5.0 * n
            fig_h = 4.8 * (env_ratio + 1.0)
            fig, axs = plt.subplots(
                2,
                n,
                figsize=(fig_w, fig_h),
                gridspec_kw={"height_ratios": [env_ratio, 1.0], "hspace": 0.015, "wspace": 0.008},
            )
            if n == 1:
                axs = np.array([[axs[0]], [axs[1]]], dtype=object)

            # Tighten outer margins a bit; reduce row gap further via hspace above.
            fig.subplots_adjust(left=0.03, right=0.995, bottom=0.03, top=0.99)

            for j, a in enumerate(assets):
                ax_env = axs[0, j]
                ax_phase = axs[1, j]

                # ENV: bigger row; no scaling tricks on phase.
                ax_env.axis("off")
                if a.env_png is not None and a.env_png.exists():
                    env_im = Image.open(a.env_png)
                    ax_env.imshow(env_im, interpolation="nearest")

                ax_env.text(
                    0.98,
                    0.98,
                    f"seed {a.seed}",
                    transform=ax_env.transAxes,
                    ha="right",
                    va="top",
                    fontsize=int(args.panel_seed_fontsize),
                    fontname=str(args.panel_font),
                    fontweight="normal",
                    color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, boxstyle="round,pad=0.2"),
                )

                # PHASE: re-render from trace to match original style (reset connectors, grid, etc.)
                task_dir = (latest_run / "tasks" / f"seed_{a.seed}") if latest_run is not None else None
                trace_tail = (task_dir / "trace_tail.npz") if task_dir is not None else None
                trace_full = (task_dir / "trace_full.npz") if task_dir is not None else None
                is_last_col = j == (n - 1)
                ok = draw_phase_from_trace(
                    ax_phase,
                    trace_tail_npz=trace_tail,
                    trace_full_npz=trace_full,
                    arch=arch,
                    variant=a.variant,
                    seed=int(a.seed),
                    fontname=str(args.panel_font),
                    tick_labelsize=int(args.panel_tick_fontsize),
                    show_legend=bool(is_last_col),
                )
                if not ok:
                    ax_phase.axis("off")
                    if a.phase_png is not None and a.phase_png.exists():
                        ph_im = Image.open(a.phase_png)
                        ax_phase.imshow(ph_im, interpolation="nearest")

            # IMPORTANT: avoid bbox_inches="tight" because it effectively re-crops/rescales the figure,
            # which can (a) negate the env-row height ratio and (b) make thin phase details less visible.
            if int(args.panel_seed_combo_count) <= 1 and combo_idx == 1:
                out_png = out_pdir / f"panel_2x{n}.png"
            else:
                out_png = out_pdir / f"panel_2x{n}_c{combo_idx:02d}_seed{seeds_tag}.png"
            fig.savefig(out_png, dpi=int(args.panel_dpi), facecolor="white")
            plt.close(fig)

            # Write a small companion file listing the seeds for this combo.
            try:
                seeds_txt = out_pdir / f"panel_2x{n}_c{combo_idx:02d}_seeds.txt"
                seeds_txt.write_text(" ".join(str(a.seed) for a in assets) + "\n", encoding="utf-8")
            except Exception:
                pass

            # Extra request: for ALL maze envs, also output a green-colored version.
            if str(env).lower() == "maze":
                fig_g, axs_g = plt.subplots(
                    2,
                    n,
                    figsize=(fig_w, fig_h),
                    gridspec_kw={"height_ratios": [env_ratio, 1.0], "hspace": 0.015, "wspace": 0.008},
                )
                if n == 1:
                    axs_g = np.array([[axs_g[0]], [axs_g[1]]], dtype=object)
                fig_g.subplots_adjust(left=0.03, right=0.995, bottom=0.03, top=0.99)

                for j, a in enumerate(assets):
                    ax_env = axs_g[0, j]
                    ax_phase = axs_g[1, j]

                    ax_env.axis("off")
                    if a.env_png is not None and a.env_png.exists():
                        env_im = Image.open(a.env_png)
                        ax_env.imshow(env_im, interpolation="nearest")
                    ax_env.text(
                        0.98,
                        0.98,
                        f"seed {a.seed}",
                        transform=ax_env.transAxes,
                        ha="right",
                        va="top",
                        fontsize=int(args.panel_seed_fontsize),
                        fontname=str(args.panel_font),
                        fontweight="normal",
                        color="black",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, boxstyle="round,pad=0.2"),
                    )

                    task_dir = (latest_run / "tasks" / f"seed_{a.seed}") if latest_run is not None else None
                    trace_tail = (task_dir / "trace_tail.npz") if task_dir is not None else None
                    trace_full = (task_dir / "trace_full.npz") if task_dir is not None else None
                    is_last_col = j == (n - 1)
                    ok = draw_phase_from_trace(
                        ax_phase,
                        trace_tail_npz=trace_tail,
                        trace_full_npz=trace_full,
                        arch=arch,
                        variant="_green",
                        seed=int(a.seed),
                        fontname=str(args.panel_font),
                        tick_labelsize=int(args.panel_tick_fontsize),
                        show_legend=bool(is_last_col),
                    )
                    if not ok:
                        ax_phase.axis("off")
                        if a.phase_png is not None and a.phase_png.exists():
                            ph_im = Image.open(a.phase_png)
                            ax_phase.imshow(ph_im, interpolation="nearest")

                if int(args.panel_seed_combo_count) <= 1 and combo_idx == 1:
                    out_png_g = out_pdir / f"panel_2x{n}_green.png"
                else:
                    out_png_g = out_pdir / f"panel_2x{n}_c{combo_idx:02d}_seed{seeds_tag}_green.png"
                fig_g.savefig(out_png_g, dpi=int(args.panel_dpi), facecolor="white")
                plt.close(fig_g)

    print(f"[done] regenerated panels under: {panel_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

