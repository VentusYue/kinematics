#!/usr/bin/env python3
"""
Prepare a "work" folder from manually selected PNGs.

- Scan `selected/` recursively for PNGs.
- Parse filename into (kind, env, arch, seed, variant) by regex:
    ^(env_raw|env|phase)_(env)-(gru|rnn|mamba)-seed(\d+)(_green)?\.png$
  Examples:
    env_caveflyer-gru-seed16.png
    phase_caveflyer-gru-seed10.png
    env_raw_bossfight-mamba-seed1.png
    phase_heist-rnn-seed10_green.png

- For phase images: remove tick numbers by cropping to the axis spines rectangle
  (keeps grid/curve; removes outside labels).

- Output structure:
  <work_root>/<work_name>/<arch>/<env>/seed_<seed>/{env,env_raw,phase,phase_green}.png
  <work_root>/<work_name>/_montage/<arch>/<env>/{montage_env,montage_phase,montage_phase_green,montage_pair}.png
  <work_root>/<work_name>/manifest.csv
  <work_root>/<work_name>/INFO.md

Run (per your request):
  conda run -n ede python prepare_selected_panels.py
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from math import ceil, sqrt
from pathlib import Path
from typing import Iterable

import numpy as np
import json
from PIL import Image, ImageOps

# Matplotlib is used to re-render phase portraits with custom axis styling
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.font_manager as font_manager


ARCHES = ("gru", "rnn", "mamba")

_FNAME_RE = re.compile(
    r"^(?P<kind>env_raw|env|phase)_(?P<env>.+?)-(?P<arch>gru|rnn|mamba)-seed(?P<seed>\d+)(?P<variant>_green)?\.png$"
)


@dataclass(frozen=True)
class ParsedName:
    kind: str  # env | env_raw | phase
    env: str
    arch: str  # gru | rnn | mamba
    seed: int
    variant: str  # "" | "_green"

    @property
    def out_stem(self) -> str:
        if self.kind == "phase" and self.variant == "_green":
            return "phase_green"
        return self.kind


def _iter_pngs(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".png"):
                out.append(Path(dirpath) / fn)
    out.sort()
    return out


def _parse_selected_png(p: Path) -> ParsedName | None:
    m = _FNAME_RE.match(p.name)
    if not m:
        return None
    return ParsedName(
        kind=str(m.group("kind")),
        env=str(m.group("env")),
        arch=str(m.group("arch")),
        seed=int(m.group("seed")),
        variant=str(m.group("variant") or ""),
    )


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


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


def _image_to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


COLOR_SCHEME_GRU = ("#9CC7D8", "#2E86AB")     # tail, cycle
COLOR_SCHEME_MAMBA = ("#F7C47A", "#F18F01")   # tail, cycle
COLOR_SCHEME_RNN_BLUE = ("#E3B0C9", "#A23B72")   # tail, cycle
COLOR_SCHEME_RNN_GREEN = ("#A8D5BC", "#2E8B57")  # tail, cycle


def _get_color_scheme(arch: str, *, variant: str = "") -> tuple[str, str]:
    a = str(arch).lower()
    if a == "gru":
        return COLOR_SCHEME_GRU
    if a == "mamba":
        return COLOR_SCHEME_MAMBA
    if a == "rnn":
        if variant == "_green":
            return COLOR_SCHEME_RNN_GREEN
        return COLOR_SCHEME_RNN_BLUE
    return COLOR_SCHEME_RNN_BLUE


def _pca_2d(X: np.ndarray) -> np.ndarray:
    """
    Simple PCA to 2D via SVD (no sklearn dependency).
    X: [T, D]
    Returns Z2: [T, 2]
    """
    X = np.asarray(X, dtype=np.float32)
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD on centered data
    # Xc = U S Vt, principal axes are rows of Vt
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:2].T  # [D,2]
    return Xc @ W  # [T,2]


def _parse_metrics_from_trace_tail_npz(npz_path: Path) -> dict:
    try:
        with np.load(npz_path, allow_pickle=True) as d:
            if "metrics" in d:
                m = d["metrics"]
                # Could be bytes/np.str_/object
                if isinstance(m, np.ndarray):
                    m0 = m.tolist()
                else:
                    m0 = m
                if isinstance(m0, (bytes, bytearray)):
                    m0 = m0.decode("utf-8", errors="ignore")
                if isinstance(m0, str):
                    return json.loads(m0)
    except Exception:
        pass
    return {}


def _choose_min_tick(xmin: float, xmax: float) -> float:
    """
    Choose a single "minimal" tick value (leftmost/bottommost) that is inside range,
    using a small MaxNLocator grid.
    """
    loc = mticker.MaxNLocator(nbins=4)
    ticks = loc.tick_values(xmin, xmax)
    ticks_in = [t for t in ticks if xmin <= t <= xmax]
    if ticks_in:
        return float(min(ticks_in))
    return float(xmin)


def _format_tick(v: float) -> str:
    av = abs(float(v))
    if av >= 10:
        return f"{v:.0f}"
    if av >= 1:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _get_two_nice_ticks(vmin: float, vmax: float) -> list[float]:
    """
    Get two nicely spaced tick values that span the range [vmin, vmax].
    Uses MaxNLocator to find reasonable values.
    """
    loc = mticker.MaxNLocator(nbins=5, integer=False)
    ticks = loc.tick_values(vmin, vmax)
    ticks_in = [t for t in ticks if vmin <= t <= vmax]
    if len(ticks_in) >= 2:
        return [float(ticks_in[0]), float(ticks_in[-1])]
    if len(ticks_in) == 1:
        return [float(ticks_in[0]), float(vmax)]
    return [float(vmin), float(vmax)]


def style_phase_axes_original(
    ax: plt.Axes,
    *,
    fontname: str,
    tick_labelsize: int,
    tail_color: str,
    cycle_color: str,
    legend_fontsize: int = 10,
    show_legend: bool = False,
) -> None:
    """
    Latest requested phase-axes style:
    - No arrows, no origin label.
    - Keep original PCA scale (not normalized).
    - Show only TWO tick labels per axis (smallest two nice ticks).
    - Keep a denser grid similar to original.
    - Add "pc1" (bottom-right, offset to avoid tick) and "pc2" (top-left, offset to avoid tick) inside.
    - Optionally add legend inside the subplot (top-right).
    """
    ax.set_aspect("equal", adjustable="datalim")

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    xticks = _get_two_nice_ticks(xmin, xmax)
    yticks = _get_two_nice_ticks(ymin, ymax)

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([_format_tick(t) for t in xticks], fontname=fontname, fontsize=tick_labelsize)
    ax.set_yticklabels([_format_tick(t) for t in yticks], fontname=fontname, fontsize=tick_labelsize)
    ax.tick_params(axis="both", which="major", direction="out", pad=2, length=3, width=0.8)

    # Grid (like original)
    ax.grid(True, alpha=0.3)

    # PC labels inside (offset to avoid overlapping with tick labels)
    ax.text(
        0.92,
        0.08,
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
        0.08,
        0.92,
        "pc2",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=tick_labelsize,
        fontname=fontname,
        fontweight="normal",
        color="black",
    )

    # Legend inside subplot (top-right) - only if requested
    if show_legend:
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=cycle_color, lw=2.0, alpha=0.95),
            Line2D([0], [0], color=tail_color, lw=1.2, alpha=0.5),
        ]
        labels = ["last 3 episodes", "20% tail trajectories"]
        ax.legend(
            handles,
            labels,
            loc="upper right",
            frameon=True,
            framealpha=0.9,
            fontsize=legend_fontsize,
            handlelength=1.5,
            borderpad=0.3,
            labelspacing=0.2,
        )


def _trial_segments_from_boundaries(trial_boundaries: np.ndarray, *, T: int) -> list[tuple[int, int]]:
    if trial_boundaries.size == 0:
        return [(0, T)]
    b = np.asarray(trial_boundaries, dtype=np.int64).reshape(-1)
    b = b[(b >= 0) & (b < T)]
    b = np.unique(b)
    b.sort()
    starts = np.concatenate([np.array([-1], dtype=np.int64), b])
    ends = np.concatenate([b, np.array([T - 1], dtype=np.int64)])
    segs: list[tuple[int, int]] = []
    for s, e in zip(starts, ends):
        a = int(s + 1)
        bb = int(e + 1)
        if bb - a >= 2:
            segs.append((a, bb))
    return segs or [(0, T)]


def _draw_phase_like_original(
    ax: plt.Axes,
    *,
    Z2: np.ndarray,
    segs: list[tuple[int, int]] | None,
    arch: str,
    variant: str,
    fontname: str,
    tick_labelsize: int,
    legend_fontsize: int = 10,
    show_legend: bool = False,
    last_n_segs: int = 3,
) -> None:
    """
    Draw phase portrait with original PCA scale (not normalized).
    1) Many faint jittered copies of the FULL tail trajectory (so always visible).
    2) Thick last-N trial segments on top.
    """
    tail_c, cycle_c = _get_color_scheme(arch, variant=variant)
    Z2 = np.asarray(Z2, dtype=np.float32)

    # Compute jitter scale based on data range
    zrange = max(1e-6, float(np.ptp(Z2)))
    jitter_scale = zrange * 0.005

    # Draw many faint jittered copies of the ENTIRE trajectory (always visible "ring" background)
    rng = np.random.default_rng(42)
    for _ in range(15):
        off = rng.normal(scale=jitter_scale, size=(1, 2)).astype(np.float32)
        Zj = Z2 + off
        ax.plot(Zj[:, 0], Zj[:, 1], color=tail_c, alpha=0.22, lw=0.9, solid_capstyle="round")

    # Draw thick cycle ring (last N segments if available, otherwise last portion)
    if segs and len(segs) >= last_n_segs:
        for a, b in segs[-int(last_n_segs) :]:
            if b - a >= 2:
                ax.plot(Z2[a:b, 0], Z2[a:b, 1], color=cycle_c, alpha=0.95, lw=2.2, solid_capstyle="round")
    else:
        # fallback: use last ~15% of trajectory as "cycle"
        k = max(2, int(round(0.15 * len(Z2))))
        ax.plot(Z2[-k:, 0], Z2[-k:, 1], color=cycle_c, alpha=0.95, lw=2.2, solid_capstyle="round")

    style_phase_axes_original(
        ax,
        fontname=fontname,
        tick_labelsize=tick_labelsize,
        tail_color=tail_c,
        cycle_color=cycle_c,
        legend_fontsize=legend_fontsize,
        show_legend=show_legend,
    )


def draw_phase_from_trace_tail(
    ax: plt.Axes,
    *,
    trace_tail_npz: Path | None,
    trace_full_npz: Path | None = None,
    arch: str,
    variant: str,
    fontname: str,
    tick_labelsize: int,
    show_legend: bool = False,
) -> bool:
    """
    Render a phase portrait from trace_tail.npz into an existing axes.
    Returns True if rendered, False if missing.
    """
    if trace_tail_npz is None or (not trace_tail_npz.exists()):
        return False
    try:
        metrics = _parse_metrics_from_trace_tail_npz(trace_tail_npz)
        tail_steps = int(metrics.get("tail_steps", 0) or 0)

        # Prefer trace_full for trial boundaries to reproduce original multi-trace look
        if trace_full_npz is not None and trace_full_npz.exists():
            with np.load(trace_full_npz, allow_pickle=True) as d:
                Hfull = d["hidden"] if "hidden" in d else None
                tb = d["trial_boundaries"] if "trial_boundaries" in d else np.array([], dtype=np.int64)
            if Hfull is not None:
                Hfull = np.asarray(Hfull)
                start = (len(Hfull) - tail_steps) if (tail_steps > 0 and tail_steps < len(Hfull)) else int(max(0, round(0.8 * len(Hfull))))
                H_tail = Hfull[start:]
                Z2 = _pca_2d(H_tail)
                tb = np.asarray(tb, dtype=np.int64).reshape(-1)
                tb_tail = tb[(tb >= start) & (tb < len(Hfull))] - start
                segs = _trial_segments_from_boundaries(tb_tail, T=len(H_tail))
                _draw_phase_like_original(
                    ax,
                    Z2=Z2,
                    segs=segs,
                    arch=arch,
                    variant=variant,
                    fontname=fontname,
                    tick_labelsize=tick_labelsize,
                    legend_fontsize=tick_labelsize,
                    show_legend=show_legend,
                    last_n_segs=3,
                )
                return True

        # Fallback: hidden_tail only (emulated multi-trace)
        with np.load(trace_tail_npz, allow_pickle=True) as d:
            if "hidden_tail" not in d:
                return False
            H_tail = d["hidden_tail"]
        Z2 = _pca_2d(H_tail)
        _draw_phase_like_original(
            ax,
            Z2=Z2,
            segs=None,
            arch=arch,
            variant=variant,
            fontname=fontname,
            tick_labelsize=tick_labelsize,
            legend_fontsize=tick_labelsize,
            show_legend=show_legend,
            last_n_segs=3,
        )
        return True
    except Exception:
        return False


def crop_phase_to_axes_spines(
    img: Image.Image,
    *,
    dark_thresh: int = 60,
    min_spine_frac: float = 0.55,
    pad_px: int = 0,
) -> tuple[Image.Image, dict]:
    """
    Crop away tick labels/numbers by detecting axis spines (black rectangle).
    Keeps grid/curve inside the axes; removes outer tick-number area.
    """
    im = _image_to_rgb(img)
    arr = np.asarray(im)
    gray = (arr[..., 0].astype(np.int32) + arr[..., 1].astype(np.int32) + arr[..., 2].astype(np.int32)) // 3
    dark = gray < int(dark_thresh)
    h, w = dark.shape

    col_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)

    col_thr = int(h * float(min_spine_frac))
    row_thr = int(w * float(min_spine_frac))

    spine_cols = np.where(col_counts >= col_thr)[0]
    spine_rows = np.where(row_counts >= row_thr)[0]

    info = {
        "h": int(h),
        "w": int(w),
        "dark_thresh": int(dark_thresh),
        "min_spine_frac": float(min_spine_frac),
        "found_spines": bool(spine_cols.size > 0 and spine_rows.size > 0),
    }

    if spine_cols.size == 0 or spine_rows.size == 0:
        return im, {**info, "crop": None}

    left = max(0, int(spine_cols.min()) - int(pad_px))
    right = min(w - 1, int(spine_cols.max()) + int(pad_px))
    top = max(0, int(spine_rows.min()) - int(pad_px))
    bottom = min(h - 1, int(spine_rows.max()) + int(pad_px))

    cropped = im.crop((left, top, right + 1, bottom + 1))
    return cropped, {**info, "crop": {"left": left, "top": top, "right": right, "bottom": bottom}}


def _save_png(img: Image.Image, out_path: Path) -> None:
    _ensure_dir(out_path.parent)
    img.save(out_path, format="PNG")


def _contain_and_pad(img: Image.Image, *, size: int, bg=(255, 255, 255)) -> Image.Image:
    im = _image_to_rgb(img)
    im2 = ImageOps.contain(im, (int(size), int(size)), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (int(size), int(size)), color=bg)
    x0 = (canvas.size[0] - im2.size[0]) // 2
    y0 = (canvas.size[1] - im2.size[1]) // 2
    canvas.paste(im2, (x0, y0))
    return canvas


def _montage_grid(tiles: list[Image.Image], *, cols: int, pad: int = 8, bg=(255, 255, 255)) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (1, 1), color=bg)
    tw, th = tiles[0].size
    cols = max(1, int(cols))
    rows = int(ceil(len(tiles) / cols))
    W = cols * tw + (cols + 1) * pad
    H = rows * th + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), color=bg)
    for i, t in enumerate(tiles):
        r = i // cols
        c = i % cols
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        canvas.paste(_image_to_rgb(t), (x, y))
    return canvas


def _choose_cols(n: int, *, max_cols: int) -> int:
    if n <= 0:
        return 1
    return max(1, min(int(max_cols), int(ceil(sqrt(n)))))


def _pair_tile(
    *,
    env_img: Image.Image | None,
    phase_img: Image.Image | None,
    env_tile_px: int,
    phase_tile_px: int,
    gap: int = 6,
    bg=(255, 255, 255),
) -> Image.Image:
    env_sq = _contain_and_pad(env_img, size=env_tile_px, bg=bg) if env_img is not None else Image.new("RGB", (env_tile_px, env_tile_px), color=bg)
    ph_sq = _contain_and_pad(phase_img, size=phase_tile_px, bg=bg) if phase_img is not None else Image.new("RGB", (phase_tile_px, phase_tile_px), color=bg)
    w = max(env_sq.size[0], ph_sq.size[0])
    h = env_sq.size[1] + gap + ph_sq.size[1]
    tile = Image.new("RGB", (w, h), color=bg)
    tile.paste(env_sq, ((w - env_sq.size[0]) // 2, 0))
    tile.paste(ph_sq, ((w - ph_sq.size[0]) // 2, env_sq.size[1] + gap))
    return tile


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected_dir", type=str, default="selected")
    ap.add_argument("--limit_cycle_runs", type=str, default="limit_cycle_runs")
    ap.add_argument("--work_root", type=str, default="selected_work")
    ap.add_argument("--work_name", type=str, default="")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--phase_dark_thresh", type=int, default=60)
    ap.add_argument("--phase_min_spine_frac", type=float, default=0.55)
    ap.add_argument("--phase_pad_px", type=int, default=0)
    ap.add_argument("--montage_max_cols", type=int, default=6)
    ap.add_argument("--montage_env_tile_px", type=int, default=96)
    ap.add_argument("--montage_phase_tile_px", type=int, default=256)
    ap.add_argument("--panel_seeds_per_group", type=int, default=3, help="How many seeds per (arch, env) for the 2xN panel.")
    ap.add_argument(
        "--panel_legend_png",
        type=str,
        default="limit_cycle_runs/gru/coinrun/2026-01-28_152554_step/legend.png",
        help="Legend image (png) to inset onto each panel.",
    )
    ap.add_argument("--panel_font", type=str, default="Calibri", help="Font family name (Calibri requested).")
    ap.add_argument(
        "--panel_font_path",
        type=str,
        default="",
        help="Optional path to a .ttf/.otf font file (e.g., Calibri.ttf). If set, it will be registered and used.",
    )
    ap.add_argument("--panel_seed_fontsize", type=int, default=14, help="Seed label fontsize.")
    ap.add_argument("--panel_tick_fontsize", type=int, default=12, help="Phase tick/0,0 fontsize.")
    ap.add_argument("--panel_dpi", type=int, default=250, help="Panel output DPI.")
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parent
    selected_dir = (repo_root / args.selected_dir).resolve()
    limit_cycle_runs = (repo_root / args.limit_cycle_runs).resolve()
    work_root = (repo_root / args.work_root).resolve()
    work_name = str(args.work_name).strip() or datetime.now().strftime("%Y-%m-%d_%H%M%S_selected_work")
    work_dir = work_root / work_name
    montage_dir = work_dir / "_montage"
    panel_dir = work_dir / "_panel"

    # Matplotlib font config (Calibri requested; will fallback if missing)
    if str(args.panel_font_path).strip():
        try:
            font_manager.fontManager.addfont(str(args.panel_font_path))
            fp = font_manager.FontProperties(fname=str(args.panel_font_path))
            matplotlib.rcParams["font.family"] = fp.get_name()
        except Exception:
            matplotlib.rcParams["font.family"] = str(args.panel_font)
    else:
        matplotlib.rcParams["font.family"] = str(args.panel_font)
    matplotlib.rcParams["font.weight"] = "normal"

    if not selected_dir.exists():
        print(f"[error] selected_dir does not exist: {selected_dir}", file=sys.stderr)
        return 2

    pngs = _iter_pngs(selected_dir)
    parsed: list[tuple[Path, ParsedName]] = []
    skipped: list[Path] = []
    for p in pngs:
        pn = _parse_selected_png(p)
        (skipped if pn is None else parsed).append(p if pn is None else (p, pn))

    latest_cache: dict[tuple[str, str], Path | None] = {}
    manifest_rows: list[dict] = []
    crop_failures: list[str] = []

    for src, pn in parsed:
        dest_dir = work_dir / pn.arch / pn.env / f"seed_{pn.seed}"
        dest_path = dest_dir / f"{pn.out_stem}.png"

        key = (pn.arch, pn.env)
        if key not in latest_cache:
            latest_cache[key] = _find_latest_run_dir(limit_cycle_runs, pn.arch, pn.env)
        latest_run = latest_cache[key]
        task_dir = (latest_run / "tasks" / f"seed_{pn.seed}") if latest_run is not None else None

        trace_tail = (task_dir / "trace_tail.npz") if task_dir is not None else None
        trace_full = (task_dir / "trace_full.npz") if task_dir is not None else None
        metrics_json = (task_dir / "metrics.json") if task_dir is not None else None

        crop_info = None
        if not args.dry_run:
            if pn.kind == "phase":
                # Instead of cropping a rendered PNG, re-render phase from trace_tail.npz
                # so we can match the original style (many thin lines + thick last-3 episodes)
                # while using normalized PC axes with ticks {0,1}.
                rendered = False
                if trace_tail is not None and trace_tail.exists():
                    fig, ax = plt.subplots(figsize=(4.0, 4.0))
                    rendered = draw_phase_from_trace_tail(
                        ax,
                        trace_tail_npz=trace_tail,
                        trace_full_npz=trace_full,
                        arch=pn.arch,
                        variant=pn.variant,
                        fontname=str(args.panel_font),
                        tick_labelsize=int(args.panel_tick_fontsize),
                    )
                    ax.set_title("")
                    fig.tight_layout(pad=0.1)
                    _ensure_dir(dest_dir)
                    fig.savefig(dest_path, dpi=250, facecolor="white", bbox_inches="tight")
                    plt.close(fig)
                if not rendered:
                    # Fallback to previous behavior: crop to spines
                    img = Image.open(src)
                    cropped, info = crop_phase_to_axes_spines(
                        img,
                        dark_thresh=int(args.phase_dark_thresh),
                        min_spine_frac=float(args.phase_min_spine_frac),
                        pad_px=int(args.phase_pad_px),
                    )
                    crop_info = info
                    if not bool(info.get("found_spines", False)):
                        crop_failures.append(str(src))
                    _save_png(cropped, dest_path)
            else:
                _ensure_dir(dest_dir)
                dest_path.write_bytes(src.read_bytes())

        manifest_rows.append(
            {
                "src_png": str(src),
                "parsed_kind": pn.kind,
                "parsed_variant": pn.variant,
                "arch": pn.arch,
                "env": pn.env,
                "seed": pn.seed,
                "dst_png": str(dest_path) if not args.dry_run else "",
                "latest_run_dir": str(latest_run) if latest_run is not None else "",
                "task_dir": str(task_dir) if task_dir is not None else "",
                "trace_tail_npz": str(trace_tail) if (trace_tail is not None and trace_tail.exists()) else "",
                "trace_full_npz": str(trace_full) if (trace_full is not None and trace_full.exists()) else "",
                "metrics_json": str(metrics_json) if (metrics_json is not None and metrics_json.exists()) else "",
                "phase_crop_found_spines": "" if crop_info is None else str(bool(crop_info.get("found_spines", False))),
                "phase_crop_box": "" if crop_info is None else str(crop_info.get("crop", None)),
            }
        )

    if not args.dry_run:
        # Build index of processed outputs
        index: dict[tuple[str, str, int], dict[str, Path]] = {}
        for _, pn in parsed:
            key = (pn.arch, pn.env, pn.seed)
            index.setdefault(key, {})[pn.out_stem] = work_dir / pn.arch / pn.env / f"seed_{pn.seed}" / f"{pn.out_stem}.png"

        # Group by (arch, env)
        groups: dict[tuple[str, str], list[int]] = {}
        for (arch, env, seed) in index.keys():
            groups.setdefault((arch, env), []).append(seed)
        for k in groups:
            groups[k] = sorted(set(groups[k]))

        # Montages
        for (arch, env), seeds in sorted(groups.items()):
            out_mdir = montage_dir / arch / env
            _ensure_dir(out_mdir)

            env_tiles: list[Image.Image] = []
            phase_tiles: list[Image.Image] = []
            phase_green_tiles: list[Image.Image] = []
            pair_tiles: list[Image.Image] = []

            for seed in seeds:
                d = index.get((arch, env, seed), {})
                env_path = d.get("env_raw") or d.get("env")
                phase_path = d.get("phase")
                phase_g_path = d.get("phase_green")

                env_img = Image.open(env_path) if (env_path is not None and env_path.exists()) else None
                ph_img = Image.open(phase_path) if (phase_path is not None and phase_path.exists()) else None
                phg_img = Image.open(phase_g_path) if (phase_g_path is not None and phase_g_path.exists()) else None

                if env_img is not None:
                    env_tiles.append(_contain_and_pad(env_img, size=int(args.montage_env_tile_px)))
                if ph_img is not None:
                    phase_tiles.append(_contain_and_pad(ph_img, size=int(args.montage_phase_tile_px)))
                if phg_img is not None:
                    phase_green_tiles.append(_contain_and_pad(phg_img, size=int(args.montage_phase_tile_px)))

                pair_tiles.append(
                    _pair_tile(
                        env_img=env_img,
                        phase_img=ph_img if ph_img is not None else phg_img,
                        env_tile_px=int(args.montage_env_tile_px),
                        phase_tile_px=int(args.montage_phase_tile_px),
                    )
                )

            if env_tiles:
                _montage_grid(env_tiles, cols=_choose_cols(len(env_tiles), max_cols=int(args.montage_max_cols))).save(out_mdir / "montage_env.png", format="PNG")
            if phase_tiles:
                _montage_grid(phase_tiles, cols=_choose_cols(len(phase_tiles), max_cols=int(args.montage_max_cols))).save(out_mdir / "montage_phase.png", format="PNG")
            if phase_green_tiles:
                _montage_grid(phase_green_tiles, cols=_choose_cols(len(phase_green_tiles), max_cols=int(args.montage_max_cols))).save(out_mdir / "montage_phase_green.png", format="PNG")
            if pair_tiles:
                _montage_grid(pair_tiles, cols=_choose_cols(len(pair_tiles), max_cols=int(args.montage_max_cols))).save(out_mdir / "montage_pair.png", format="PNG")

        # Panels: per (arch, env) pick N seeds and draw 2xN (env row, phase row)
        # Legend is now drawn inside each phase subplot (not a separate axes)

        for (arch, env), seeds_all in sorted(groups.items()):
            seeds = list(seeds_all)[: int(args.panel_seeds_per_group)]
            if not seeds:
                continue

            # Tight layout: wider subplots, less horizontal gap
            # Row heights: env and phase should be similar; env is upscaled to match
            fig, axs = plt.subplots(
                2,
                len(seeds),
                figsize=(4.2 * len(seeds), 8.0),
                gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08, "wspace": 0.005},
            )
            if len(seeds) == 1:
                axs = np.array([[axs[0]], [axs[1]]], dtype=object)

            # Even tighter margins
            fig.subplots_adjust(left=0.04, right=0.99, bottom=0.04, top=0.98)

            for j, seed in enumerate(seeds):
                d = index.get((arch, env, seed), {})
                env_path = d.get("env_raw") or d.get("env")
                phase_path = d.get("phase") or d.get("phase_green")

                ax_env = axs[0, j]
                ax_phase = axs[1, j]

                # ENV: upscale so it visually matches phase subplot size
                ax_env.axis("off")
                if env_path is not None and env_path.exists():
                    env_im = Image.open(env_path)
                    # Upscale small images (e.g., 64x64) to ~512 for good visual match
                    if max(env_im.size) <= 80:
                        scale = 8
                    elif max(env_im.size) <= 128:
                        scale = 4
                    else:
                        scale = 1
                    if scale > 1:
                        env_im = env_im.resize(
                            (env_im.size[0] * scale, env_im.size[1] * scale),
                            resample=Image.Resampling.NEAREST,
                        )
                    ax_env.imshow(env_im, interpolation="nearest")
                ax_env.text(
                    0.98,
                    0.98,
                    f"seed id {seed}",
                    transform=ax_env.transAxes,
                    ha="right",
                    va="top",
                    fontsize=int(args.panel_seed_fontsize),
                    fontname=str(args.panel_font),
                    fontweight="normal",
                    color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, boxstyle="round,pad=0.2"),
                )

                # PHASE: prefer re-render from trace_tail; fall back to existing phase png
                latest_run = latest_cache.get((arch, env)) or _find_latest_run_dir(limit_cycle_runs, arch, env)
                task_dir = (latest_run / "tasks" / f"seed_{seed}") if latest_run is not None else None
                trace_tail = (task_dir / "trace_tail.npz") if task_dir is not None else None
                trace_full = (task_dir / "trace_full.npz") if task_dir is not None else None
                variant = "_green" if (phase_path is not None and phase_path.name.endswith("_green.png")) else ""
                # Show legend only on the last (rightmost) phase subplot
                is_last_col = j == len(seeds) - 1
                ok = draw_phase_from_trace_tail(
                    ax_phase,
                    trace_tail_npz=trace_tail,
                    trace_full_npz=trace_full,
                    arch=arch,
                    variant=variant,
                    fontname=str(args.panel_font),
                    tick_labelsize=int(args.panel_tick_fontsize),
                    show_legend=is_last_col,
                )
                if not ok:
                    ax_phase.axis("off")
                    if phase_path is not None and phase_path.exists():
                        ph_im = Image.open(phase_path)
                        ax_phase.imshow(ph_im, interpolation="nearest")

            out_pdir = panel_dir / arch / env
            _ensure_dir(out_pdir)
            out_png = out_pdir / f"panel_2x{len(seeds)}.png"
            fig.savefig(out_png, dpi=int(args.panel_dpi), facecolor="white", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)

        # Manifest
        fieldnames = [
            "src_png",
            "parsed_kind",
            "parsed_variant",
            "arch",
            "env",
            "seed",
            "dst_png",
            "latest_run_dir",
            "task_dir",
            "trace_tail_npz",
            "trace_full_npz",
            "metrics_json",
            "phase_crop_found_spines",
            "phase_crop_box",
        ]
        _write_csv(work_dir / "manifest.csv", manifest_rows, fieldnames=fieldnames)

        # INFO.md
        mismatch_examples = []
        for src, pn in parsed:
            parent_env = src.parent.name
            if parent_env != pn.env:
                mismatch_examples.append(f"- `{src}` (folder `{parent_env}` != parsed env `{pn.env}`)\n")
        mismatch_examples = mismatch_examples[:50]

        info = []
        info.append(f"# Selected work folder: {work_name}\n\n")
        info.append("## Paths\n")
        info.append(f"- selected_dir: `{selected_dir}`\n")
        info.append(f"- limit_cycle_runs: `{limit_cycle_runs}`\n")
        info.append(f"- work_dir: `{work_dir}`\n\n")
        info.append("## Naming conventions parsed\n")
        info.append("- Regex: `^(env_raw|env|phase)_(env)-(gru|rnn|mamba)-seed(\\d+)(_green)?\\\\.png$`\n\n")
        info.append("## Phase tick-label removal\n")
        info.append("- Method: detect axis spines (black rectangle) in PNG, crop to that rectangle.\n")
        info.append(f"- Params: dark_thresh={int(args.phase_dark_thresh)}, min_spine_frac={float(args.phase_min_spine_frac):.3f}, pad_px={int(args.phase_pad_px)}\n\n")
        info.append("## Montages\n")
        info.append(f"- Tile sizes: env_tile_px={int(args.montage_env_tile_px)}, phase_tile_px={int(args.montage_phase_tile_px)}, max_cols={int(args.montage_max_cols)}\n")
        info.append("- `_montage/<arch>/<env>/`: `montage_env.png`, `montage_phase.png`, `montage_phase_green.png`, `montage_pair.png`\n\n")
        info.append("## Panels (requested 2x3)\n")
        info.append(f"- Seeds per (arch, env): {int(args.panel_seeds_per_group)}\n")
        info.append(f"- Output: `_panel/<arch>/<env>/panel_2xN.png`\n")
        info.append("- Legend: drawn inside each phase subplot (top-right corner).\n")
        info.append("- Phase styling: original PCA scale (not normalized); TWO tick labels per axis; faint multi-trace + thick last-3 episodes; `pc1/pc2` inside.\n")
        if str(args.panel_font_path).strip():
            info.append(f"- Font: `{str(args.panel_font_path)}` (registered via matplotlib)\n\n")
        else:
            info.append("- Font: Calibri requested; will fallback if missing.\n\n")
        info.append("## Manifest\n")
        info.append("- `manifest.csv` includes original PNG, parsed arch/env/seed, output PNG, and latest run `trace_*.npz` / `metrics.json` (if found).\n\n")
        if skipped:
            info.append("## Skipped files (unparsed names)\n")
            for p in skipped:
                info.append(f"- `{p}`\n")
            info.append("\n")
        if crop_failures:
            info.append("## Phase crop warnings (spines not detected, left unchanged)\n")
            for p in crop_failures[:200]:
                info.append(f"- `{p}`\n")
            if len(crop_failures) > 200:
                info.append(f"- ... and {len(crop_failures) - 200} more\n")
            info.append("\n")
        if mismatch_examples:
            info.append("## Folder-vs-filename env mismatches (handled by parsing filename)\n")
            info.extend(mismatch_examples)
            info.append("\n")
        info.append("## How to re-run\n")
        info.append("\n")
        info.append("conda run -n ede python prepare_selected_panels.py \\\n")
        info.append("  --selected_dir selected \\\n")
        info.append("  --limit_cycle_runs limit_cycle_runs \\\n")
        info.append("  --work_root selected_work\n")
        info.append("```\n")
        (work_dir / "INFO.md").write_text("".join(info), encoding="utf-8")

    print(f"[done] selected pngs: {len(pngs)} | parsed: {len(parsed)} | skipped: {len(skipped)}")
    if crop_failures:
        print(f"[warn] phase crops without detected spines: {len(crop_failures)} (left unchanged)")
    if not args.dry_run:
        print(f"[out] work_dir: {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))