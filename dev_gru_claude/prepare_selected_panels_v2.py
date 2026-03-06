#!/usr/bin/env python3
"""
Prepare panels from manually selected PNGs, using the ORIGINAL phase-portrait drawing
logic from `plot_gru_limit_cycle_claude.py`, but with updated panel layout/styling:

- Panel per (arch, env): 2xN (env row, phase row), default N=3
- ENV row is larger (to align with phase visually) and uses nearest-neighbor upscale
- Seed text: "seed XX" (not "seed id XX")
- Phase:
  - Use original draw: thin per-trial jittered lines + reset connectors + thick last-3 trials
  - Keep grid
  - Ticks are inward and only label endpoints (avoid dense numbers)
  - pc1 / pc2 labels inside plot
  - Legend only on the right-most phase subplot

Run (in conda env ede):
  python prepare_selected_panels_v2.py --work_name 2026-01-28_selected_all_full_v7
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator

from plot_gru_limit_cycle_claude import draw_phase_portrait as _draw_phase_portrait_original
from plot_gru_limit_cycle_claude import get_color_scheme as _get_color_scheme_original


_NAME_RE = re.compile(
    r"^(?P<kind>env_raw|env|phase)_(?P<env>.+?)-(?P<arch>gru|rnn|mamba)-seed(?P<seed>\d+)(?P<variant>_green)?\.png$"
)


@dataclass(frozen=True)
class ParsedName:
    kind: str
    env: str
    arch: str
    seed: int
    variant: str

    @property
    def out_stem(self) -> str:
        if self.kind == "phase" and self.variant == "_green":
            return "phase_green"
        if self.kind == "phase":
            return "phase"
        if self.kind == "env_raw":
            return "env_raw"
        return "env"


def _parse_selected_png(p: Path) -> ParsedName | None:
    m = _NAME_RE.match(p.name)
    if not m:
        return None
    return ParsedName(
        kind=str(m.group("kind")),
        env=str(m.group("env")),
        arch=str(m.group("arch")),
        seed=int(m.group("seed")),
        variant=str(m.group("variant") or ""),
    )


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _find_latest_run_dir(limit_cycle_runs: Path, arch: str, env: str) -> Path | None:
    root = limit_cycle_runs / arch / env
    if not root.exists():
        return None
    cand = [d for d in root.iterdir() if d.is_dir()]
    if not cand:
        return None
    cand.sort(key=lambda p: p.name)
    return cand[-1]


def _load_metrics(task_dir: Path) -> dict[str, Any]:
    mj = task_dir / "metrics.json"
    if mj.exists():
        try:
            return json.loads(mj.read_text())
        except Exception:
            return {}
    return {}


def _pca_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    try:
        from sklearn.decomposition import PCA  # type: ignore

        return PCA(n_components=2).fit_transform(X).astype(np.float32, copy=False)
    except Exception:
        Xc = X - X.mean(axis=0, keepdims=True)
        _U, _S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return (Xc @ Vt[:2].T).astype(np.float32, copy=False)


def _format_tick(v: float) -> str:
    av = abs(float(v))
    if av >= 10:
        return f"{v:.0f}"
    if av >= 1:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _endpoint_ticklabels(ax: plt.Axes, *, axis: str, fontname: str, fontsize: int) -> None:
    ticks = ax.get_xticks() if axis == "x" else ax.get_yticks()
    if ticks is None or len(ticks) == 0:
        return
    labels = [""] * len(ticks)
    labels[0] = _format_tick(float(ticks[0]))
    labels[-1] = _format_tick(float(ticks[-1]))
    if axis == "x":
        # Freeze locator to match formatter (avoids FixedFormatter warning)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontname=fontname, fontsize=fontsize)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontname=fontname, fontsize=fontsize)


def _style_phase_axes(
    ax: plt.Axes,
    *,
    fontname: str,
    tick_labelsize: int,
    show_legend: bool,
    tail_color: str,
    cycle_color: str,
    legend_fontsize: int,
    lw_faint: float,
    alpha_faint: float,
    lw_ring: float,
    alpha_ring: float,
) -> None:
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    # inward ticks; keep labels only on left/bottom to reduce clutter
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        labeltop=False,
        labelright=False,
        pad=-2,  # nudge tick labels into plot area
        length=3,
        width=0.8,
    )
    ax.tick_params(axis="both", which="minor", length=2, width=0.6)

    ax.grid(True, which="major", alpha=0.28)
    ax.grid(True, which="minor", alpha=0.12)

    _endpoint_ticklabels(ax, axis="x", fontname=fontname, fontsize=tick_labelsize)
    _endpoint_ticklabels(ax, axis="y", fontname=fontname, fontsize=tick_labelsize)

    ax.text(
        0.95,
        0.06,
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
        0.06,
        0.94,
        "pc2",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=tick_labelsize,
        fontname=fontname,
        fontweight="normal",
        color="black",
    )

    if show_legend:
        from matplotlib.lines import Line2D

        handles = [
            Line2D([0], [0], color=cycle_color, lw=float(lw_ring), alpha=float(alpha_ring), label="last 3 episodes"),
            Line2D([0], [0], color=tail_color, lw=float(lw_faint), alpha=float(alpha_faint), label="20% tail trajectories"),
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=True,
            framealpha=0.9,
            fontsize=int(legend_fontsize),
            handlelength=1.6,
            borderpad=0.3,
            labelspacing=0.2,
            borderaxespad=0.2,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected_dir", type=str, default="selected")
    ap.add_argument("--limit_cycle_runs", type=str, default="limit_cycle_runs")
    ap.add_argument("--work_root", type=str, default="selected_work")
    ap.add_argument("--work_name", type=str, default="")

    ap.add_argument("--panel_seeds_per_group", type=int, default=3)
    ap.add_argument("--panel_dpi", type=int, default=200)
    ap.add_argument("--panel_font", type=str, default="Calibri")
    ap.add_argument("--panel_font_path", type=str, default="")
    ap.add_argument("--panel_seed_fontsize", type=int, default=14)
    ap.add_argument("--panel_tick_fontsize", type=int, default=12)

    ap.add_argument("--ring_last_n_trials", type=int, default=3)
    ap.add_argument("--lw_faint", type=float, default=0.6)
    ap.add_argument("--alpha_faint", type=float, default=0.8)
    ap.add_argument("--lw_ring", type=float, default=1.6)
    ap.add_argument("--alpha_ring", type=float, default=0.9)
    ap.add_argument("--jitter_frac", type=float, default=0.02)

    ap.add_argument("--env_upscale_small", type=int, default=10)
    ap.add_argument("--env_upscale_medium", type=int, default=6)

    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    selected_dir = (root / args.selected_dir).resolve()
    limit_cycle_runs = (root / args.limit_cycle_runs).resolve()
    work_root = (root / args.work_root).resolve()

    if not str(args.work_name).strip():
        args.work_name = f"{_dt.date.today().isoformat()}_selected_panels_v2"

    work_dir = work_root / str(args.work_name)
    panel_dir = work_dir / "_panel"
    _ensure_dir(panel_dir)

    if str(args.panel_font_path).strip():
        try:
            matplotlib.font_manager.fontManager.addfont(str(args.panel_font_path))
        except Exception:
            pass
    matplotlib.rcParams["font.family"] = [str(args.panel_font), "DejaVu Sans"]

    index: dict[tuple[str, str, int], dict[str, Path]] = {}
    for p in sorted(selected_dir.rglob("*.png")):
        pn = _parse_selected_png(p)
        if pn is None:
            continue
        index.setdefault((pn.arch, pn.env, pn.seed), {})[pn.out_stem] = p

    groups: dict[tuple[str, str], list[int]] = {}
    for (arch, env, seed) in index.keys():
        groups.setdefault((arch, env), []).append(int(seed))
    for k in groups:
        groups[k] = sorted(set(groups[k]))

    latest_cache: dict[tuple[str, str], Path | None] = {}
    for (arch, env) in groups.keys():
        latest_cache[(arch, env)] = _find_latest_run_dir(limit_cycle_runs, arch, env)

    for (arch, env), seeds_all in sorted(groups.items()):
        seeds = list(seeds_all)[: int(args.panel_seeds_per_group)]
        if not seeds:
            continue

        fig = plt.figure(figsize=(5.2 * len(seeds), 9.4))
        gs = fig.add_gridspec(2, len(seeds), height_ratios=[1.45, 1.0], wspace=0.02, hspace=0.06)

        for j, seed in enumerate(seeds):
            d = index.get((arch, env, seed), {})
            env_path = d.get("env_raw") or d.get("env")

            ax_env = fig.add_subplot(gs[0, j])
            ax_phase = fig.add_subplot(gs[1, j])

            ax_env.axis("off")
            if env_path is not None and env_path.exists():
                env_im = Image.open(env_path)
                scale = 1
                if max(env_im.size) <= 80:
                    scale = int(args.env_upscale_small)
                elif max(env_im.size) <= 128:
                    scale = int(args.env_upscale_medium)
                if scale > 1:
                    env_im = env_im.resize((env_im.size[0] * scale, env_im.size[1] * scale), resample=Image.Resampling.NEAREST)
                ax_env.imshow(env_im, interpolation="nearest")

            ax_env.text(
                0.98,
                0.98,
                f"seed {seed}",
                transform=ax_env.transAxes,
                ha="right",
                va="top",
                fontsize=int(args.panel_seed_fontsize),
                fontname=str(args.panel_font),
                fontweight="normal",
                color="black",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, boxstyle="round,pad=0.2"),
            )

            latest_run = latest_cache.get((arch, env))
            task_dir = (latest_run / "tasks" / f"seed_{seed}") if latest_run is not None else None
            trace_tail = (task_dir / "trace_tail.npz") if task_dir is not None else None
            if task_dir is None or trace_tail is None or (not trace_tail.exists()):
                ax_phase.axis("off")
                continue

            with np.load(trace_tail, allow_pickle=True) as dd:
                if "hidden_tail" not in dd:
                    ax_phase.axis("off")
                    continue
                H_tail = np.asarray(dd["hidden_tail"])
                trial_boundaries = dd["trial_boundaries"] if "trial_boundaries" in dd else None

            metrics = _load_metrics(task_dir)
            tail_steps = int(metrics.get("tail_steps", H_tail.shape[0]))
            T_collected = int(metrics.get("T_collected", tail_steps))
            tail_start = int(max(0, T_collected - tail_steps))
            total_steps = int(T_collected)

            Z2 = _pca_2d(H_tail)
            tail_c, cycle_c, _name = _get_color_scheme_original(arch, variant="default")

            _draw_phase_portrait_original(
                ax_phase,
                Z2,
                trial_boundaries=trial_boundaries,
                tail_start=int(tail_start),
                total_steps=int(total_steps),
                seed=int(seed),
                lw_faint=float(args.lw_faint),
                alpha_faint=float(args.alpha_faint),
                lw_ring=float(args.lw_ring),
                alpha_ring=float(args.alpha_ring),
                ring_last_n_trials=int(args.ring_last_n_trials),
                connect_resets=True,
                jitter_frac=float(args.jitter_frac),
                color_tail=str(tail_c),
                color_cycle=str(cycle_c),
            )

            _style_phase_axes(
                ax_phase,
                fontname=str(args.panel_font),
                tick_labelsize=int(args.panel_tick_fontsize),
                show_legend=(j == len(seeds) - 1),
                tail_color=str(tail_c),
                cycle_color=str(cycle_c),
                legend_fontsize=int(args.panel_tick_fontsize),
                lw_faint=float(args.lw_faint),
                alpha_faint=float(args.alpha_faint),
                lw_ring=float(args.lw_ring),
                alpha_ring=float(args.alpha_ring),
            )

        out_pdir = panel_dir / arch / env
        _ensure_dir(out_pdir)
        out_png = out_pdir / f"panel_2x{len(seeds)}.png"
        fig.subplots_adjust(left=0.03, right=0.995, top=0.985, bottom=0.04)
        fig.savefig(out_png, dpi=int(args.panel_dpi), facecolor="white")
        plt.close(fig)

    print(f"[out] work_dir: {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

