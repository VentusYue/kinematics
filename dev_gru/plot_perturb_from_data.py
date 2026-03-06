"""
Re-render perturb and combined figures directly from saved `*-data.npz`.

Why:
- Avoid re-running models; regenerate plots deterministically from stored PCs.
- Fix combined figure layout: keep high resolution, show grid, add pc1/pc2 labels
  inside, add seed labels inside, and place legend in the rightmost subplot.

Expected directory layout (produced by `plot_gru_limit_cycle_gpt.py` pipeline):
  <run_root>/<env>/<timestamp>_step/perturb/
    - <env>-<arch>-data.npz
    - <env>-<arch>-config.json
    - <env>-<arch>-env.png
    - tasks/seed_<seed>/<env>-<arch>-seed<seed>-cycle-perturb.png
    - <env>-<arch>-combined.png

This script scans the latest *_step per env and re-writes:
- per-seed cycle perturb plot(s) in tasks/
- combined figure in perturb/ with improved readability
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


MAZE_EXTRA_GREEN_COLOR = "#2E8B57"  # sea green


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_npz(p: Path) -> np.lib.npyio.NpzFile:
    # allow_pickle=False is safer; our saved arrays are numeric.
    return np.load(str(p), allow_pickle=False)


def _latest_step_dir(env_dir: Path) -> Path | None:
    step_dirs = sorted([p for p in env_dir.iterdir() if p.is_dir() and p.name.endswith("_step")], key=lambda p: p.name)
    return step_dirs[-1] if step_dirs else None


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _guess_perturb_dir(run_root: Path, env_name: str) -> Path | None:
    env_dir = run_root / env_name
    if not env_dir.exists():
        return None
    latest = _latest_step_dir(env_dir)
    if latest is None:
        return None
    perturb_dir = latest / "perturb"
    return perturb_dir if perturb_dir.exists() else None


def _find_single(pattern: str, root: Path) -> Path | None:
    matches = sorted(root.glob(pattern), key=lambda p: p.name)
    if not matches:
        return None
    if len(matches) > 1:
        # Prefer the most recently modified match if ambiguous.
        matches.sort(key=lambda p: p.stat().st_mtime)
    return matches[-1]


def _as_absolute_under_dev_root(dev_root: Path, maybe_rel: str) -> Path:
    p = Path(maybe_rel)
    return p if p.is_absolute() else (dev_root / p).resolve()


def _compute_out_dirs(
    *,
    out_root: Path,
    run_root_name: str,
    env_name: str,
    step_name: str,
    arch_name: str,
) -> tuple[Path, Path]:
    """
    Returns:
      - out_base:  <out_root>/<run_root>/<env>/<step>/<arch>/
      - out_tasks: <out_base>/tasks/
    """
    out_base = out_root / run_root_name / env_name / step_name / arch_name
    out_tasks = out_base / "tasks"
    return out_base, out_tasks


@dataclass(frozen=True)
class PerturbDataset:
    env_name: str
    arch_name: str
    base_color: str
    seeds: list[int]
    n_variants: int
    npz_path: Path
    config_path: Path | None
    env_png_path: Path | None


def _load_dataset(perturb_dir: Path) -> PerturbDataset | None:
    npz_path = _find_single("*-data.npz", perturb_dir)
    if npz_path is None:
        return None

    with _load_npz(npz_path) as z:
        env_name = str(z["env_name"]) if "env_name" in z.files else ""
        arch_name = str(z["arch_name"]) if "arch_name" in z.files else ""
        seeds_np = z["seeds"] if "seeds" in z.files else np.zeros((0,), dtype=np.int64)
        seeds = [int(s) for s in np.atleast_1d(seeds_np).tolist()]

    config_path = _find_single("*-config.json", perturb_dir)
    base_color = "#333333"
    n_variants = 0
    if config_path and config_path.exists():
        cfg = _read_json(config_path)
        base_color = str(cfg.get("base_color", base_color))
        n_variants = int(cfg.get("n_variants", n_variants))
        # Preserve the seed order from config if present.
        cfg_seeds = cfg.get("seeds", None)
        if isinstance(cfg_seeds, list) and cfg_seeds:
            seeds = [int(s) for s in cfg_seeds]

    # If config missing variants, infer from npz by scanning first seed.
    if seeds and n_variants <= 0:
        with _load_npz(npz_path) as z:
            i = 0
            while True:
                if f"seed_{seeds[0]}_perturb_{i}" not in z.files:
                    break
                i += 1
            n_variants = i

    env_png_path = _first_existing(
        [
            perturb_dir / f"{env_name}-{arch_name}-env.png",
            _find_single("*-env.png", perturb_dir) or Path("__missing__"),
        ]
    )
    if env_png_path and env_png_path.name == "__missing__":
        env_png_path = None

    return PerturbDataset(
        env_name=env_name,
        arch_name=arch_name,
        base_color=base_color,
        seeds=seeds,
        n_variants=n_variants,
        npz_path=npz_path,
        config_path=config_path,
        env_png_path=env_png_path,
    )


def _get_seed_Zs(z: np.lib.npyio.NpzFile, seed: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    kb = f"seed_{int(seed)}_baseline"
    if kb not in z.files:
        return out
    out.append(np.asarray(z[kb], dtype=np.float32))
    i = 0
    while True:
        kk = f"seed_{int(seed)}_perturb_{i}"
        if kk not in z.files:
            break
        out.append(np.asarray(z[kk], dtype=np.float32))
        i += 1
    return out


def _alphas_for(n_variants: int) -> list[float]:
    # baseline + variants
    # Darker perturbs for readability on dense plots.
    base = 0.95
    table = [0.38, 0.30, 0.24, 0.20, 0.16]
    return [base] + table[: max(0, int(n_variants))]


def _setup_grid_and_ticks(ax, all_Z: np.ndarray) -> None:
    if all_Z.size == 0 or all_Z.shape[0] < 2:
        return
    mins = np.nanmin(all_Z[:, :2], axis=0)
    maxs = np.nanmax(all_Z[:, :2], axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    # Choose a "smallest grid cell" step based on visible span.
    # We target ~8 cells across the dominant span (slightly denser), then round to a nice number.
    step = float(np.max(span) / 8.0)
    if step <= 0:
        step = 1.0
    mag = 10 ** np.floor(np.log10(step))
    step = float(np.round(step / mag) * mag)
    if step <= 0:
        step = 1.0

    # Full black frame (all spines).
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)

    # Build symmetric tick locations around 0 using the chosen step.
    # Keep the grid not-too-dense by capping total ticks.
    def _ticks_1d(lo: float, hi: float, s: float, max_ticks: int = 11) -> tuple[np.ndarray, float]:
        ss = float(s)
        while True:
            start = np.floor(lo / ss) * ss
            end = np.ceil(hi / ss) * ss
            ticks = np.arange(start, end + 0.5 * ss, ss, dtype=np.float64)
            if ticks.size <= max_ticks:
                return ticks, ss
            ss *= 2.0

    xticks, step_x = _ticks_1d(float(mins[0]), float(maxs[0]), step)
    yticks, step_y = _ticks_1d(float(mins[1]), float(maxs[1]), step)
    step = float(max(step_x, step_y))

    ax.set_xticks(xticks.tolist())
    ax.set_yticks(yticks.tolist())
    # Hide default tick labels and marks; we will draw just two labels near the origin.
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(axis="both", which="both", length=0)

    # Uniform grid styling (use major ticks only; density comes from tick spacing).
    ax.grid(True, which="major", color="#D0D0D0", alpha=0.65, linewidth=0.75)

    # Custom tick labels: show only "0" and nearest tick (unit).
    # Place them *on the actual grid lines* (data coordinates) so text aligns
    # with the grid, and keep them inside the frame. Also align their "baseline"
    # with the pc labels (pc1 at bottom, pc2 at top-left) to avoid overlap.
    fs = 11
    tick_bbox = {"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 1.2}

    # X labels: x in data coords, y in axes fraction near bottom but not at border.
    # Labels correspond to 0 and the *nearest grid step*.
    y_inset = 0.02  # align with pc1 baseline
    ax.annotate(
        "0",
        xy=(0.0, y_inset),
        xycoords=ax.get_xaxis_transform(),
        xytext=(0, 0),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=fs,
        bbox=tick_bbox,
    )
    ax.annotate(
        f"{step:.1g}",
        xy=(step, y_inset),
        xycoords=ax.get_xaxis_transform(),
        xytext=(-2, 0),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=fs,
        bbox=tick_bbox,
    )

    # Y labels: y in data coords, x in axes fraction aligned with pc2 x-position.
    # Labels correspond to 0 and the *nearest grid step*.
    # Use a small inset (x=0.02) and put text to the right to avoid the left spine.
    x_inset = 0.02
    ax.annotate(
        "0",
        xy=(x_inset, 0.0),
        xycoords=ax.get_yaxis_transform(),
        xytext=(0, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=fs,
        bbox=tick_bbox,
    )
    ax.annotate(
        f"{step:.1g}",
        xy=(x_inset, step),
        xycoords=ax.get_yaxis_transform(),
        xytext=(0, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=fs,
        bbox=tick_bbox,
    )


def _add_inside_pc_labels(ax) -> None:
    # Requested placement: pc1 bottom-right, pc2 top-left.
    # Slightly offset from the custom tick labels to avoid overlap.
    # Align pc1 with x tick-label baseline.
    ax.text(0.98, 0.02, "pc1", transform=ax.transAxes, ha="right", va="bottom", fontsize=12)
    ax.text(0.02, 0.97, "pc2", transform=ax.transAxes, ha="left", va="top", fontsize=12)


def _add_inside_seed_label(ax, seed: int) -> None:
    # Requested placement: seed near top, aligned with pc2 baseline (same y).
    ax.text(
        0.50,
        0.97,
        f"seed {int(seed)}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 2.0},
    )


def _load_env_image(env_png_path: Path, upscale: int) -> "object":
    from PIL import Image

    img = Image.open(env_png_path).convert("RGB")
    if int(upscale) > 1:
        w, h = img.size
        img = img.resize((w * int(upscale), h * int(upscale)), resample=Image.NEAREST)
    return img


def render_task_cycle_png(out_png: Path, Zs: list[np.ndarray], color: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not Zs:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    alphas = _alphas_for(max(0, len(Zs) - 1))
    for j, Z in enumerate(Zs):
        if Z is None or Z.shape[0] < 2:
            continue
        a = alphas[j] if j < len(alphas) else 0.08
        lw = 1.6 if j == 0 else 1.0
        ax.plot(Z[:, 0], Z[:, 1], color=color, alpha=float(a), linewidth=float(lw))
    ax.set_xticks([])
    ax.set_yticks([])
    # Keep a full black box for consistency.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
    ax.grid(True, which="major", color="#D0D0D0", alpha=0.75, linewidth=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    fig.savefig(str(out_png), dpi=250)
    plt.close(fig)


def render_combined_png(
    *,
    out_png: Path,
    env_img,
    env_name: str,
    Zs_by_seed: list[tuple[int, list[np.ndarray]]],
    base_color: str,
    n_cols: int,
    env_upscale: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    n_show = min(int(n_cols), len(Zs_by_seed))
    if n_show <= 0:
        return

    # Larger canvas to avoid "shrinking" and to keep subplots readable.
    env_w = 4.0
    ax_w = 4.0
    ax_h = 4.0
    fig_w = env_w + n_show * ax_w
    fig_h = ax_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(1, n_show + 1, figure=fig, wspace=0.12, width_ratios=[env_w] + [ax_w] * n_show)

    ax_env = fig.add_subplot(gs[0, 0])
    ax_env.imshow(env_img)
    # Env name inside the image (top-right).
    if env_name:
        ax_env.text(
            0.98,
            0.98,
            str(env_name),
            transform=ax_env.transAxes,
            ha="right",
            va="top",
            fontsize=12,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 2.0},
        )
    ax_env.axis("off")

    # Build legend handles (baseline + variants) for the rightmost subplot.
    n_variants = max(0, len(Zs_by_seed[0][1]) - 1)
    alphas = _alphas_for(n_variants)
    handles = [
        Line2D([0], [0], color=base_color, alpha=float(alphas[0]), linewidth=2.0, label="baseline"),
    ]
    for i in range(n_variants):
        a = float(alphas[i + 1]) if i + 1 < len(alphas) else 0.08
        handles.append(Line2D([0], [0], color=base_color, alpha=a, linewidth=1.4, label=f"perturb {i+1}"))

    for i in range(n_show):
        seed, Zs = Zs_by_seed[i]
        ax = fig.add_subplot(gs[0, i + 1])

        all_Z = np.concatenate([z for z in Zs if z is not None and z.shape[0] >= 2], axis=0) if Zs else np.zeros((0, 2))
        for j, Z in enumerate(Zs):
            if Z is None or Z.shape[0] < 2:
                continue
            a = float(alphas[j]) if j < len(alphas) else 0.08
            lw = 1.8 if j == 0 else 1.1
            ax.plot(Z[:, 0], Z[:, 1], color=base_color, alpha=a, linewidth=lw)

        _setup_grid_and_ticks(ax, all_Z)
        _add_inside_pc_labels(ax)
        _add_inside_seed_label(ax, seed)

        ax.set_aspect("equal", adjustable="datalim")
        # Ensure full black frame (top/right included).
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(1.0)

        # Put legend on the rightmost subplot (upper right).
        if i == (n_show - 1):
            ax.legend(handles=handles, loc="upper right", fontsize=9, frameon=False, handlelength=2.5)

    # Do NOT use bbox_inches='tight' (keeps intended pixel size).
    fig.subplots_adjust(left=0.01, right=0.995, top=0.99, bottom=0.01, wspace=0.12)
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)


def _collect_Zs_by_seed(npz_path: Path, seeds: list[int]) -> list[tuple[int, list[np.ndarray]]]:
    out: list[tuple[int, list[np.ndarray]]] = []
    with _load_npz(npz_path) as z:
        for seed in seeds:
            Zs = _get_seed_Zs(z, int(seed))
            if Zs:
                out.append((int(seed), Zs))
    return out


def rerender_one_perturb_dir(
    perturb_dir: Path,
    *,
    n_cols: int,
    env_upscale: int,
    overwrite: bool,
    verbose: bool,
    out_root: Path,
    run_root_name: str,
) -> None:
    ds = _load_dataset(perturb_dir)
    if ds is None:
        if verbose:
            _log(f"Skip (no *-data.npz): {perturb_dir}")
        return

    Zs_by_seed = _collect_Zs_by_seed(ds.npz_path, ds.seeds)
    if not Zs_by_seed:
        if verbose:
            _log(f"Skip (no seed arrays in npz): {ds.npz_path}")
        return

    step_name = perturb_dir.parent.name  # e.g. 2026-01-28_201459_step
    out_base, out_tasks = _compute_out_dirs(
        out_root=out_root,
        run_root_name=run_root_name,
        env_name=ds.env_name or perturb_dir.parent.parent.name,
        step_name=step_name,
        arch_name=ds.arch_name or "arch",
    )
    _ensure_dir(out_tasks)

    if verbose:
        cfg_note = f", config={ds.config_path.name}" if ds.config_path else ""
        env_note = f", env_png={ds.env_png_path.name}" if ds.env_png_path else ", env_png=MISSING"
        _log(
            f"Render {ds.env_name}/{ds.arch_name}: seeds={len(Zs_by_seed)} variants={max(0, len(Zs_by_seed[0][1])-1)} "
            f"npz={ds.npz_path.name}{cfg_note}{env_note}"
        )
        _log(f"  out_dir={out_base}")

    # Copy reproducibility inputs next to outputs for convenience.
    # (do not overwrite unless overwrite=True)
    def _maybe_copy(src: Path | None, dst: Path) -> None:
        if src is None or (not src.exists()):
            return
        if dst.exists() and not overwrite:
            return
        _ensure_dir(dst.parent)
        shutil.copy2(src, dst)

    _maybe_copy(ds.npz_path, out_base / ds.npz_path.name)
    if ds.config_path:
        _maybe_copy(ds.config_path, out_base / ds.config_path.name)
    if ds.env_png_path:
        _maybe_copy(ds.env_png_path, out_base / ds.env_png_path.name)

    # Per-seed perturb plots.
    wrote = 0
    skipped = 0
    for seed, Zs in Zs_by_seed:
        seed_dir = _ensure_dir(out_tasks / f"seed_{int(seed)}")
        out_png = seed_dir / f"{ds.env_name}-{ds.arch_name}-seed{int(seed)}-cycle-perturb.png"
        if out_png.exists() and not overwrite:
            skipped += 1
            continue
        render_task_cycle_png(out_png, Zs, color=ds.base_color)
        wrote += 1
        if verbose:
            _log(f"  wrote {out_png.relative_to(out_root)}")

    # Combined plot (env + first N seeds).
    combined_png = out_base / f"{ds.env_name}-{ds.arch_name}-combined.png"
    if (not combined_png.exists()) or overwrite:
        if ds.env_png_path is None or (not ds.env_png_path.exists()):
            # If env.png missing, fall back to a blank canvas.
            from PIL import Image

            env_img = Image.new("RGB", (64 * env_upscale, 64 * env_upscale), color=(255, 255, 255))
        else:
            env_img = _load_env_image(ds.env_png_path, upscale=int(env_upscale))
        render_combined_png(
            out_png=combined_png,
            env_img=env_img,
            env_name=str(ds.env_name),
            Zs_by_seed=Zs_by_seed[: max(1, int(n_cols))],
            base_color=ds.base_color,
            n_cols=int(n_cols),
            env_upscale=int(env_upscale),
        )
        if verbose:
            _log(f"  wrote {combined_png.relative_to(out_root)} (n_cols={min(int(n_cols), len(Zs_by_seed))}, env_upscale={int(env_upscale)})")
    elif verbose:
        _log(f"  skip {combined_png.relative_to(out_root)} (exists; use --overwrite)")

    if verbose:
        _log(f"  done per-seed: wrote={wrote} skipped={skipped}")

    # Extra: for maze, also render a green version (same data, color override).
    if str(ds.env_name).strip().lower() == "maze":
        if verbose:
            _log("  extra: render maze green variant")
        wrote_g = 0
        skipped_g = 0
        for seed, Zs in Zs_by_seed:
            seed_dir = _ensure_dir(out_tasks / f"seed_{int(seed)}")
            out_png_g = seed_dir / f"{ds.env_name}-{ds.arch_name}-seed{int(seed)}-cycle-perturb-green.png"
            if out_png_g.exists() and not overwrite:
                skipped_g += 1
                continue
            render_task_cycle_png(out_png_g, Zs, color=MAZE_EXTRA_GREEN_COLOR)
            wrote_g += 1
            if verbose:
                _log(f"  wrote {out_png_g.relative_to(out_root)}")

        combined_png_g = out_base / f"{ds.env_name}-{ds.arch_name}-combined-green.png"
        if (not combined_png_g.exists()) or overwrite:
            if ds.env_png_path is None or (not ds.env_png_path.exists()):
                from PIL import Image

                env_img = Image.new("RGB", (64 * env_upscale, 64 * env_upscale), color=(255, 255, 255))
            else:
                env_img = _load_env_image(ds.env_png_path, upscale=int(env_upscale))
            render_combined_png(
                out_png=combined_png_g,
                env_img=env_img,
                env_name=str(ds.env_name),
                Zs_by_seed=Zs_by_seed[: max(1, int(n_cols))],
                base_color=MAZE_EXTRA_GREEN_COLOR,
                n_cols=int(n_cols),
                env_upscale=int(env_upscale),
            )
            if verbose:
                _log(f"  wrote {combined_png_g.relative_to(out_root)}")
        elif verbose:
            _log(f"  skip {combined_png_g.relative_to(out_root)} (exists; use --overwrite)")

        if verbose:
            _log(f"  done maze-green: wrote={wrote_g} skipped={skipped_g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-render perturb plots from saved NPZ data.")
    parser.add_argument(
        "--run_root",
        type=str,
        default="",
        help="If set, only scan this run root (e.g. dev_gru/limit_cycle_runs_rnn).",
    )
    parser.add_argument(
        "--run_roots",
        type=str,
        default="limit_cycle_runs,limit_cycle_runs_rnn,limit_cycle_runs_mamba",
        help="Comma-separated run roots under dev_gru/.",
    )
    parser.add_argument(
        "--envs",
        type=str,
        default="",
        help="Comma-separated env names. If empty, scan all env folders under each run root.",
    )
    parser.add_argument("--n_cols", type=int, default=3, help="Number of seed subplots in combined figure.")
    parser.add_argument("--env_upscale", type=int, default=8, help="Upscale factor for env image in combined figure.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNGs.")
    parser.add_argument(
        "--out_root",
        type=str,
        default="perturb_from_data_outputs",
        help="Output root directory (relative to dev_gru/ unless absolute).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce progress logging (only print a short summary per run root).",
    )
    args = parser.parse_args()

    dev_root = Path(__file__).resolve().parent
    out_root = _as_absolute_under_dev_root(dev_root, str(args.out_root))
    _ensure_dir(out_root)

    run_roots: list[str]
    if str(args.run_root).strip():
        run_roots = [str(args.run_root).strip()]
    else:
        run_roots = [s.strip() for s in str(args.run_roots).split(",") if s.strip()]

    total_dirs = 0
    total_envs = 0
    total_done = 0
    for rr in run_roots:
        run_root = (dev_root / rr).resolve()
        if not run_root.exists():
            _log(f"Skip run_root (missing): {run_root}")
            continue
        if str(args.envs).strip():
            env_names = [s.strip() for s in str(args.envs).split(",") if s.strip()]
        else:
            env_names = sorted([p.name for p in run_root.iterdir() if p.is_dir()])

        total_dirs += 1
        total_envs += len(env_names)
        _log(f"Scan run_root={run_root} envs={len(env_names)} (latest *_step only)")

        for env_name in env_names:
            perturb_dir = _guess_perturb_dir(run_root, env_name)
            if perturb_dir is None:
                if not bool(args.quiet):
                    _log(f"Skip env={env_name} (no latest perturb dir)")
                continue
            if not bool(args.quiet):
                # Example: /.../env/2026-01-28_..._step/perturb
                _log(f"env={env_name} step={perturb_dir.parent.name} perturb_dir={perturb_dir}")
            rerender_one_perturb_dir(
                perturb_dir,
                n_cols=int(args.n_cols),
                env_upscale=int(args.env_upscale),
                overwrite=bool(args.overwrite),
                verbose=not bool(args.quiet),
                out_root=out_root,
                run_root_name=Path(rr).name,
            )
            total_done += 1

    _log(f"Done. out_root={out_root} run_roots={total_dirs} envs_listed={total_envs} envs_processed={total_done}")


if __name__ == "__main__":
    main()

