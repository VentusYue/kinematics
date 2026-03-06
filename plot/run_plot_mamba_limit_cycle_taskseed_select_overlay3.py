import os
import sys
import json
import argparse
import heapq
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Optional progress bar (tqdm). If unavailable, we fall back to plain iteration.
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

# headless-safe plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

# Allow imports like `from level_replay...` when running from this folder.
sys.path.append("/root/backup/kinematics")

from level_replay.envs import make_lr_venv

# Reuse mamba limit-cycle helpers
from plot_mamba_limit_cycle_tail import build_recurrent_policy, compute_cycle_debug, draw_trajectory_overlap


@dataclass(frozen=True)
class Candidate:
    task_seed: int
    score: float
    is_cycle: bool
    period: int | None
    used_tail_steps: int
    tail_step_scale: float
    tail_std_mean: float
    H_tail: np.ndarray  # (T_tail, hidden_dim)


def _parse_task_seeds(task_seeds: str | None, seed_start: int, seed_end: int) -> List[int]:
    if task_seeds is not None and str(task_seeds).strip() != "":
        parts = [p.strip() for p in str(task_seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if len(seeds) == 0:
            raise ValueError("--task_seeds provided but parsed empty list")
        return seeds
    if int(seed_end) <= int(seed_start):
        raise ValueError("Require seed_end > seed_start when using range mode")
    return list(range(int(seed_start), int(seed_end)))


def _ckpt_stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in [".pt", ".pth", ".ckpt", ".tar"]:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def _tail_slice(X: np.ndarray, *, tail_frac: float, tail_steps: int | None) -> Tuple[np.ndarray, int]:
    T = int(X.shape[0])
    if tail_steps is not None and int(tail_steps) > 0:
        k = int(min(T, int(tail_steps)))
    else:
        frac = float(tail_frac)
        frac = max(0.0, min(1.0, frac))
        k = int(max(1, round(T * frac)))
    return X[-k:], k


def rollout_hidden(
    *,
    model_path: str,
    env_name: str,
    num_steps: int,
    device: torch.device,
    task_seed: int,
    env_seed: int,
    distribution_mode: str,
    paint_vel_info: bool,
    use_sequential_levels: bool,
    no_ret_normalization: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rollout a fixed task (level seed) for `num_steps` env steps.
    If done happens, env auto-resets (handled by vec env); we preserve RNN state, and
    update `masks` so the policy sees episode boundaries.
    Returns: (hidden, done_flags)
    """
    ckpt = torch.load(model_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    class _Args:
        pass

    args = _Args()
    args.env_name = env_name
    args.hidden_size = int(saved_args.get("hidden_size", 256))
    args.arch = str(saved_args.get("arch", "impala"))
    args.recurrent_type = str(saved_args.get("recurrent_type", "mamba"))
    args.mamba_d_state = int(saved_args.get("mamba_d_state", 16))
    args.mamba_d_conv = int(saved_args.get("mamba_d_conv", 4))
    args.mamba_n_layers = int(saved_args.get("mamba_n_layers", 1))
    args.mamba_dt_min = float(saved_args.get("mamba_dt_min", 1e-3))
    args.mamba_dt_max = float(saved_args.get("mamba_dt_max", 1e-1))
    args.no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    args.paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    args.use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[int(env_seed)],
        device=device,
        num_levels=1,
        start_level=int(task_seed),
        no_ret_normalization=bool(no_ret_normalization),
        distribution_mode=str(distribution_mode),
        paint_vel_info=bool(paint_vel_info),
        use_sequential_levels=bool(use_sequential_levels),
        level_sampler_args=None,
    )

    actor_critic = build_recurrent_policy(args, envs, device)
    actor_critic.load_state_dict(ckpt["model_state_dict"])
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    rnn_h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)

    hidden: List[np.ndarray] = []
    dones: List[int] = []
    for _ in range(int(num_steps)):
        with torch.no_grad():
            _v, action, _lp, rnn_h = actor_critic.act(obs, rnn_h, masks, deterministic=True)
        hidden.append(rnn_h[0].detach().cpu().numpy())
        obs, _r, done, _info = envs.step(action)
        dones.append(int(bool(done[0])))
        masks = torch.tensor([[0.0] if done[0] else [1.0]], device=device, dtype=torch.float32)

    try:
        envs.close()
    except Exception:
        pass

    return np.asarray(hidden, dtype=np.float32), np.asarray(dones, dtype=np.int64)


def _candidate_from_hidden(
    H_full: np.ndarray,
    done_full: np.ndarray,
    *,
    task_seed: int,
    tail_frac: float,
    tail_steps: int | None,
    tail_after_last_done: bool,
    min_period: int,
    max_period: int,
    close_factor: float,
    min_tail_step_scale: float,
    min_tail_std: float,
) -> Optional[Candidate]:
    H_tail0, used_tail0 = _tail_slice(H_full, tail_frac=float(tail_frac), tail_steps=tail_steps)
    start0 = int(H_full.shape[0] - used_tail0)
    done_tail0 = done_full[start0:] if done_full is not None else None

    if bool(tail_after_last_done) and done_tail0 is not None and done_tail0.size > 0 and int(np.any(done_tail0 != 0)):
        last_done_rel = int(np.max(np.nonzero(done_tail0 != 0)[0]))
        cut = int(last_done_rel + 1)
        H_tail = H_tail0[cut:]
        used_tail = int(H_tail.shape[0])
    else:
        H_tail = H_tail0
        used_tail = int(H_tail0.shape[0])

    diffs = np.diff(H_tail, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1) if diffs.size else np.asarray([])
    tail_step_scale = float(np.median(step_norms)) if step_norms.size else 0.0
    if not np.isfinite(tail_step_scale) or tail_step_scale <= 0:
        tail_step_scale = float(np.mean(step_norms)) if step_norms.size else 0.0
    if not np.isfinite(tail_step_scale):
        tail_step_scale = 0.0

    tail_std_mean = float(np.mean(np.std(H_tail, axis=0))) if H_tail.shape[0] > 1 else 0.0
    if float(tail_step_scale) < float(min_tail_step_scale) or float(tail_std_mean) < float(min_tail_std):
        return None

    cyc = compute_cycle_debug(
        H_tail,
        min_period=int(min_period),
        max_period=int(max_period),
        close_factor=float(close_factor),
        min_tail_step_scale=float(min_tail_step_scale),
        min_tail_std=float(min_tail_std),
    )
    period = int(cyc.best_period) if cyc.best_period is not None else None
    return Candidate(
        task_seed=int(task_seed),
        score=float(cyc.score),
        is_cycle=bool(cyc.is_cycle),
        period=period,
        used_tail_steps=int(used_tail),
        tail_step_scale=float(tail_step_scale),
        tail_std_mean=float(tail_std_mean),
        H_tail=H_tail,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "For ONE env+checkpoint: scan many task seeds, filter out unstable trajectories, "
            "and overlay-plot 3 limit cycles (each from a fixed task_seed) using a shared PCA space."
        )
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # rollout length and tail
    parser.add_argument("--num_steps", type=int, default=1000, help="Rollout length per task (reset on done).")
    parser.add_argument("--tail_frac", type=float, default=0.2, help="Plot last fraction of rollout.")
    parser.add_argument("--tail_steps", type=int, default=200, help="If >0, overrides tail_frac.")
    parser.add_argument(
        "--tail_after_last_done",
        type=int,
        default=1,
        help="If 1, cut tail to only include steps AFTER the last done in that tail window (avoid jumps).",
    )

    # environment controls (kept constant; task changes via start_level=task_seed)
    parser.add_argument("--env_seed", type=int, default=123)
    parser.add_argument("--distribution_mode", type=str, default="hard")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False)

    # seed search
    parser.add_argument("--task_seeds", type=str, default=None, help="Comma-separated list. If omitted, use range.")
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=2000)
    parser.add_argument("--max_tasks_to_try", type=int, default=400, help="Upper bound on evaluated seeds.")
    parser.add_argument("--num_cycles", type=int, default=3, help="How many cycles (tasks) to overlay.")

    # filtering / cycle heuristic
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--min_tail_step_scale", type=float, default=1e-3)
    parser.add_argument("--min_tail_std", type=float, default=1e-3)
    parser.add_argument("--require_cycle", type=int, default=1, help="1=require is_cycle, 0=allow best-effort fill.")

    # plotting
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--lw", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--standardize_per_seed", type=int, default=1, help="1=z-score each seed tail before shared PCA.")
    parser.add_argument("--robust_limits", type=int, default=1, help="1=use percentile limits for nicer framing.")

    # progress / logging
    parser.add_argument("--progress", type=int, default=1, help="1=show progress bar (if tqdm installed).")
    parser.add_argument("--log_every", type=int, default=10, help="Log status every N evaluated seeds.")
    parser.add_argument("--log_level", type=str, default="INFO", help="DEBUG/INFO/WARNING/ERROR")

    # output
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="If omitted: plot/mamba_limit_cycle_overlay_tasks/<env>/<ckpt_stem>/<timestamp>/",
    )

    args = parser.parse_args()
    device = torch.device(str(args.device))

    # logging
    log_level = str(getattr(args, "log_level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    log = logging.getLogger("overlay_limit_cycles")

    tail_steps = int(args.tail_steps)
    tail_steps = None if tail_steps <= 0 else tail_steps

    ckpt_stem = _ckpt_stem(str(args.model_path))
    run_name = os.path.basename(os.path.dirname(os.path.dirname(str(args.model_path))))
    out_root = (
        str(args.output_root)
        if args.output_root is not None
        else os.path.join(
            os.path.dirname(__file__),
            "mamba_limit_cycle_overlay_tasks",
            str(args.env_name),
            str(ckpt_stem),
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    )
    os.makedirs(out_root, exist_ok=True)

    seeds_all = _parse_task_seeds(args.task_seeds, int(args.seed_start), int(args.seed_end))
    seeds_all = seeds_all[: int(min(len(seeds_all), int(args.max_tasks_to_try)))]
    if len(seeds_all) == 0:
        raise ValueError("No task seeds to try (empty list after applying max_tasks_to_try).")

    keep_n = int(args.num_cycles)

    log.info("Output folder: %s", out_root)
    log.info(
        "Scan tasks: env=%s ckpt=%s num_steps=%d tail_steps=%s close_factor=%.3f require_cycle=%d",
        str(args.env_name),
        str(ckpt_stem),
        int(args.num_steps),
        str(tail_steps) if tail_steps is not None else f"frac={float(args.tail_frac):.3f}",
        float(args.close_factor),
        int(args.require_cycle),
    )
    log.info("Trying up to %d seeds. Need %d cycles.", len(seeds_all), keep_n)

    # min-heap to keep worst at top; compare by score (lower is better)
    heap_cycles: List[Tuple[float, int, Candidate]] = []
    heap_all: List[Tuple[float, int, Candidate]] = []
    tie = 0

    iterator = seeds_all
    use_pbar = bool(int(getattr(args, "progress", 1)) != 0 and tqdm is not None)
    if use_pbar:
        iterator = tqdm(seeds_all, desc="scan task_seed", unit="seed")  # type: ignore[assignment]

    tried = 0
    accepted = 0
    accepted_cycles = 0
    best_score_seen = float("inf")

    for s in iterator:
        tried += 1
        H_full, done_full = rollout_hidden(
            model_path=str(args.model_path),
            env_name=str(args.env_name),
            num_steps=int(args.num_steps),
            device=device,
            task_seed=int(s),
            env_seed=int(args.env_seed),
            distribution_mode=str(args.distribution_mode),
            paint_vel_info=bool(args.paint_vel_info),
            use_sequential_levels=bool(args.use_sequential_levels),
            no_ret_normalization=bool(args.no_ret_normalization),
        )

        cand = _candidate_from_hidden(
            H_full,
            done_full,
            task_seed=int(s),
            tail_frac=float(args.tail_frac),
            tail_steps=tail_steps,
            tail_after_last_done=bool(int(args.tail_after_last_done) != 0),
            min_period=int(args.min_period),
            max_period=int(args.max_period),
            close_factor=float(args.close_factor),
            min_tail_step_scale=float(args.min_tail_step_scale),
            min_tail_std=float(args.min_tail_std),
        )
        if cand is None or not np.isfinite(cand.score):
            if use_pbar:
                iterator.set_postfix(found=len(heap_cycles), tried=tried)  # type: ignore[attr-defined]
            continue

        accepted += 1
        if cand.score < best_score_seen:
            best_score_seen = float(cand.score)

        entry = (-float(cand.score), tie, cand)
        tie += 1

        heapq.heappush(heap_all, entry)
        if len(heap_all) > keep_n:
            heapq.heappop(heap_all)  # drop worst

        if bool(cand.is_cycle):
            accepted_cycles += 1
            heapq.heappush(heap_cycles, entry)
            if len(heap_cycles) > keep_n:
                heapq.heappop(heap_cycles)  # drop worst

        if use_pbar:
            iterator.set_postfix(
                found=len(heap_cycles),
                cyc=int(cand.is_cycle),
                score=f"{cand.score:.3f}",
                best=f"{best_score_seen:.3f}",
                tried=tried,
            )  # type: ignore[attr-defined]
        else:
            log_every = int(max(1, int(getattr(args, "log_every", 10))))
            if (accepted % log_every) == 0:
                log.info(
                    "progress: tried=%d accepted=%d cycles=%d best=%.3f last(seed=%d score=%.3f cyc=%d per=%s)",
                    tried,
                    accepted,
                    accepted_cycles,
                    float(best_score_seen),
                    int(cand.task_seed),
                    float(cand.score),
                    int(cand.is_cycle),
                    str(cand.period),
                )

        if len(heap_cycles) >= keep_n and bool(int(args.require_cycle) != 0):
            # We already have enough cycle-like candidates; keep scanning is optional.
            # We stop early to save time.
            log.info("Found %d/%d cycle-like candidates; stop early.", len(heap_cycles), keep_n)
            break

    best_cycles = sorted(heap_cycles, key=lambda x: -x[0])  # score asc
    best_all = sorted(heap_all, key=lambda x: -x[0])  # score asc

    selected: List[Candidate] = [c for _neg, _tie, c in best_cycles]
    seen = {int(c.task_seed) for c in selected}
    if len(selected) < keep_n:
        for _neg, _t, c in best_all:
            if int(c.task_seed) in seen:
                continue
            selected.append(c)
            seen.add(int(c.task_seed))
            if len(selected) >= keep_n:
                break

    if len(selected) == 0:
        raise RuntimeError(
            "No usable candidates found. Try increasing --max_tasks_to_try, "
            "loosening --close_factor, or lowering --min_tail_step_scale/--min_tail_std."
        )

    # Shared PCA space fitted on concatenated tails (optionally standardize per seed)
    Hs = [c.H_tail for c in selected]
    if bool(int(args.standardize_per_seed) != 0):
        Hs_norm = []
        for H in Hs:
            mu = np.mean(H, axis=0, keepdims=True)
            sd = np.std(H, axis=0, keepdims=True)
            sd = np.maximum(sd, 1e-6)
            Hs_norm.append((H - mu) / sd)
        H_cat = np.concatenate(Hs_norm, axis=0)
    else:
        H_cat = np.concatenate(Hs, axis=0)
    pca = PCA(n_components=2)
    Z_cat = pca.fit_transform(H_cat)
    evr = pca.explained_variance_ratio_

    # Split back
    Zs: List[np.ndarray] = []
    cursor = 0
    for c in selected:
        n = int(c.H_tail.shape[0])
        Zs.append(Z_cat[cursor : cursor + n])
        cursor += n

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for i, (c, Z) in enumerate(zip(selected, Zs)):
        color = colors[i % len(colors)]
        draw_trajectory_overlap(ax, Z[:, :2], color=color, alpha=float(args.alpha), lw=float(args.lw))
        # seed-colored markers for readability
        ax.scatter(Z[0, 0], Z[0, 1], s=34, c="white", edgecolors=color, linewidths=1.5, zorder=3)
        ax.scatter(Z[-1, 0], Z[-1, 1], s=40, c=color, edgecolors="k", linewidths=0.8, zorder=3, marker="X")
        label = f"seed={c.task_seed} cyc={int(c.is_cycle)} score={c.score:.3f} per={c.period}"
        ax.plot([], [], color=color, label=label)  # legend handle

    ax.set_xlabel(f"PC1 ({evr[0]:.3f})")
    ax.set_ylabel(f"PC2 ({evr[1]:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")

    if bool(int(args.robust_limits) != 0):
        P = np.concatenate([Z[:, :2] for Z in Zs], axis=0)
        x1, x2 = np.percentile(P[:, 0], [1.0, 99.0])
        y1, y2 = np.percentile(P[:, 1], [1.0, 99.0])
        pad_x = 0.1 * max(1e-6, float(x2 - x1))
        pad_y = 0.1 * max(1e-6, float(y2 - y1))
        ax.set_xlim(float(x1 - pad_x), float(x2 + pad_x))
        ax.set_ylim(float(y1 - pad_y), float(y2 + pad_y))

    used_tail_steps = int(selected[0].used_tail_steps)
    ax.set_title(
        f"Overlay stable tails: env={args.env_name} (mamba) | steps={int(args.num_steps)} | tail={used_tail_steps}\n"
        f"run={run_name} | close_factor={float(args.close_factor)}"
    )
    plt.tight_layout()

    seeds_str = "-".join(str(c.task_seed) for c in selected)
    out_png = os.path.join(
        out_root,
        f"overlay_limit_cycles_{args.env_name}_mamba_steps{int(args.num_steps)}_tail{used_tail_steps}_seeds{seeds_str}_{run_name}.png",
    )
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "env_name": str(args.env_name),
        "model_path": str(args.model_path),
        "ckpt_stem": str(ckpt_stem),
        "run_name": str(run_name),
        "device": str(args.device),
        "num_steps": int(args.num_steps),
        "tail_frac": float(args.tail_frac),
        "tail_steps": int(args.tail_steps),
        "used_tail_steps": int(used_tail_steps),
        "env_seed": int(args.env_seed),
        "distribution_mode": str(args.distribution_mode),
        "paint_vel_info": bool(args.paint_vel_info),
        "use_sequential_levels": bool(args.use_sequential_levels),
        "no_ret_normalization": bool(args.no_ret_normalization),
        "cycle": {
            "min_period": int(args.min_period),
            "max_period": int(args.max_period),
            "close_factor": float(args.close_factor),
            "min_tail_step_scale": float(args.min_tail_step_scale),
            "min_tail_std": float(args.min_tail_std),
            "require_cycle": bool(int(args.require_cycle) != 0),
        },
        "selected": [
            {
                "task_seed": int(c.task_seed),
                "is_cycle": bool(c.is_cycle),
                "score": float(c.score),
                "period": int(c.period) if c.period is not None else None,
                "tail_step_scale": float(c.tail_step_scale),
                "tail_std_mean": float(c.tail_std_mean),
            }
            for c in selected
        ],
        "pca": {
            "explained_variance_ratio": [float(x) for x in evr.tolist()],
            "mean": pca.mean_.tolist(),
            "components": pca.components_.tolist(),
        },
        "out_png": str(out_png),
    }
    out_json = out_png.replace(".png", ".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # also save a compact npz for later paper figure composition
    out_npz = out_png.replace(".png", ".npz")
    np.savez_compressed(
        out_npz,
        seeds=np.asarray([c.task_seed for c in selected], dtype=np.int64),
        scores=np.asarray([c.score for c in selected], dtype=np.float32),
        is_cycle=np.asarray([int(c.is_cycle) for c in selected], dtype=np.int64),
        periods=np.asarray([c.period if c.period is not None else -1 for c in selected], dtype=np.int64),
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        pca_evr=evr.astype(np.float32),
        **{f"Z_{i}": Z.astype(np.float32) for i, Z in enumerate(Zs)},
    )

    print(f"Saved overlay plot: {out_png}")
    print(f"Manifest: {out_json}")
    print(f"NPZ: {out_npz}")


if __name__ == "__main__":
    main()

