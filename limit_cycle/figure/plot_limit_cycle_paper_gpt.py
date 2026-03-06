"""
Paper-ready limit-cycle trajectory plots (2D + 3D) for recurrent (RNN/GRU) meta-RL policies.

What this script does
- If you pass a checkpoint (.tar), it rollouts a *fixed task seed* and collects recurrent hidden states.
- It saves a compact .npz containing raw hidden states + PCA projection + cycle metadata.
- It then renders two publication-style figures:
  - 2D: PC1-PC2 with "alpha accumulation" (overlaps get darker) + cycle highlighted
  - 3D: PC1-PC2-PC3 with the same visual logic

Design goal (paper)
- Early transient = light (low alpha)
- Later limit-cycle region = darker due to repeated overlap (+ a slightly higher alpha overlay)

Examples
1) GRU / CoinRun: collect across many trials (episodes) to show strong loop
   conda run -n ede python kinematics/limit_cycle/figure/plot_limit_cycle_paper_gpt.py \
     --ckpt_path /root/logs/ppo/meta-rl-coinrun-gru-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_197787648.tar \
     --env_name coinrun --recurrent_type gru --task_seed 719 --collect_all_trials \
     --stop_after_trials 501 --max_env_steps 200000 --out_dir kinematics/limit_cycle/figure/paper

2) RNN / Heist: plot a specific trial (episode index within the task)
   conda run -n ede python kinematics/limit_cycle/figure/plot_limit_cycle_paper_gpt.py \
     --ckpt_path /root/logs/ppo/meta-rl-heist-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199753728.tar \
     --env_name heist --recurrent_type rnn --task_seed 58 --target_trial 9 \
     --out_dir kinematics/limit_cycle/figure/paper

3) Use an existing npz (no rollout)
   conda run -n ede python kinematics/limit_cycle/figure/plot_limit_cycle_paper_gpt.py \
     --input_npz path/to/data.npz --out_dir kinematics/limit_cycle/figure/paper
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

try:
    from mpl_toolkits.mplot3d.art3d import Line3DCollection  # type: ignore
except Exception:  # pragma: no cover
    Line3DCollection = None  # type: ignore

import torch

# Allow imports like `from level_replay...` when running from this folder.
_THIS_DIR = Path(__file__).resolve().parent
_KINEMATICS_ROOT = _THIS_DIR.parent.parent  # /root/backup/kinematics
if str(_KINEMATICS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KINEMATICS_ROOT))

from level_replay.envs import make_lr_venv  # noqa: E402
from level_replay.model import Policy  # noqa: E402


def _set_paper_rcparams():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


@dataclass
class CycleDetectionResult:
    is_cycle: bool
    cycle_start: int
    period: int
    min_dist: float
    step_scale: float
    cycle_fraction: float
    score: float


def _infer_input_channels(model_state_dict: Dict[str, torch.Tensor]) -> int:
    """
    Infer Procgen input channels (3 vs 4) from the checkpoint.
    For our models, the earliest conv weight typically has shape [out_ch, in_ch, k, k].
    """
    candidates = []
    for k, v in model_state_dict.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 4:
            continue
        in_ch = int(v.shape[1])
        if in_ch in (3, 4):
            candidates.append((k, in_ch))
    if not candidates:
        return 3
    candidates.sort(key=lambda x: x[0])
    return int(candidates[0][1])


def detect_limit_cycle_tail_close(
    X: np.ndarray,
    *,
    min_period: int = 5,
    max_period: int = 800,
    close_factor: float = 0.75,
) -> CycleDetectionResult:
    """
    Visualization-oriented cycle heuristic:
    - find a lag (period) where x_{T-1} is close to x_{T-1-period}
    - estimate where repeating starts by walking backwards in multiples of period
    """
    if X.ndim != 2 or X.shape[0] < (min_period + 3):
        return CycleDetectionResult(False, 0, -1, float("inf"), float("nan"), 0.0, float("inf"))

    diffs = np.diff(X, axis=0)
    step_norms = np.linalg.norm(diffs, axis=1)
    step_scale = float(np.median(step_norms)) if step_norms.size > 0 else 0.0
    if not np.isfinite(step_scale) or step_scale <= 0:
        step_scale = float(np.mean(step_norms)) if step_norms.size > 0 else 1.0
        step_scale = float(step_scale) if step_scale > 0 else 1.0

    T = int(X.shape[0])
    max_period = int(min(max_period, T - 2))
    min_period = int(max(1, min_period))
    if max_period <= min_period:
        return CycleDetectionResult(False, 0, -1, float("inf"), step_scale, 0.0, float("inf"))

    lo = T - 1 - max_period
    hi = T - 1 - min_period
    cand = X[lo:hi]
    last = X[-1]
    dists = np.linalg.norm(cand - last[None, :], axis=1)
    j = int(np.argmin(dists))
    min_dist = float(dists[j])
    start_idx = int(lo + j)
    period = int((T - 1) - start_idx)

    is_cycle = bool(min_dist <= close_factor * step_scale)
    score = float(min_dist / max(1e-8, step_scale)) if np.isfinite(min_dist) else float("inf")
    if (not is_cycle) or period <= 0:
        return CycleDetectionResult(False, 0, int(period), float(min_dist), float(step_scale), 0.0, float(score))

    threshold = close_factor * step_scale * 2.0
    cycle_start = start_idx
    while cycle_start - period >= 0:
        prev = cycle_start - period
        if float(np.linalg.norm(X[cycle_start] - X[prev])) <= float(threshold):
            cycle_start = prev
        else:
            break

    cycle_fraction = float(T - cycle_start) / float(T)
    return CycleDetectionResult(
        True,
        int(cycle_start),
        int(period),
        float(min_dist),
        float(step_scale),
        float(cycle_fraction),
        float(score),
    )


def _segments_2d(XY: np.ndarray) -> np.ndarray:
    return np.stack([XY[:-1], XY[1:]], axis=1)


def _segments_3d(XYZ: np.ndarray) -> np.ndarray:
    return np.stack([XYZ[:-1], XYZ[1:]], axis=1)


def _add_linecollection_2d(ax, XY: np.ndarray, *, color: str, alpha: float, lw: float) -> None:
    if XY.shape[0] < 2:
        return
    segs = _segments_2d(XY)
    lc = LineCollection(segs, colors=[color], linewidths=lw, alpha=alpha)
    ax.add_collection(lc)
    ax.autoscale()


def _add_linecollection_3d(ax, XYZ: np.ndarray, *, color: str, alpha: float, lw: float) -> None:
    if XYZ.shape[0] < 2:
        return
    if Line3DCollection is None:
        for i in range(XYZ.shape[0] - 1):
            ax.plot(
                [XYZ[i, 0], XYZ[i + 1, 0]],
                [XYZ[i, 1], XYZ[i + 1, 1]],
                [XYZ[i, 2], XYZ[i + 1, 2]],
                color=color,
                alpha=alpha,
                linewidth=lw,
            )
        return
    segs = _segments_3d(XYZ)
    lc = Line3DCollection(segs, colors=[color], linewidths=lw, alpha=alpha)
    ax.add_collection3d(lc)


def build_recurrent_policy(
    *,
    obs_shape: Tuple[int, int, int],
    num_actions: int,
    device: torch.device,
    recurrent_type: str,
    hidden_size: int,
    arch: str,
) -> Policy:
    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=arch,
        base_kwargs={
            "recurrent": True,
            "hidden_size": int(hidden_size),
            "recurrent_type": str(recurrent_type),
        },
    )
    actor_critic.to(device)
    return actor_critic


def _attach_task_channel(obs3: torch.Tensor, *, seed: int, enabled: bool) -> torch.Tensor:
    if not enabled:
        return obs3
    expand = torch.full_like(obs3[:, :1, :, :], float(seed))
    return torch.cat([expand, obs3], dim=1)


def rollout_hidden(
    *,
    ckpt_path: str,
    env_name: str,
    device: torch.device,
    recurrent_type: str,
    task_seed: int,
    deterministic: bool,
    meta_attach_task_id: str,
    collect_all_trials: bool,
    stop_after_trials: Optional[int],
    target_trial: int,
    max_env_steps: int,
) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    arch = str(saved_args.get("arch", "impala"))
    hidden_size = int(saved_args.get("hidden_size", 256))

    no_ret_normalization = bool(saved_args.get("no_ret_normalization", False))
    distribution_mode = str(saved_args.get("distribution_mode", "easy"))
    paint_vel_info = bool(saved_args.get("paint_vel_info", False))
    use_sequential_levels = bool(saved_args.get("use_sequential_levels", False))
    reward_mode = str(saved_args.get("reward_mode", "env"))
    reward_step_penalty = float(saved_args.get("reward_step_penalty", 0.01))
    reward_success_speed_bonus = float(saved_args.get("reward_success_speed_bonus", 0.0))
    reward_success_speed_max_steps = int(saved_args.get("reward_success_speed_max_steps", 500))
    reward_success_threshold = float(saved_args.get("reward_success_threshold", 0.0))

    state_dict = ckpt["model_state_dict"]
    inferred_attach = bool(_infer_input_channels(state_dict) == 4)

    # Resolve whether we should attach task id channel.
    if isinstance(meta_attach_task_id, str):
        mode = meta_attach_task_id.lower().strip()
        if mode == "auto":
            meta_attach_task_id_resolved = inferred_attach
        elif mode in ("true", "1", "yes", "y"):
            meta_attach_task_id_resolved = True
        elif mode in ("false", "0", "no", "n"):
            meta_attach_task_id_resolved = False
        else:
            raise ValueError(f"Invalid --meta_attach_task_id: {meta_attach_task_id!r} (use auto|true|false)")
    else:
        meta_attach_task_id_resolved = bool(meta_attach_task_id)

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=env_name,
        seeds=[int(task_seed)],
        device=device,
        num_levels=1,
        start_level=int(task_seed),
        no_ret_normalization=no_ret_normalization,
        distribution_mode=distribution_mode,
        paint_vel_info=paint_vel_info,
        use_sequential_levels=use_sequential_levels,
        reward_mode=reward_mode,
        reward_step_penalty=reward_step_penalty,
        reward_success_speed_bonus=reward_success_speed_bonus,
        reward_success_speed_max_steps=reward_success_speed_max_steps,
        reward_success_threshold=reward_success_threshold,
        attach_task_id=False,
        level_sampler_args=None,
    )

    base_obs_shape = envs.observation_space.shape
    obs_shape = base_obs_shape
    if bool(meta_attach_task_id_resolved):
        obs_shape = (int(base_obs_shape[0]) + 1, int(base_obs_shape[1]), int(base_obs_shape[2]))

    actor_critic = build_recurrent_policy(
        obs_shape=obs_shape,
        num_actions=envs.action_space.n,
        device=device,
        recurrent_type=recurrent_type,
        hidden_size=hidden_size,
        arch=arch,
    )
    actor_critic.load_state_dict(state_dict, strict=True)
    actor_critic.eval()

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    hxs = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
    masks = torch.zeros(1, 1, device=device)  # task boundary at first step

    cur_trial = 0
    saw_target_trial = False
    total_trials = 0

    hidden_all, actions_all = [], []
    hidden_trial, actions_trial = [], []
    trial_boundaries = []

    for _t in range(int(max_env_steps)):
        with torch.no_grad():
            obs_in = _attach_task_channel(obs, seed=int(task_seed), enabled=bool(meta_attach_task_id_resolved))
            _v, action, _logp, hxs = actor_critic.act(obs_in, hxs, masks, deterministic=bool(deterministic))

        obs, _rew, done, _infos = envs.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]

        a0 = int(action.item()) if hasattr(action, "item") else int(action[0])
        h0 = hxs[0].detach().cpu().numpy()

        if bool(collect_all_trials):
            hidden_all.append(h0)
            actions_all.append(a0)

        if cur_trial == int(target_trial):
            saw_target_trial = True
            hidden_trial.append(h0)
            actions_trial.append(a0)

        masks = torch.ones(1, 1, device=device)  # keep hidden across episodes

        if bool(done[0]):
            total_trials += 1
            if bool(collect_all_trials):
                trial_boundaries.append(len(hidden_all))
                if stop_after_trials is not None and total_trials >= int(stop_after_trials):
                    break
            else:
                if saw_target_trial:
                    break
            cur_trial += 1
            obs = envs.reset()
            if isinstance(obs, tuple):
                obs = obs[0]

    envs.close()

    if bool(collect_all_trials):
        H = np.asarray(hidden_all, dtype=np.float32)
        A = np.asarray(actions_all, dtype=np.int64)
    else:
        H = np.asarray(hidden_trial, dtype=np.float32)
        A = np.asarray(actions_trial, dtype=np.int64)

    return dict(
        hidden=H,
        actions=A,
        env_name=str(env_name),
        recurrent_type=str(recurrent_type),
        arch=str(arch),
        hidden_size=int(hidden_size),
        ckpt_path=str(ckpt_path),
        task_seed=int(task_seed),
        target_trial=int(target_trial),
        meta_attach_task_id=bool(meta_attach_task_id_resolved),
        meta_attach_task_id_inferred=bool(inferred_attach),
        collect_all_trials=bool(collect_all_trials),
        stop_after_trials=(-1 if stop_after_trials is None else int(stop_after_trials)),
        total_trials=int(total_trials),
        trial_boundaries=np.asarray(trial_boundaries, dtype=np.int64),
        max_env_steps=int(max_env_steps),
        deterministic=bool(deterministic),
    )


def ensure_pca3(data: Dict[str, Any]) -> Dict[str, Any]:
    H = np.asarray(data["hidden"], dtype=np.float32)
    if H.ndim != 2 or H.shape[0] < 10:
        raise ValueError(f"Hidden trajectory too short for PCA: shape={H.shape}")

    if "pca" in data and np.asarray(data["pca"]).ndim == 2 and np.asarray(data["pca"]).shape[1] >= 3:
        Z = np.asarray(data["pca"], dtype=np.float32)[:, :3]
        evr = np.asarray(data.get("pca_explained_variance_ratio", [np.nan, np.nan, np.nan]), dtype=np.float32)
        if evr.size < 3:
            evr = np.pad(evr, (0, 3 - evr.size), constant_values=np.nan)
        return {**data, "pca": Z, "pca_explained_variance_ratio": evr[:3]}

    pca = PCA(n_components=3)
    Z = pca.fit_transform(H)
    return {
        **data,
        "pca": Z.astype(np.float32, copy=False),
        "pca_components": pca.components_.astype(np.float32, copy=False),
        "pca_mean": pca.mean_.astype(np.float32, copy=False),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32, copy=False),
    }


def plot_2d_and_3d(
    *,
    Z: np.ndarray,
    evr: np.ndarray,
    meta: Dict[str, Any],
    det: CycleDetectionResult,
    out_prefix: Path,
    color: str,
    alpha_transient: float,
    alpha_cycle: float,
    lw_transient: float,
    lw_cycle: float,
    elevate_cycle: bool,
    view_elev: float,
    view_azim: float,
    add_title: bool,
) -> Tuple[Path, Path, Path, Path]:
    _set_paper_rcparams()

    cs = int(max(0, min(det.cycle_start, Z.shape[0] - 1)))
    Z_pre = Z[: cs + 1]
    Z_cyc = Z[cs:]

    # 2D (PC1-PC2)
    fig2, ax2 = plt.subplots(figsize=(3.3, 3.0))
    _add_linecollection_2d(ax2, Z_pre[:, :2], color=color, alpha=alpha_transient, lw=lw_transient)
    _add_linecollection_2d(ax2, Z_cyc[:, :2], color=color, alpha=alpha_cycle, lw=lw_cycle)
    if elevate_cycle and Z_cyc.shape[0] >= 2:
        _add_linecollection_2d(ax2, Z_cyc[:, :2], color=color, alpha=min(1.0, alpha_cycle * 1.8), lw=lw_cycle * 1.15)

    ax2.scatter(Z[0, 0], Z[0, 1], s=10, c="white", edgecolors="k", linewidths=0.5, zorder=3)
    ax2.scatter(Z[-1, 0], Z[-1, 1], s=10, c="black", edgecolors="k", linewidths=0.5, zorder=3)

    ax2.set_xlabel(f"PC1 ({float(evr[0]):.3f})" if np.isfinite(evr[0]) else "PC1")
    ax2.set_ylabel(f"PC2 ({float(evr[1]):.3f})" if np.isfinite(evr[1]) else "PC2")
    ax2.grid(True, alpha=0.25)
    ax2.set_aspect("equal" if Z.shape[0] < 50000 else "auto")

    if add_title:
        ax2.set_title(f"{meta.get('env_name','?')} | {meta.get('recurrent_type','?')} | seed={meta.get('task_seed','?')}")
    else:
        txt = f"period≈{det.period}  frac={det.cycle_fraction:.0%}"
        ax2.text(
            0.02,
            0.98,
            txt,
            transform=ax2.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
        )

    out2_png = out_prefix.parent / (out_prefix.name + "_2d.png")
    out2_pdf = out2_png.with_suffix(".pdf")
    fig2.savefig(out2_png, dpi=450)
    fig2.savefig(out2_pdf)
    plt.close(fig2)

    # 3D (PC1-PC2-PC3)
    fig3 = plt.figure(figsize=(3.6, 3.3))
    ax3 = fig3.add_subplot(111, projection="3d")
    _add_linecollection_3d(ax3, Z_pre[:, :3], color=color, alpha=alpha_transient, lw=lw_transient)
    _add_linecollection_3d(ax3, Z_cyc[:, :3], color=color, alpha=alpha_cycle, lw=lw_cycle)
    if elevate_cycle and Z_cyc.shape[0] >= 2:
        _add_linecollection_3d(ax3, Z_cyc[:, :3], color=color, alpha=min(1.0, alpha_cycle * 1.6), lw=lw_cycle * 1.1)

    ax3.scatter(Z[0, 0], Z[0, 1], Z[0, 2], s=12, c="white", edgecolors="k", linewidths=0.5, depthshade=False)
    ax3.scatter(Z[-1, 0], Z[-1, 1], Z[-1, 2], s=12, c="black", edgecolors="k", linewidths=0.5, depthshade=False)

    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.set_zlabel("PC3")
    ax3.view_init(elev=float(view_elev), azim=float(view_azim))

    try:
        ax3.xaxis.pane.set_alpha(0.0)
        ax3.yaxis.pane.set_alpha(0.0)
        ax3.zaxis.pane.set_alpha(0.0)
    except Exception:
        pass
    ax3.grid(False)

    out3_png = out_prefix.parent / (out_prefix.name + "_3d.png")
    out3_pdf = out3_png.with_suffix(".pdf")
    fig3.savefig(out3_png, dpi=450)
    fig3.savefig(out3_pdf)
    plt.close(fig3)

    return out2_png, out2_pdf, out3_png, out3_pdf


def _default_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _stem_from_meta(meta: Dict[str, Any]) -> str:
    env_name = str(meta.get("env_name", "env"))
    rec = str(meta.get("recurrent_type", "rec"))
    seed = int(meta.get("task_seed", -1))
    if bool(meta.get("collect_all_trials", False)):
        total_trials = int(meta.get("total_trials", 0))
        return f"paper_limit_cycle_{env_name}_{rec}_seed{seed}_alltrials{total_trials}"
    trial = int(meta.get("target_trial", -1))
    return f"paper_limit_cycle_{env_name}_{rec}_seed{seed}_trial{trial}"


def save_npz(out_npz: Path, data: Dict[str, Any]) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, str):
            payload[k] = np.asarray(v)
        else:
            payload[k] = v
    np.savez_compressed(out_npz, **payload)


def load_npz(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    out: Dict[str, Any] = {}
    for k in d.files:
        v = d[k]
        if isinstance(v, np.ndarray) and v.shape == () and v.dtype == object:
            out[k] = v.item()
        else:
            out[k] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_npz", type=str, default="", help="If set, load this .npz and only plot.")
    p.add_argument("--ckpt_path", type=str, default="", help="Checkpoint .tar path (if generating data).")
    p.add_argument("--env_name", type=str, default="", help="Procgen env name (if generating data).")
    p.add_argument("--recurrent_type", type=str, default="rnn", choices=["rnn", "gru"])
    p.add_argument("--device", type=str, default=_default_device())

    p.add_argument("--task_seed", type=int, default=0)
    p.add_argument(
        "--meta_attach_task_id",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="Whether to append task-id channel to obs. Default=auto (infer from checkpoint).",
    )
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--max_env_steps", type=int, default=50000)
    p.add_argument("--target_trial", type=int, default=9)
    p.add_argument("--collect_all_trials", action="store_true", default=False)
    p.add_argument("--stop_after_trials", type=int, default=-1)

    p.add_argument("--min_period", type=int, default=5)
    p.add_argument("--max_period", type=int, default=800)
    p.add_argument("--close_factor", type=float, default=0.75)
    p.add_argument("--color", type=str, default="#0B2E6B")
    p.add_argument("--alpha_transient", type=float, default=0.035)
    p.add_argument("--alpha_cycle", type=float, default=0.10)
    p.add_argument("--lw_transient", type=float, default=0.9)
    p.add_argument("--lw_cycle", type=float, default=1.15)
    p.add_argument("--elevate_cycle", action="store_true", default=True)
    p.add_argument("--view_elev", type=float, default=18.0)
    p.add_argument("--view_azim", type=float, default=-58.0)
    p.add_argument("--add_title", action="store_true", default=False)

    p.add_argument("--out_dir", type=str, default=str(_THIS_DIR / "paper"))
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_npz:
        data = load_npz(Path(args.input_npz).resolve())
    else:
        if not args.ckpt_path or not args.env_name:
            raise SystemExit("Need --input_npz OR (--ckpt_path and --env_name).")
        stop_trials = None if int(args.stop_after_trials) <= 0 else int(args.stop_after_trials)
        data = rollout_hidden(
            ckpt_path=str(args.ckpt_path),
            env_name=str(args.env_name),
            device=torch.device(str(args.device)),
            recurrent_type=str(args.recurrent_type),
            task_seed=int(args.task_seed),
            deterministic=bool(args.deterministic),
            meta_attach_task_id=str(args.meta_attach_task_id),
            collect_all_trials=bool(args.collect_all_trials),
            stop_after_trials=stop_trials,
            target_trial=int(args.target_trial),
            max_env_steps=int(args.max_env_steps),
        )

    data = ensure_pca3(data)
    H = np.asarray(data["hidden"], dtype=np.float32)
    Z = np.asarray(data["pca"], dtype=np.float32)[:, :3]
    evr = np.asarray(data.get("pca_explained_variance_ratio", [np.nan, np.nan, np.nan]), dtype=np.float32)
    if evr.size < 3:
        evr = np.pad(evr, (0, 3 - evr.size), constant_values=np.nan)

    det = detect_limit_cycle_tail_close(
        H,
        min_period=int(args.min_period),
        max_period=int(args.max_period),
        close_factor=float(args.close_factor),
    )

    stem = _stem_from_meta(data)
    out_npz = out_dir / f"{stem}.npz"
    save_npz(
        out_npz,
        {
            **data,
            "cycle_is_cycle": bool(det.is_cycle),
            "cycle_start_idx": int(det.cycle_start),
            "cycle_period": int(det.period),
            "cycle_min_dist": float(det.min_dist),
            "cycle_step_scale": float(det.step_scale),
            "cycle_fraction": float(det.cycle_fraction),
            "cycle_score": float(det.score),
        },
    )

    out_prefix = out_dir / stem
    out2_png, out2_pdf, out3_png, out3_pdf = plot_2d_and_3d(
        Z=Z,
        evr=evr,
        meta=data,
        det=det,
        out_prefix=out_prefix,
        color=str(args.color),
        alpha_transient=float(args.alpha_transient),
        alpha_cycle=float(args.alpha_cycle),
        lw_transient=float(args.lw_transient),
        lw_cycle=float(args.lw_cycle),
        elevate_cycle=bool(args.elevate_cycle),
        view_elev=float(args.view_elev),
        view_azim=float(args.view_azim),
        add_title=bool(args.add_title),
    )

    print(f"Saved data: {out_npz}")
    print(f"Saved 2D:   {out2_png}  |  {out2_pdf}")
    print(f"Saved 3D:   {out3_png}  |  {out3_pdf}")


if __name__ == "__main__":
    main()

