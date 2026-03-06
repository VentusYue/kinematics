#!/usr/bin/env python3
"""
Fig32-style Lyapunov / FTLI analysis for Procgen meta-RL policies (GRU / Mamba).

Design goals (vs older attempts):
- **Closed-loop**: both trajectories interact with the real env (no replayed obs).
- **Single perturbation** per task: once we are on-policy, clone state, perturb ONE branch.
- **Recovery window** then measure FTLI over a fixed horizon.
- **Vectorized**: run many tasks in parallel as 2*N envs (ref, pert) to make it feasible.

Outputs:
- fig32.png / fig32.pdf (histogram + LE-vs-epsilon)
- fig32_data.npz with raw FTLI samples and sweep results
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import sys
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add project root to sys.path (so `level_replay` is importable when run as a script)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Repo imports (after sys.path fix)
from level_replay.model import Policy, SimplePolicy
from level_replay.envs import _resolve_procgen_assets_root

# Procgen / baselines vec env wrappers
from procgen import ProcgenEnv
from baselines.common.vec_env import VecExtractDictObs, VecMonitor

# procgen-tools state parser/serializer (named "maze" but works across many games)
PROCGEN_TOOLS_PATH = "/root/test/procgen-tools-main"
if PROCGEN_TOOLS_PATH not in os.sys.path:
    os.sys.path.insert(0, PROCGEN_TOOLS_PATH)
try:
    from procgen_tools import maze as procgen_state_tools

    HAS_PROCGEN_TOOLS = True
except Exception:
    procgen_state_tools = None
    HAS_PROCGEN_TOOLS = False


@dataclass
class ExpMeta:
    env_name: str
    distribution_mode: str
    arch: str
    hidden_size: int
    recurrent_type: str  # "gru" | "mamba"
    recurrent_state_size: int
    # optional
    attach_task_id: bool = False
    mamba_d_state: int = 4
    mamba_d_conv: int = 4
    mamba_n_layers: int = 1
    mamba_dt_min: float = 1e-3
    mamba_dt_max: float = 1e-1


def _load_routes_meta(exp_dir: str) -> Dict[str, Any]:
    p = os.path.join(exp_dir, "data", "routes.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing routes.npz at {p}")
    d = np.load(p, allow_pickle=True)
    meta = {}
    if "meta" in d.files:
        meta = d["meta"].item()
        if meta is None:
            meta = {}
    return dict(meta)


def _find_model_ckpt(exp_dir: str) -> Optional[str]:
    """
    Heuristic: parse logs/run.log for "Model: /path/to/model.tar".
    """
    for log_name in ("run.log", "analysis.log", "analysis_extra.log"):
        lp = os.path.join(exp_dir, "logs", log_name)
        if not os.path.exists(lp):
            continue
        txt = open(lp, "r", encoding="utf-8", errors="ignore").read()
        m = re.search(r"Model:\s+([/][^\s]+\.tar)", txt)
        if m and os.path.exists(m.group(1)):
            return m.group(1)
    # common fallbacks
    for cand in (
        os.path.join(exp_dir, "model.tar"),
        os.path.join(exp_dir, "model_best.tar"),
        os.path.join(exp_dir, "models", "model.tar"),
    ):
        if os.path.exists(cand):
            return cand
    return None


def _infer_meta(exp_dir: str, model_ckpt: Optional[str]) -> ExpMeta:
    meta = _load_routes_meta(exp_dir)

    env_name = str(meta.get("env_name", "maze"))
    distribution_mode = str(meta.get("distribution_mode", "easy"))
    arch = str(meta.get("arch", "large"))
    hidden_size = int(meta.get("hidden_size", 256))
    recurrent_type = str(meta.get("recurrent_type", "gru"))
    recurrent_state_size = int(meta.get("recurrent_state_size", hidden_size))

    attach_task_id = bool(meta.get("meta_attach_task_id", False) or meta.get("attach_task_id", False))

    mamba_d_state = int(meta.get("mamba_d_state", 4))
    mamba_d_conv = int(meta.get("mamba_d_conv", 4))
    mamba_n_layers = int(meta.get("mamba_n_layers", 1))
    mamba_dt_min = float(meta.get("mamba_dt_min", 1e-3))
    mamba_dt_max = float(meta.get("mamba_dt_max", 1e-1))

    # Prefer checkpoint "args" if present (covers attach_task_id etc.)
    if model_ckpt and os.path.exists(model_ckpt):
        try:
            ckpt = torch.load(model_ckpt, map_location="cpu", weights_only=False)
            args = ckpt.get("args", None) if isinstance(ckpt, dict) else None
            if isinstance(args, dict):
                attach_task_id = bool(
                    args.get("meta_attach_task_id", attach_task_id) or args.get("attach_task_id", attach_task_id)
                )
                arch = str(args.get("arch", arch))
                hidden_size = int(args.get("hidden_size", hidden_size))
                recurrent_type = str(args.get("recurrent_type", recurrent_type))
                # mamba
                mamba_d_state = int(args.get("mamba_d_state", mamba_d_state))
                mamba_d_conv = int(args.get("mamba_d_conv", mamba_d_conv))
                mamba_n_layers = int(args.get("mamba_n_layers", mamba_n_layers))
                mamba_dt_min = float(args.get("mamba_dt_min", mamba_dt_min))
                mamba_dt_max = float(args.get("mamba_dt_max", mamba_dt_max))
        except Exception:
            pass

    return ExpMeta(
        env_name=env_name,
        distribution_mode=distribution_mode,
        arch=arch,
        hidden_size=hidden_size,
        recurrent_type=recurrent_type,
        recurrent_state_size=recurrent_state_size,
        attach_task_id=attach_task_id,
        mamba_d_state=mamba_d_state,
        mamba_d_conv=mamba_d_conv,
        mamba_n_layers=mamba_n_layers,
        mamba_dt_min=mamba_dt_min,
        mamba_dt_max=mamba_dt_max,
    )


def _build_model(meta: ExpMeta, device: torch.device, model_ckpt: Optional[str], random_weights: bool) -> Policy:
    """
    Build a Policy compatible with training checkpoints.
    """
    obs_shape = (3 + (1 if meta.attach_task_id else 0), 64, 64)
    num_actions = 15

    if meta.arch == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs: Dict[str, Any] = {
            "recurrent": True,
            "hidden_size": meta.hidden_size,
            "recurrent_type": meta.recurrent_type,
        }
        if meta.recurrent_type == "mamba":
            base_kwargs.update(
                dict(
                    mamba_d_state=meta.mamba_d_state,
                    mamba_d_conv=meta.mamba_d_conv,
                    mamba_n_layers=meta.mamba_n_layers,
                    mamba_dt_min=meta.mamba_dt_min,
                    mamba_dt_max=meta.mamba_dt_max,
                )
            )
        actor_critic = Policy(obs_shape, num_actions, arch=meta.arch, base_kwargs=base_kwargs)

    actor_critic.to(device)

    if (not random_weights) and model_ckpt and os.path.exists(model_ckpt):
        ckpt = torch.load(model_ckpt, map_location=device, weights_only=False)
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                actor_critic.load_state_dict(ckpt["state_dict"])
            elif "model_state_dict" in ckpt:
                actor_critic.load_state_dict(ckpt["model_state_dict"])
            else:
                # sometimes the dict itself is state_dict
                actor_critic.load_state_dict(ckpt)
        else:
            actor_critic.load_state_dict(ckpt)

    actor_critic.eval()
    return actor_critic


def _unwrap_to_procgen_gym3(venv) -> Any:
    """
    Unwrap baselines VecEnv wrappers to reach ProcgenGym3Env (has callmethod/observe).
    """
    inner = venv
    for _ in range(64):
        if hasattr(inner, "env") and hasattr(inner.env, "callmethod") and hasattr(inner.env, "observe"):
            return inner.env
        if hasattr(inner, "venv"):
            inner = inner.venv
        else:
            break
    # Fallback: some wrappers expose callmethod directly
    return getattr(inner, "env", inner)


def _extract_xy_from_state_bytes(state_bytes: bytes) -> Tuple[float, float]:
    if not HAS_PROCGEN_TOOLS or procgen_state_tools is None:
        return (float("nan"), float("nan"))
    st = procgen_state_tools.EnvState(state_bytes)
    vals = st.state_vals
    try:
        e0 = vals["ents"][0]
        return (float(e0["x"].val), float(e0["y"].val))
    except Exception:
        return (float("nan"), float("nan"))


def _shift_xy_in_state_bytes(state_bytes: bytes, *, env_name: str, dx: float, dy: float) -> bytes:
    """
    Physical perturbation by editing env state bytes.

    IMPORTANT:
    - `procgen_tools.maze` serialization is **maze-specific** (template-based).
      Using it to write bytes for other games can corrupt state and crash procgen.
    - Therefore we only apply **write-based** perturbations for `env_name=="maze"`.
      For other games we return bytes unchanged (neural-only perturbation).
    """
    if not HAS_PROCGEN_TOOLS or procgen_state_tools is None:
        return state_bytes
    if str(env_name) != "maze":
        return state_bytes
    try:
        st = procgen_state_tools.EnvState(state_bytes)
        r, c = st.mouse_pos  # (row, col) in outer grid coords
        # Interpret dx/dy as "cell steps" for maze.
        dr = int(np.round(dx))
        dc = int(np.round(dy))
        st.set_mouse_pos(int(r + dr), int(c + dc))
        return st.state_bytes
    except Exception:
        return state_bytes


def _obs_to_torch(obs_nhwc_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(obs_nhwc_u8, dtype=np.uint8)).to(device=device)
    x = x.permute(0, 3, 1, 2).contiguous().float() / 255.0
    return x


def _maybe_attach_task_id(obs: torch.Tensor, task_seeds: torch.Tensor, attach: bool) -> torch.Tensor:
    if not attach:
        return obs
    # Same convention as VecPyTorchProcgen._attach_seeds: broadcast seed into an extra channel.
    s = task_seeds.view(-1, 1, 1, 1).to(device=obs.device, dtype=torch.float32)
    s = s.expand(obs.size(0), 1, obs.size(2), obs.size(3))
    return torch.cat([s, obs], dim=1)


@torch.inference_mode()
def _act(actor_critic: Policy, obs: torch.Tensor, hxs: torch.Tensor, deterministic: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    masks = torch.ones(obs.size(0), 1, device=obs.device)
    _, action, _, hxs_new = actor_critic.act(obs, hxs, masks, deterministic=deterministic)
    return action, hxs_new


def _ftli_from_deltas(d: np.ndarray, eps: float = 1e-12) -> float:
    d = np.asarray(d, dtype=np.float64)
    if d.size < 2:
        return float("nan")
    d0 = np.maximum(d[:-1], eps)
    d1 = np.maximum(d[1:], eps)
    lr = np.log(d1 / d0)
    lr = lr[np.isfinite(lr)]
    return float(np.mean(lr)) if lr.size > 0 else float("nan")


def _primary_le_mode(samples: np.ndarray, bins: int = 30) -> float:
    s = np.asarray(samples, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    hist, edges = np.histogram(s, bins=bins)
    k = int(np.argmax(hist))
    return float(0.5 * (edges[k] + edges[k + 1]))


def _run_task_batch_ftli(
    *,
    actor_critic: Policy,
    meta: ExpMeta,
    device: torch.device,
    task_seeds: Sequence[int],
    epsilon_h: float,
    q_shift: float,
    h_unit: float,
    q_unit: float,
    adapt_episodes: int,
    pre_perturb_steps: int,
    recovery_steps: int,
    K: int,
    deterministic: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Run B tasks in parallel as 2*B envs: index 2*i is reference, 2*i+1 perturbed.
    Returns FTLI per task (B,).
    """
    B = int(len(task_seeds))
    if B <= 0:
        return np.array([], dtype=np.float64)
    N = 2 * B

    # Build env
    venv = ProcgenEnv(
        num_envs=N,
        env_name=meta.env_name,
        num_levels=1,
        start_level=0,
        distribution_mode=meta.distribution_mode,
        resource_root=_resolve_procgen_assets_root(),
    )
    venv = VecExtractDictObs(venv, "rgb")
    venv = VecMonitor(venv=venv, filename=None, keep_buf=100)

    raw = _unwrap_to_procgen_gym3(venv)

    # Seed per env (pair shares same seed)
    seeds_env = np.zeros(N, dtype=np.int64)
    for i, s in enumerate(task_seeds):
        seeds_env[2 * i] = int(s)
        seeds_env[2 * i + 1] = int(s)
    for e in range(N):
        if hasattr(venv, "seed"):
            venv.seed(int(seeds_env[e]), e)

    obs = venv.reset()  # (N, H, W, C) uint8
    obs_t = _obs_to_torch(obs, device=device)
    obs_t = _maybe_attach_task_id(obs_t, torch.from_numpy(seeds_env).to(device), meta.attach_task_id)

    # Hidden state
    hxs = torch.zeros(N, meta.recurrent_state_size, device=device, dtype=torch.float32)

    # ===== Phase 1: adaptation episodes (run until each env completed adapt_episodes episodes) =====
    ep_done_counts = np.zeros(N, dtype=np.int32)
    # Safety cap (avoid infinite loops on stuck envs)
    max_adapt_steps = int(max(5000, adapt_episodes * 1200))
    for _ in range(max_adapt_steps):
        if np.all(ep_done_counts >= adapt_episodes):
            break
        action, hxs = _act(actor_critic, obs_t, hxs, deterministic=deterministic)
        obs, _, done, infos = venv.step(action.squeeze(1).detach().cpu().numpy())
        obs_t = _obs_to_torch(obs, device=device)
        obs_t = _maybe_attach_task_id(obs_t, torch.from_numpy(seeds_env).to(device), meta.attach_task_id)
        # update episode counts from VecMonitor "episode" key when present
        for e, info in enumerate(infos):
            if isinstance(info, dict) and "episode" in info:
                ep_done_counts[e] += 1

    # ===== Phase 2: pre-perturb roll-in (on-policy, stable) =====
    for _ in range(int(pre_perturb_steps)):
        action, hxs = _act(actor_critic, obs_t, hxs, deterministic=deterministic)
        obs, _, _, _ = venv.step(action.squeeze(1).detach().cpu().numpy())
        obs_t = _obs_to_torch(obs, device=device)
        obs_t = _maybe_attach_task_id(obs_t, torch.from_numpy(seeds_env).to(device), meta.attach_task_id)

    # ===== Clone and perturb (single shot) =====
    if HAS_PROCGEN_TOOLS and raw is not None and hasattr(raw, "callmethod"):
        sb_list: List[bytes] = list(raw.callmethod("get_state"))
        # clone ref -> pert for each pair
        for i in range(B):
            sb_list[2 * i + 1] = sb_list[2 * i]
        # apply physical shifts on pert branch (maze-only; safe write)
        if meta.env_name == "maze" and float(q_shift) != 0.0:
            for i in range(B):
                dx = float(q_shift) * float(rng.choice([-1.0, 1.0]))
                dy = float(q_shift) * float(rng.choice([-1.0, 1.0]))
                sb_list[2 * i + 1] = _shift_xy_in_state_bytes(
                    sb_list[2 * i + 1],
                    env_name=meta.env_name,
                    dx=dx,
                    dy=dy,
                )
        raw.callmethod("set_state", sb_list)
        # refresh obs from raw (so the perturb affects the next act call)
        _, obs_dict, _ = raw.observe()
        obs = obs_dict["rgb"]
        obs_t = _obs_to_torch(obs, device=device)
        obs_t = _maybe_attach_task_id(obs_t, torch.from_numpy(seeds_env).to(device), meta.attach_task_id)

    # clone hidden and perturb hidden on pert branch
    #
    # NOTE: tensors returned under torch.inference_mode() are "inference tensors"
    # and cannot be modified in-place outside inference mode. Clone here to get
    # a normal tensor before doing the paired-copy / perturb.
    hxs = hxs.detach().clone()
    # Copy ref -> pert for all tasks at once.
    hxs[1::2] = hxs[0::2]
    if epsilon_h > 0:
        for i in range(B):
            noise = torch.from_numpy(
                rng.choice([-1.0, 1.0], size=(meta.recurrent_state_size,)).astype(np.float32)
            ).to(device)
            hxs[2 * i + 1] = (hxs[2 * i + 1] + float(epsilon_h) * noise).float()

    # ===== Phase 3: recovery + measurement =====
    T_total = int(recovery_steps + K + 1)
    deltas = np.zeros((B, T_total), dtype=np.float64)

    for t in range(T_total):
        # compute delta_t for each task pair
        # hidden component in torch for speed
        h_ref = hxs[0::2]
        h_pert = hxs[1::2]
        hd = (h_ref - h_pert) / float(h_unit)
        hd2 = torch.sum(hd * hd, dim=-1)  # (B,)

        # position component from state bytes
        if HAS_PROCGEN_TOOLS and raw is not None and hasattr(raw, "callmethod"):
            sb_list = list(raw.callmethod("get_state"))
            xy_ref = np.zeros((B, 2), dtype=np.float32)
            xy_pert = np.zeros((B, 2), dtype=np.float32)
            for i in range(B):
                xy_ref[i] = np.asarray(_extract_xy_from_state_bytes(sb_list[2 * i]), dtype=np.float32)
                xy_pert[i] = np.asarray(_extract_xy_from_state_bytes(sb_list[2 * i + 1]), dtype=np.float32)
            qd = (xy_ref - xy_pert) / float(q_unit)
            qd2 = torch.from_numpy(np.sum(qd * qd, axis=-1)).to(device=device, dtype=torch.float32)
        else:
            qd2 = torch.zeros(B, device=device, dtype=torch.float32)

        d = torch.sqrt(hd2 + qd2 + 1e-12).detach().cpu().numpy()
        deltas[:, t] = d

        # step envs
        action, hxs = _act(actor_critic, obs_t, hxs, deterministic=deterministic)
        obs, _, _, _ = venv.step(action.squeeze(1).detach().cpu().numpy())
        obs_t = _obs_to_torch(obs, device=device)
        obs_t = _maybe_attach_task_id(obs_t, torch.from_numpy(seeds_env).to(device), meta.attach_task_id)

    # FTLI uses post-recovery window of length K (needs K+1 deltas)
    ftli = np.zeros(B, dtype=np.float64)
    for i in range(B):
        window = deltas[i, int(recovery_steps) : int(recovery_steps) + int(K) + 1]
        ftli[i] = _ftli_from_deltas(window)

    try:
        venv.close()
    except Exception:
        pass
    return ftli


def _compute_ftli_distribution(
    *,
    actor_critic: Policy,
    meta: ExpMeta,
    device: torch.device,
    epsilon_h: float,
    q_shift: float,
    num_tasks: int,
    seed_offset: int,
    batch_tasks: int,
    h_unit: float,
    q_unit: float,
    adapt_episodes: int,
    pre_perturb_steps: int,
    recovery_steps: int,
    K: int,
    deterministic: bool,
    rng_seed: int,
    progress_desc: Optional[str] = None,
    tqdm_position: int = 0,
    tqdm_leave: bool = True,
    show_progress: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(int(rng_seed))
    out: List[float] = []
    remaining = int(num_tasks)
    cur_seed = int(seed_offset)
    pbar = None
    if show_progress:
        desc = progress_desc or f"FTLI eps={float(epsilon_h):.3f}"
        pbar = tqdm(total=int(num_tasks), desc=desc, position=int(tqdm_position), leave=bool(tqdm_leave))
    while remaining > 0:
        b = min(int(batch_tasks), remaining)
        task_seeds = list(range(cur_seed, cur_seed + b))
        cur_seed += b
        remaining -= b

        ftli_b = _run_task_batch_ftli(
            actor_critic=actor_critic,
            meta=meta,
            device=device,
            task_seeds=task_seeds,
            epsilon_h=epsilon_h,
            q_shift=q_shift,
            h_unit=h_unit,
            q_unit=q_unit,
            adapt_episodes=adapt_episodes,
            pre_perturb_steps=pre_perturb_steps,
            recovery_steps=recovery_steps,
            K=K,
            deterministic=deterministic,
            rng=rng,
        )
        out.extend([float(x) for x in ftli_b if np.isfinite(x)])
        if pbar is not None:
            pbar.update(int(b))
    if pbar is not None:
        pbar.close()
    return np.asarray(out, dtype=np.float64)


def _compute_le_vs_epsilon(
    *,
    actor_critic: Policy,
    meta: ExpMeta,
    device: torch.device,
    epsilon_range: np.ndarray,
    q_shift: float,
    num_tasks: int,
    num_repeats: int,
    batch_tasks: int,
    h_unit: float,
    q_unit: float,
    adapt_episodes: int,
    pre_perturb_steps: int,
    recovery_steps: int,
    K: int,
    deterministic: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[np.ndarray]]]:
    means: List[float] = []
    stds: List[float] = []
    raw: List[List[np.ndarray]] = []

    for j, eps in enumerate(tqdm(epsilon_range, desc="LE vs epsilon", position=0, leave=True)):
        reps: List[float] = []
        rep_samples: List[np.ndarray] = []
        for r in range(int(num_repeats)):
            seed_offset = r * int(num_tasks) * 10 + j * 100000
            ftli = _compute_ftli_distribution(
                actor_critic=actor_critic,
                meta=meta,
                device=device,
                epsilon_h=float(eps),
                q_shift=q_shift,
                num_tasks=num_tasks,
                seed_offset=seed_offset,
                batch_tasks=batch_tasks,
                h_unit=h_unit,
                q_unit=q_unit,
                adapt_episodes=adapt_episodes,
                pre_perturb_steps=pre_perturb_steps,
                recovery_steps=recovery_steps,
                K=K,
                deterministic=deterministic,
                rng_seed=seed_offset + 123,
                progress_desc=f"  eps={float(eps):.3f} (rep {r+1}/{int(num_repeats)})",
                tqdm_position=1,
                tqdm_leave=False,
                show_progress=True,
            )
            rep_samples.append(ftli)
            reps.append(_primary_le_mode(ftli))
        raw.append(rep_samples)
        reps_arr = np.asarray(reps, dtype=np.float64)
        means.append(float(np.nanmean(reps_arr)))
        stds.append(float(np.nanstd(reps_arr)))

    return epsilon_range, np.asarray(means), np.asarray(stds), raw


def _plot_fig32(
    *,
    trained_ftli: np.ndarray,
    random_ftli: np.ndarray,
    eps_range: np.ndarray,
    trained_le_mean: np.ndarray,
    trained_le_std: np.ndarray,
    random_le_mean: np.ndarray,
    random_le_std: np.ndarray,
    out_path_png: str,
    title_env: str,
    epsilon_fixed: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) histogram
    ax = axes[0]
    a = trained_ftli[np.isfinite(trained_ftli)]
    b = random_ftli[np.isfinite(random_ftli)]
    allv = np.concatenate([a, b]) if (a.size + b.size) > 0 else np.array([0.0])
    lo = float(np.percentile(allv, 2))
    hi = float(np.percentile(allv, 98))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo, hi = -0.2, 0.2
    bins = np.linspace(lo, hi, 50)
    ax.hist(a, bins=bins, density=True, alpha=0.7, color="#1f77b4", label="Trained")
    ax.hist(b, bins=bins, density=True, alpha=0.6, color="#ff7f0e", label="Random (control)")
    ax.axvline(0.0, color="black", lw=1, alpha=0.6)
    ax.set_title(f"(a) FTLI histogram (ε={epsilon_fixed:g})")
    ax.set_xlabel("FTLI")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)
    ax.legend()

    # (b) LE vs epsilon
    ax = axes[1]
    ax.plot(eps_range, trained_le_mean, "o-", color="#1f77b4", lw=2.5, ms=6, label="Trained")
    ax.fill_between(eps_range, trained_le_mean - trained_le_std, trained_le_mean + trained_le_std, color="#1f77b4", alpha=0.2)
    ax.plot(eps_range, random_le_mean, "s-", color="#ff7f0e", lw=2.5, ms=6, label="Random (control)")
    ax.fill_between(eps_range, random_le_mean - random_le_std, random_le_mean + random_le_std, color="#ff7f0e", alpha=0.2)
    ax.axhline(0.0, color="black", lw=1, alpha=0.6)
    ax.set_title("(b) Primary LE vs ε")
    ax.set_xlabel("ε")
    ax.set_ylabel("Primary LE (mode of FTLI)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.suptitle(f"Lyapunov evidence for an attracting cycle ({title_env})", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_path_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str, required=True)
    p.add_argument("--model_ckpt", type=str, default=None)
    p.add_argument("--out_dir", type=str, required=True)

    # workload
    p.add_argument("--num_tasks", type=int, default=200)
    p.add_argument("--batch_tasks", type=int, default=16, help="tasks per batch (=> 2*batch_tasks envs)")
    p.add_argument("--num_repeats", type=int, default=3, help="repeats per epsilon for band")

    # FTLI protocol
    p.add_argument("--adapt_episodes", type=int, default=6)
    p.add_argument("--pre_perturb_steps", type=int, default=64)
    p.add_argument("--recovery_steps", type=int, default=200)
    p.add_argument("--K", type=int, default=200)

    # perturbation scales
    p.add_argument("--epsilon_fixed", type=float, default=0.1)
    p.add_argument("--epsilon_min", type=float, default=0.02)
    p.add_argument("--epsilon_max", type=float, default=0.5)
    p.add_argument("--epsilon_steps", type=int, default=12)
    p.add_argument("--q_shift", type=float, default=1.0, help="physical perturb magnitude in procgen x/y units (±q_shift)")
    p.add_argument("--h_unit", type=float, default=0.1, help="unit scale for hidden-state distance normalization")
    p.add_argument("--q_unit", type=float, default=1.0, help="unit scale for position distance normalization")

    # misc
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--deterministic", type=int, default=1)
    p.add_argument("--skip_curve", action="store_true")
    p.add_argument("--control", type=str, default="random", choices=["random"], help="control model type")
    p.add_argument("--no_progress", action="store_true", help="disable tqdm progress bars")

    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_ckpt = args.model_ckpt or _find_model_ckpt(args.exp_dir)
    if model_ckpt is None:
        raise FileNotFoundError("Could not locate model checkpoint; pass --model_ckpt explicitly.")

    meta = _infer_meta(args.exp_dir, model_ckpt)
    print(f"[env] {meta.env_name} ({meta.distribution_mode})")
    print(f"[model] ckpt={model_ckpt}")
    print(f"[model] arch={meta.arch} recurrent_type={meta.recurrent_type} hidden_size={meta.hidden_size} state_size={meta.recurrent_state_size}")
    print(f"[model] attach_task_id={meta.attach_task_id}")
    print(f"[procgen_tools] {HAS_PROCGEN_TOOLS}")
    print(f"[device] {device}")

    trained = _build_model(meta, device=device, model_ckpt=model_ckpt, random_weights=False)
    control = _build_model(meta, device=device, model_ckpt=model_ckpt, random_weights=True)

    # Write run config for reproducibility / output management.
    try:
        run_info = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "exp_dir": args.exp_dir,
            "model_ckpt": model_ckpt,
            "env_name": meta.env_name,
            "distribution_mode": meta.distribution_mode,
            "model_meta": {
                "arch": meta.arch,
                "hidden_size": meta.hidden_size,
                "recurrent_type": meta.recurrent_type,
                "recurrent_state_size": meta.recurrent_state_size,
                "attach_task_id": meta.attach_task_id,
                "mamba_d_state": meta.mamba_d_state,
                "mamba_d_conv": meta.mamba_d_conv,
                "mamba_n_layers": meta.mamba_n_layers,
                "mamba_dt_min": meta.mamba_dt_min,
                "mamba_dt_max": meta.mamba_dt_max,
            },
            "args": vars(args),
        }
        with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2, sort_keys=True)
        with open(os.path.join(args.out_dir, "run_cmd.txt"), "w", encoding="utf-8") as f:
            f.write("python " + " ".join(sys.argv) + "\n")
    except Exception:
        pass

    # (a) histogram at fixed epsilon
    trained_ftli = _compute_ftli_distribution(
        actor_critic=trained,
        meta=meta,
        device=device,
        epsilon_h=float(args.epsilon_fixed),
        q_shift=float(args.q_shift),
        num_tasks=int(args.num_tasks),
        seed_offset=0,
        batch_tasks=int(args.batch_tasks),
        h_unit=float(args.h_unit),
        q_unit=float(args.q_unit),
        adapt_episodes=int(args.adapt_episodes),
        pre_perturb_steps=int(args.pre_perturb_steps),
        recovery_steps=int(args.recovery_steps),
        K=int(args.K),
        deterministic=bool(args.deterministic),
        rng_seed=123,
        progress_desc=f"Trained FTLI @ eps={float(args.epsilon_fixed):.3f}",
        tqdm_position=0,
        tqdm_leave=True,
        show_progress=not bool(args.no_progress),
    )
    random_ftli = _compute_ftli_distribution(
        actor_critic=control,
        meta=meta,
        device=device,
        epsilon_h=float(args.epsilon_fixed),
        q_shift=float(args.q_shift),
        num_tasks=int(args.num_tasks),
        seed_offset=10_000_000,
        batch_tasks=int(args.batch_tasks),
        h_unit=float(args.h_unit),
        q_unit=float(args.q_unit),
        adapt_episodes=int(args.adapt_episodes),
        pre_perturb_steps=int(args.pre_perturb_steps),
        recovery_steps=int(args.recovery_steps),
        K=int(args.K),
        deterministic=bool(args.deterministic),
        rng_seed=456,
        progress_desc=f"Control FTLI @ eps={float(args.epsilon_fixed):.3f}",
        tqdm_position=0,
        tqdm_leave=True,
        show_progress=not bool(args.no_progress),
    )

    # (b) LE vs epsilon sweep
    eps_range = np.linspace(float(args.epsilon_min), float(args.epsilon_max), int(args.epsilon_steps), dtype=np.float64)
    if args.skip_curve:
        trained_le_mean = np.full_like(eps_range, np.nan, dtype=np.float64)
        trained_le_std = np.full_like(eps_range, np.nan, dtype=np.float64)
        random_le_mean = np.full_like(eps_range, np.nan, dtype=np.float64)
        random_le_std = np.full_like(eps_range, np.nan, dtype=np.float64)
        trained_raw = []
        random_raw = []
    else:
        eps_range, trained_le_mean, trained_le_std, trained_raw = _compute_le_vs_epsilon(
            actor_critic=trained,
            meta=meta,
            device=device,
            epsilon_range=eps_range,
            q_shift=float(args.q_shift),
            num_tasks=int(args.num_tasks),
            num_repeats=int(args.num_repeats),
            batch_tasks=int(args.batch_tasks),
            h_unit=float(args.h_unit),
            q_unit=float(args.q_unit),
            adapt_episodes=int(args.adapt_episodes),
            pre_perturb_steps=int(args.pre_perturb_steps),
            recovery_steps=int(args.recovery_steps),
            K=int(args.K),
            deterministic=bool(args.deterministic),
        )
        _, random_le_mean, random_le_std, random_raw = _compute_le_vs_epsilon(
            actor_critic=control,
            meta=meta,
            device=device,
            epsilon_range=eps_range,
            q_shift=float(args.q_shift),
            num_tasks=int(args.num_tasks),
            num_repeats=int(args.num_repeats),
            batch_tasks=int(args.batch_tasks),
            h_unit=float(args.h_unit),
            q_unit=float(args.q_unit),
            adapt_episodes=int(args.adapt_episodes),
            pre_perturb_steps=int(args.pre_perturb_steps),
            recovery_steps=int(args.recovery_steps),
            K=int(args.K),
            deterministic=bool(args.deterministic),
        )

    out_png = os.path.join(args.out_dir, "fig32.png")
    _plot_fig32(
        trained_ftli=trained_ftli,
        random_ftli=random_ftli,
        eps_range=eps_range,
        trained_le_mean=trained_le_mean,
        trained_le_std=trained_le_std,
        random_le_mean=random_le_mean,
        random_le_std=random_le_std,
        out_path_png=out_png,
        title_env=meta.env_name,
        epsilon_fixed=float(args.epsilon_fixed),
    )

    # Save raw data for debugging / replot
    np.savez_compressed(
        os.path.join(args.out_dir, "fig32_data.npz"),
        meta=dict(vars(args), env_name=meta.env_name, distribution_mode=meta.distribution_mode),
        trained_ftli=trained_ftli,
        random_ftli=random_ftli,
        eps_range=eps_range,
        trained_le_mean=trained_le_mean,
        trained_le_std=trained_le_std,
        random_le_mean=random_le_mean,
        random_le_std=random_le_std,
        trained_raw=np.asarray(trained_raw, dtype=object),
        random_raw=np.asarray(random_raw, dtype=object),
    )

    print(f"[saved] {out_png}")


if __name__ == "__main__":
    main()


