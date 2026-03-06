#!/usr/bin/env python3
"""
Fig32-style Lyapunov / FTLI analysis for Procgen meta-RL recurrent policies (GRU or Mamba).
Implements the finite-time Lyapunov indicator (FTLI) used in the paper section:

    lambda_FTLI = (1/K) * sum_{k=0..K-1} log(delta_{t+k+1} / delta_{t+k})

Where delta_t is a dimensionless HDS norm combining neural + (optional) physical coordinates.

Key design notes for this repo:
- We run **meta-RL style** rollouts: hidden state is NOT reset across episode resets.
- We can do physical "nudge" in Procgen-Maze via `procgen_tools.maze.EnvState.set_mouse_pos`.
  For other Procgen games, we default to neural-only perturbations (no safe serializer).

Outputs:
- Saves an `.npz` with per-task FTLI for each epsilon.
- Saves a Fig32-like `.png` to `--out_dir`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

def _ensure_kinematics_root_on_path():
    """
    Allow running this file as a standalone script by ensuring `kinematics/` is on sys.path
    (so imports like `level_replay.*` work).
    """
    import sys

    this_dir = os.path.dirname(os.path.abspath(__file__))  # .../kinematics/analysis/gpt
    kin_root = os.path.abspath(os.path.join(this_dir, "..", ".."))  # .../kinematics
    if kin_root not in sys.path:
        sys.path.insert(0, kin_root)


_ensure_kinematics_root_on_path()


def _force_procgen_tools_from_root_test() -> Optional[Any]:
    """
    Ensure we import procgen_tools from /root/test/procgen-tools-main (the version used by this repo).
    Returns procgen_tools.maze module or None if unavailable.
    """
    import sys

    p = "/root/test/procgen-tools-main"
    if os.path.isdir(p):
        # Put this first to override any other procgen_tools on sys.path.
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # Best-effort: if procgen_tools already imported from elsewhere, drop it.
    if "procgen_tools" in sys.modules:
        del sys.modules["procgen_tools"]
    if "procgen_tools.maze" in sys.modules:
        del sys.modules["procgen_tools.maze"]

    try:
        from procgen_tools import maze as procgen_maze_tools  # type: ignore

        return procgen_maze_tools
    except Exception:
        return None


PROCGEN_MAZE_TOOLS = _force_procgen_tools_from_root_test()


def _unwrap_to_gym3_like(env):
    """
    Unwrap gym wrappers until we find an object exposing gym3-style methods:
    - callmethod("get_state"/"set_state")
    - observe()
    """
    inner = env
    for _ in range(64):
        if hasattr(inner, "callmethod") and hasattr(inner, "observe"):
            return inner
        if hasattr(inner, "env"):
            inner = inner.env
        else:
            break
    return inner


def _env_make_procgen(env_name: str, seed: int, distribution_mode: str):
    import gym

    # Gym Procgen wrapper:
    # - observation: (H, W, C) uint8
    # - underlying gym3 env supports callmethod("get_state"/"set_state") + observe()
    return gym.make(
        f"procgen:procgen-{env_name}-v0",
        start_level=int(seed),
        num_levels=1,
        distribution_mode=distribution_mode,
    )


def _get_state_bytes(env) -> bytes:
    inner = _unwrap_to_gym3_like(env)
    st_list = inner.callmethod("get_state")
    if not st_list:
        raise RuntimeError("get_state() returned empty list")
    if len(st_list) != 1:
        raise RuntimeError(f"Expected single-env state list, got len={len(st_list)}")
    return st_list[0]


def _set_state_bytes(env, st: bytes):
    inner = _unwrap_to_gym3_like(env)
    inner.callmethod("set_state", [st])


def _observe_rgb(env) -> np.ndarray:
    """
    Get the current RGB observation without stepping.

    For Procgen gym wrapper, `env.reset()/env.step()` returns (H,W,C).
    Underlying gym3 `observe()` returns batched (1,H,W,C).
    """
    inner = _unwrap_to_gym3_like(env)
    _, ob, _ = inner.observe()
    # ob may be np.ndarray (1,H,W,C)
    if isinstance(ob, dict):
        # Some gym3 wrappers can still return dicts; prefer "rgb".
        ob = ob.get("rgb", ob)
    ob = np.asarray(ob)
    if ob.ndim == 4 and ob.shape[0] == 1:
        return ob[0]
    if ob.ndim == 3:
        return ob
    raise RuntimeError(f"Unexpected observe() obs shape: {ob.shape}")


def _obs_to_torch_chw(obs_hwc_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    obs = np.asarray(obs_hwc_u8)
    if obs.dtype != np.uint8:
        obs = obs.astype(np.uint8, copy=False)
    # (H,W,C) -> (1,C,H,W), float32 in [0,1]
    x = torch.from_numpy(obs).to(device=device)
    x = x.permute(2, 0, 1).contiguous().float().unsqueeze(0) / 255.0
    return x


def _parse_xy_gridstep_from_state_bytes(st: bytes) -> Tuple[float, float, float]:
    """
    Return (x, y, grid_step) from procgen state bytes.
    Uses procgen_tools.maze parser (which works for Maze and can parse some other games).
    """
    if PROCGEN_MAZE_TOOLS is None:
        return float("nan"), float("nan"), float("nan")
    try:
        S = PROCGEN_MAZE_TOOLS.EnvState(st)
        vals = S.state_vals
        ents0 = vals["ents"][0]
        x = float(ents0["x"].val)
        y = float(ents0["y"].val)
        gs = float(vals["grid_step"].val) if "grid_step" in vals else float("nan")
        return x, y, gs
    except Exception:
        return float("nan"), float("nan"), float("nan")


def _maze_shift_state_bytes_by_cells(st: bytes, dx_cells: int, dy_cells: int) -> bytes:
    """
    Maze-only: shift the mouse position by integer grid cells (outer coordinates).
    Uses procgen_tools.maze.EnvState.set_mouse_pos, which serializes back safely for Maze.
    """
    if PROCGEN_MAZE_TOOLS is None:
        raise RuntimeError("procgen_tools unavailable; cannot do maze_shift")
    S = PROCGEN_MAZE_TOOLS.EnvState(st)
    # mouse_pos returns (row, col) in outer grid coordinates
    r, c = S.mouse_pos
    r2 = int(r + dx_cells)
    c2 = int(c + dy_cells)
    S.set_mouse_pos(r2, c2)
    return S.state_bytes


def _rademacher_noise(shape: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    # +/-1 with equal prob
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=shape, replace=True)


def _ftli_from_deltas(deltas: np.ndarray, eps: float = 1e-12) -> float:
    """
    deltas: shape (T,) with T>=2
    Returns FTLI over T-1 ratios.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 1 or deltas.size < 2:
        return float("nan")
    d0 = np.maximum(deltas[:-1], eps)
    d1 = np.maximum(deltas[1:], eps)
    return float(np.mean(np.log(d1 / d0)))


@dataclass
class Snapshot:
    seed: int
    env_name: str
    distribution_mode: str
    state_bytes: bytes
    rnn_state: torch.Tensor  # (H,)


def _load_policy(
    model_ckpt: Optional[str],
    device: torch.device,
    env_name: str,
    arch: str,
    hidden_size: int,
    recurrent_type: str,
    mamba_d_state: int,
    mamba_d_conv: int,
    mamba_n_layers: int,
    mamba_dt_min: float,
    mamba_dt_max: float,
    random_weights: bool,
):
    """
    Build and (optionally) load a recurrent Policy compatible with this repo.
    """
    # Local import to keep this script standalone.
    import gym

    from level_replay.model import Policy, SimplePolicy

    dummy_env = gym.make(f"procgen:procgen-{env_name}-v0", start_level=0, num_levels=1, distribution_mode="easy")
    obs_shape_hwc = dummy_env.observation_space.shape  # (H,W,C)
    obs_shape = (3, obs_shape_hwc[0], obs_shape_hwc[1])  # CHW
    num_actions = dummy_env.action_space.n
    dummy_env.close()

    if arch == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs: Dict[str, Any] = {
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update(
                dict(
                    mamba_d_state=mamba_d_state,
                    mamba_d_conv=mamba_d_conv,
                    mamba_n_layers=mamba_n_layers,
                    mamba_dt_min=mamba_dt_min,
                    mamba_dt_max=mamba_dt_max,
                )
            )
        actor_critic = Policy(obs_shape, num_actions, arch=arch, base_kwargs=base_kwargs)

    actor_critic.to(device)
    actor_critic.eval()

    if (not random_weights) and model_ckpt:
        ckpt = torch.load(model_ckpt, map_location=device, weights_only=False)
        if "state_dict" in ckpt:
            actor_critic.load_state_dict(ckpt["state_dict"])
        elif "model_state_dict" in ckpt:
            actor_critic.load_state_dict(ckpt["model_state_dict"])
        else:
            actor_critic.load_state_dict(ckpt)

    recurrent_state_size = int(getattr(actor_critic, "recurrent_hidden_state_size", hidden_size))
    return actor_critic, recurrent_state_size


@torch.inference_mode()
def _act(
    actor_critic,
    obs_hwc: np.ndarray,
    rnn_state: torch.Tensor,
    device: torch.device,
    deterministic: bool,
) -> Tuple[int, torch.Tensor]:
    obs_t = _obs_to_torch_chw(obs_hwc, device)
    masks = torch.ones(1, 1, device=device)
    _, action, _, rnn_state_new = actor_critic.act(obs_t, rnn_state.unsqueeze(0), masks, deterministic=deterministic)
    a = int(action.item())
    return a, rnn_state_new.squeeze(0).detach()


def _rollout_snapshot_after_adapt(
    *,
    seed: int,
    env_name: str,
    distribution_mode: str,
    actor_critic,
    recurrent_state_size: int,
    device: torch.device,
    adapt_episodes: int,
    max_steps: int,
    t0_step_in_record_ep: int,
    deterministic: bool,
) -> Snapshot:
    """
    Run adapt episodes (hidden state persists across resets),
    then run into the record episode for `t0_step_in_record_ep` steps,
    and capture (state_bytes, rnn_state).
    """
    env = _env_make_procgen(env_name, seed, distribution_mode)
    try:
        # Procgen Gym wrapper may auto-reset on terminal; avoid calling reset() repeatedly.
        obs = env.reset()
        # Persistent hidden state across episode resets (meta-RL style)
        rnn_state = torch.zeros(recurrent_state_size, device=device)

        # Count episodes by terminal signals (done=True).
        done_episodes = 0
        steps_in_ep = 0
        while done_episodes < adapt_episodes:
            # Safety cap to avoid infinite loops on buggy envs.
            if steps_in_ep >= max_steps:
                # Force a fresh episode start. (Best-effort; procgen may ignore.)
                obs = env.reset()
                steps_in_ep = 0
                continue
            done = False
            if steps_in_ep < max_steps:
                a, rnn_state = _act(actor_critic, obs, rnn_state, device=device, deterministic=deterministic)
                obs, _, done, _ = env.step(a)
                steps_in_ep += 1
            if done:
                done_episodes += 1
                steps_in_ep = 0  # next obs is typically already the new episode start (auto-reset)

        # Record episode: step to t0 within the *next* episode.
        steps = 0
        while steps < t0_step_in_record_ep:
            a, rnn_state = _act(actor_critic, obs, rnn_state, device=device, deterministic=deterministic)
            obs, _, done, _ = env.step(a)
            steps += 1
            if done:
                # We hit terminal too early; stop at the start of the next episode.
                break

        st = _get_state_bytes(env)
        return Snapshot(seed=seed, env_name=env_name, distribution_mode=distribution_mode, state_bytes=st, rnn_state=rnn_state.detach())
    finally:
        env.close()


def _paired_ftli_from_snapshot(
    *,
    snap: Snapshot,
    actor_critic,
    recurrent_state_size: int,
    device: torch.device,
    epsilon_h: float,
    h_unit: float,
    q_unit: float,
    K: int,
    deterministic: bool,
    rng: np.random.Generator,
    physical_mode: str,
    delta_mode: str,
) -> float:
    """
    Create two env copies at identical state; perturb hidden state (and optionally Maze xy);
    run both forward for K steps and compute FTLI.
    """
    env0 = _env_make_procgen(snap.env_name, snap.seed, snap.distribution_mode)
    env1 = _env_make_procgen(snap.env_name, snap.seed, snap.distribution_mode)
    try:
        env0.reset()
        env1.reset()

        st0 = snap.state_bytes
        st1 = snap.state_bytes

        # Physical perturbation (Maze only)
        if physical_mode == "maze_shift":
            if snap.env_name != "maze":
                raise ValueError("--physical_mode=maze_shift only supports env_name='maze'")
            # random +/- 1 cell shift in each axis
            dx = int(rng.choice([-1, 1]))
            dy = int(rng.choice([-1, 1]))
            st1 = _maze_shift_state_bytes_by_cells(st1, dx_cells=dx, dy_cells=dy)
        elif physical_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown physical_mode: {physical_mode}")

        _set_state_bytes(env0, st0)
        _set_state_bytes(env1, st1)

        # Important: after set_state, fetch correct observations via gym3 observe()
        obs0 = _observe_rgb(env0)
        obs1 = _observe_rgb(env1)

        # Hidden perturbation: Rademacher ±epsilon per dimension
        h0 = snap.rnn_state.detach().to(device=device)
        if h0.numel() != recurrent_state_size:
            raise RuntimeError(f"Snapshot rnn_state size mismatch: {h0.numel()} != {recurrent_state_size}")

        noise = torch.from_numpy(_rademacher_noise((recurrent_state_size,), rng)).to(device=device)
        h1 = (h0 + float(epsilon_h) * noise).detach()

        # delta_t sequence length K+1
        deltas: List[float] = []

        for _t in range(K + 1):
            # Compute delta_t from current state (before stepping)
            s0 = _get_state_bytes(env0)
            s1 = _get_state_bytes(env1)
            dh = (h0 - h1).float() / max(1e-12, float(h_unit))

            if delta_mode == "hidden":
                delta = torch.linalg.norm(dh).item()
            elif delta_mode == "hds":
                x0, y0, _gs0 = _parse_xy_gridstep_from_state_bytes(s0)
                x1, y1, _gs1 = _parse_xy_gridstep_from_state_bytes(s1)
                dq = torch.tensor(
                    [(x0 - x1) / max(1e-12, float(q_unit)), (y0 - y1) / max(1e-12, float(q_unit))],
                    device=device,
                    dtype=torch.float32,
                )
                delta = torch.sqrt(torch.sum(dh * dh) + torch.sum(dq * dq)).item()
            else:
                raise ValueError(f"Unknown delta_mode: {delta_mode}")
            deltas.append(float(delta))

            if _t == K:
                break

            # Step both envs with their own policy rollouts
            a0, h0 = _act(actor_critic, obs0, h0, device=device, deterministic=deterministic)
            a1, h1 = _act(actor_critic, obs1, h1, device=device, deterministic=deterministic)

            obs0, _, d0, _ = env0.step(a0)
            obs1, _, d1, _ = env1.step(a1)
            # Procgen Gym wrapper auto-resets on terminal; do NOT call reset() again.
            # Keep `obs*` as returned.

        return _ftli_from_deltas(np.asarray(deltas, dtype=np.float64))
    finally:
        env0.close()
        env1.close()

def _paired_ftli_single_perturb(
    *,
    snap: Snapshot,
    actor_critic,
    recurrent_state_size: int,
    device: torch.device,
    epsilon_h: float,
    h_unit: float,
    q_unit: float,
    deterministic: bool,
    rng: np.random.Generator,
    physical_mode: str,
    delta_mode: str,
    max_total_steps: int,
    perturb_prob: float,
    force_perturb: bool,
    burn_in_steps: int,
    K: int,
) -> float:
    """
    "Single perturbation along the path" protocol (per author's note):
    - Start paired runs from the same snapshot (same env state bytes + same hidden state).
    - Along the rollout, apply exactly ONE perturbation to the perturbed run with small probability:
        - physical: x/y +/-1 (Maze: cell shift)
        - neural: add +/-epsilon_h per dimension
    - After perturbation, wait burn_in_steps (let it recover), then compute FTLI over K steps.
    """
    env0 = _env_make_procgen(snap.env_name, snap.seed, snap.distribution_mode)
    env1 = _env_make_procgen(snap.env_name, snap.seed, snap.distribution_mode)
    try:
        env0.reset()
        env1.reset()
        _set_state_bytes(env0, snap.state_bytes)
        _set_state_bytes(env1, snap.state_bytes)
        obs0 = _observe_rgb(env0)
        obs1 = _observe_rgb(env1)

        h0 = snap.rnn_state.detach().to(device=device)
        h1 = snap.rnn_state.detach().to(device=device)
        if h0.numel() != recurrent_state_size:
            raise RuntimeError(f"Snapshot rnn_state size mismatch: {h0.numel()} != {recurrent_state_size}")

        perturbed = False
        deltas_post: List[float] = []
        steps_after_perturb = 0

        for t in range(int(max_total_steps)):
            # Possibly apply a single perturbation (to env1 + h1) at this step.
            if (not perturbed) and (rng.random() < float(perturb_prob)):
                # Physical perturbation
                if physical_mode == "maze_shift":
                    if snap.env_name != "maze":
                        raise ValueError("--physical_mode=maze_shift only supports env_name='maze'")
                    st1 = _get_state_bytes(env1)
                    dx = int(rng.choice([-1, 1]))
                    dy = int(rng.choice([-1, 1]))
                    st1p = _maze_shift_state_bytes_by_cells(st1, dx_cells=dx, dy_cells=dy)
                    _set_state_bytes(env1, st1p)
                    obs1 = _observe_rgb(env1)
                elif physical_mode == "none":
                    pass
                else:
                    raise ValueError(f"Unknown physical_mode: {physical_mode}")

                # Neural perturbation (optional): epsilon_h==0 means disabled.
                if float(epsilon_h) != 0.0:
                    noise = torch.from_numpy(_rademacher_noise((recurrent_state_size,), rng)).to(device=device)
                    h1 = (h1 + float(epsilon_h) * noise).detach()

                perturbed = True
                steps_after_perturb = 0
                deltas_post.clear()

            # If we've perturbed already, record delta_t before stepping.
            if perturbed:
                s0 = _get_state_bytes(env0)
                s1 = _get_state_bytes(env1)
                dh = (h0 - h1).float() / max(1e-12, float(h_unit))
                if delta_mode == "hidden":
                    delta = torch.linalg.norm(dh).item()
                elif delta_mode == "hds":
                    # Prefer discrete cell coords for Maze if available.
                    if snap.env_name == "maze" and PROCGEN_MAZE_TOOLS is not None:
                        e0 = PROCGEN_MAZE_TOOLS.EnvState(s0)
                        e1 = PROCGEN_MAZE_TOOLS.EnvState(s1)
                        r0, c0 = e0.mouse_pos
                        r1, c1 = e1.mouse_pos
                        dq = torch.tensor(
                            [(r0 - r1) / max(1e-12, float(q_unit)), (c0 - c1) / max(1e-12, float(q_unit))],
                            device=device,
                            dtype=torch.float32,
                        )
                    else:
                        x0, y0, _ = _parse_xy_gridstep_from_state_bytes(s0)
                        x1, y1, _ = _parse_xy_gridstep_from_state_bytes(s1)
                        dq = torch.tensor(
                            [(x0 - x1) / max(1e-12, float(q_unit)), (y0 - y1) / max(1e-12, float(q_unit))],
                            device=device,
                            dtype=torch.float32,
                        )
                    delta = torch.sqrt(torch.sum(dh * dh) + torch.sum(dq * dq)).item()
                else:
                    raise ValueError(f"Unknown delta_mode: {delta_mode}")

                deltas_post.append(float(delta))

                # Once we have enough samples for burn-in + K + 1, stop.
                if len(deltas_post) >= int(burn_in_steps) + int(K) + 1:
                    break

                steps_after_perturb += 1

            # Step both envs
            a0, h0 = _act(actor_critic, obs0, h0, device=device, deterministic=deterministic)
            a1, h1 = _act(actor_critic, obs1, h1, device=device, deterministic=deterministic)
            obs0, _, _d0, _ = env0.step(a0)
            obs1, _, _d1, _ = env1.step(a1)

        # If perturbation never happened, optionally force it near the end.
        if (not perturbed) and force_perturb:
            # Apply perturb now and compute a short post window if possible.
            if physical_mode == "maze_shift":
                st1 = _get_state_bytes(env1)
                dx = int(rng.choice([-1, 1]))
                dy = int(rng.choice([-1, 1]))
                st1p = _maze_shift_state_bytes_by_cells(st1, dx_cells=dx, dy_cells=dy)
                _set_state_bytes(env1, st1p)
                obs1 = _observe_rgb(env1)
            if float(epsilon_h) != 0.0:
                noise = torch.from_numpy(_rademacher_noise((recurrent_state_size,), rng)).to(device=device)
                h1 = (h1 + float(epsilon_h) * noise).detach()
            perturbed = True
            deltas_post = []
            # roll out for burn_in+K+1 samples
            for _ in range(int(burn_in_steps) + int(K) + 1):
                s0 = _get_state_bytes(env0)
                s1 = _get_state_bytes(env1)
                dh = (h0 - h1).float() / max(1e-12, float(h_unit))
                if delta_mode == "hidden":
                    delta = torch.linalg.norm(dh).item()
                else:
                    if snap.env_name == "maze" and PROCGEN_MAZE_TOOLS is not None:
                        e0 = PROCGEN_MAZE_TOOLS.EnvState(s0)
                        e1 = PROCGEN_MAZE_TOOLS.EnvState(s1)
                        r0, c0 = e0.mouse_pos
                        r1, c1 = e1.mouse_pos
                        dq = torch.tensor([(r0 - r1) / max(1e-12, float(q_unit)), (c0 - c1) / max(1e-12, float(q_unit))], device=device, dtype=torch.float32)
                    else:
                        x0, y0, _ = _parse_xy_gridstep_from_state_bytes(s0)
                        x1, y1, _ = _parse_xy_gridstep_from_state_bytes(s1)
                        dq = torch.tensor([(x0 - x1) / max(1e-12, float(q_unit)), (y0 - y1) / max(1e-12, float(q_unit))], device=device, dtype=torch.float32)
                    delta = torch.sqrt(torch.sum(dh * dh) + torch.sum(dq * dq)).item()
                deltas_post.append(float(delta))
                a0, h0 = _act(actor_critic, obs0, h0, device=device, deterministic=deterministic)
                a1, h1 = _act(actor_critic, obs1, h1, device=device, deterministic=deterministic)
                obs0, _, _d0, _ = env0.step(a0)
                obs1, _, _d1, _ = env1.step(a1)

        if not perturbed:
            return float("nan")
        if len(deltas_post) < int(burn_in_steps) + int(K) + 1:
            return float("nan")

        w = np.asarray(deltas_post[int(burn_in_steps) : int(burn_in_steps) + int(K) + 1], dtype=np.float64)
        return _ftli_from_deltas(w)

    finally:
        env0.close()
        env1.close()


def _infer_model_ckpt_from_run_dir(run_dir: str) -> Optional[str]:
    """
    Try to infer model checkpoint path by scanning logs under run_dir/logs for 'Model:' or '--model_ckpt='.
    """
    logs_dir = os.path.join(run_dir, "logs")
    if not os.path.isdir(logs_dir):
        return None

    candidates = []
    for fn in os.listdir(logs_dir):
        if not fn.endswith(".log"):
            continue
        candidates.append(os.path.join(logs_dir, fn))
    candidates = sorted(candidates)

    pat_model_line = re.compile(r"^\s*Model:\s+(?P<pth>\S+)\s*$")
    pat_arg = re.compile(r"--model_ckpt[= ](?P<pth>\\S+)")

    for p in candidates:
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = pat_model_line.match(line)
                    if m:
                        return m.group("pth")
                    m2 = pat_arg.search(line)
                    if m2:
                        return m2.group("pth")
        except Exception:
            continue
    return None


def _infer_config_from_routes_npz(run_dir: str) -> Dict[str, Any]:
    """
    Load run_dir/data/routes.npz meta to infer env_name/recurrent_type/etc.
    """
    routes_path = os.path.join(run_dir, "data", "routes.npz")
    if not os.path.isfile(routes_path):
        return {}
    d = np.load(routes_path, allow_pickle=True)
    if "meta" not in d.files:
        return {}
    meta = d["meta"].item()
    if not isinstance(meta, dict):
        return {}
    return meta


def _plot_fig32(
    *,
    out_path: str,
    eps_list: np.ndarray,
    ftli_trained: np.ndarray,
    ftli_control: Optional[np.ndarray],
    hist_eps: float,
    title: str,
):
    import matplotlib.pyplot as plt

    eps_list = np.asarray(eps_list, dtype=np.float64)
    ftli_trained = np.asarray(ftli_trained, dtype=np.float64)  # (E, N)
    if ftli_control is not None:
        ftli_control = np.asarray(ftli_control, dtype=np.float64)

    # Summary stats
    m_tr = np.nanmean(ftli_trained, axis=1)
    s_tr = np.nanstd(ftli_trained, axis=1)
    if ftli_control is not None:
        m_ct = np.nanmean(ftli_control, axis=1)
        s_ct = np.nanstd(ftli_control, axis=1)

    # Pick the hist epsilon index (closest)
    i_hist = int(np.argmin(np.abs(eps_list - float(hist_eps))))
    hist_data_tr = ftli_trained[i_hist]
    hist_data_ct = ftli_control[i_hist] if ftli_control is not None else None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    ax0, ax1 = axes

    # (a) Histogram
    bins = 60
    ax0.hist(hist_data_tr[np.isfinite(hist_data_tr)], bins=bins, density=True, alpha=0.65, color="#1f77b4", label="trained")
    if hist_data_ct is not None:
        ax0.hist(hist_data_ct[np.isfinite(hist_data_ct)], bins=bins, density=True, alpha=0.55, color="#ff7f0e", label="random")

    # mark mode (peak) for trained
    finite = hist_data_tr[np.isfinite(hist_data_tr)]
    if finite.size > 0:
        hist, edges = np.histogram(finite, bins=bins, density=True)
        k = int(np.argmax(hist))
        x_mode = 0.5 * (edges[k] + edges[k + 1])
        ax0.axvline(x_mode, color="#1f77b4", linestyle="--", linewidth=1.5)
        ax0.text(x_mode, ax0.get_ylim()[1] * 0.9, f"{x_mode:.3g}", color="#1f77b4", ha="center", va="top", fontsize=9)

    ax0.axvline(0.0, color="k", linestyle=":", linewidth=1.0)
    ax0.set_title(f"(a) FTLI histogram @ ε={eps_list[i_hist]:.3g}")
    ax0.set_xlabel("λ_FTLI")
    ax0.set_ylabel("density")
    ax0.legend(frameon=False)

    # (b) epsilon sweep
    ax1.plot(eps_list, m_tr, color="#1f77b4", linewidth=2.0, label="trained")
    ax1.fill_between(eps_list, m_tr - s_tr, m_tr + s_tr, color="#1f77b4", alpha=0.18, linewidth=0)
    if ftli_control is not None:
        ax1.plot(eps_list, m_ct, color="#ff7f0e", linewidth=2.0, label="random")
        ax1.fill_between(eps_list, m_ct - s_ct, m_ct + s_ct, color="#ff7f0e", alpha=0.15, linewidth=0)

    ax1.axhline(0.0, color="k", linestyle=":", linewidth=1.0)

    # Find crossing (trained mean)
    cross_x = None
    for i in range(len(eps_list) - 1):
        if np.isfinite(m_tr[i]) and np.isfinite(m_tr[i + 1]) and (m_tr[i] < 0.0 <= m_tr[i + 1]):
            # linear interpolate
            x0, x1 = float(eps_list[i]), float(eps_list[i + 1])
            y0, y1 = float(m_tr[i]), float(m_tr[i + 1])
            if abs(y1 - y0) > 1e-12:
                cross_x = x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)
            else:
                cross_x = x1
            break
    if cross_x is not None:
        ax1.axvline(cross_x, color="k", linestyle="--", linewidth=1.3)
        ax1.text(cross_x, ax1.get_ylim()[1] * 0.9, f"~{cross_x:.2g}", color="k", ha="center", va="top", fontsize=9)

    ax1.set_title("(b) Primary LE vs ε (mean ± std over tasks)")
    ax1.set_xlabel("ε (hidden perturbation amplitude)")
    ax1.set_ylabel("λ_FTLI")
    ax1.legend(frameon=False)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser("fig32_lyapunov_procgen")

    # Where to read config from
    p.add_argument("--run_dir", type=str, default="", help="Optional: experiments/run_xxx directory to infer config/logs.")

    # Model + env
    p.add_argument("--model_ckpt", type=str, default="", help="Path to model checkpoint (.tar). If empty, try infer from run_dir/logs.")
    p.add_argument("--random_control", type=int, default=1, help="Also compute random-weight control (1=yes,0=no).")
    p.add_argument("--env_name", type=str, default="", help="procgen env name (maze/coinrun/jumper/...)")
    p.add_argument("--distribution_mode", type=str, default="", help="procgen distribution_mode (easy/hard/...)")

    # Policy config
    p.add_argument("--arch", type=str, default="")
    p.add_argument("--hidden_size", type=int, default=0)
    p.add_argument("--recurrent_type", type=str, default="", choices=["", "gru", "mamba"])
    p.add_argument("--mamba_d_state", type=int, default=4)
    p.add_argument("--mamba_d_conv", type=int, default=4)
    p.add_argument("--mamba_n_layers", type=int, default=1)
    p.add_argument("--mamba_dt_min", type=float, default=1e-3)
    p.add_argument("--mamba_dt_max", type=float, default=1e-1)

    # FTLI protocol
    p.add_argument("--num_tasks", type=int, default=256)
    p.add_argument("--seed_offset", type=int, default=0)
    p.add_argument("--adapt_episodes", type=int, default=6)
    p.add_argument("--max_steps", type=int, default=256)
    p.add_argument("--t0_step", type=int, default=0, help="Step index inside record episode to take snapshot (0 = episode start).")
    p.add_argument("--K", type=int, default=256, help="FTLI horizon (steps).")
    p.add_argument("--deterministic", type=int, default=1, help="Use deterministic actions (mode) for rollouts.")
    p.add_argument("--protocol", type=str, default="single_perturb", choices=["paired_init", "single_perturb"])

    # Perturbations
    p.add_argument("--eps_list", type=str, default="0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4")
    p.add_argument("--hist_eps", type=float, default=0.1)
    p.add_argument("--physical_mode", type=str, default="maze_shift", choices=["maze_shift", "none"])
    p.add_argument("--delta_mode", type=str, default="", choices=["", "hds", "hidden"], help="Distance used for delta_t.")
    p.add_argument("--h_unit", type=float, default=0.1, help="Neural unit length for delta_t denominator (paper uses 0.1).")
    p.add_argument("--q_unit", type=float, default=1.0, help="Physical unit length for delta_t denominator (paper uses 1 cell).")
    p.add_argument("--perturb_prob", type=float, default=0.01, help="In single_perturb protocol: per-step probability to apply the ONE perturbation.")
    p.add_argument("--force_perturb", type=int, default=1, help="If no perturb triggered, force one near the end (1=yes,0=no).")
    p.add_argument("--burn_in_steps", type=int, default=128, help="After perturbation, ignore this many steps before computing FTLI.")
    p.add_argument("--max_total_steps", type=int, default=4096, help="Max rollout steps in single_perturb protocol.")

    # Output
    p.add_argument("--out_dir", type=str, default="", help="Where to write png/npz (default: kinematics/analysis/gpt/results/<run_name>/)")
    p.add_argument("--tag", type=str, default="", help="Optional string tag for output filenames.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for perturbation sign patterns.")
    p.add_argument("--log_every", type=int, default=10, help="Print progress every N task seeds.")
    p.add_argument("--save_every", type=int, default=50, help="Save partial npz/png every N task seeds (0 disables).")

    args = p.parse_args()

    run_dir = args.run_dir.strip()
    meta: Dict[str, Any] = {}
    if run_dir:
        meta = _infer_config_from_routes_npz(run_dir)

    def _pick_str(v: str, meta_key: str, default: str) -> str:
        if v:
            return v
        if meta and meta_key in meta and str(meta[meta_key]).strip():
            return str(meta[meta_key]).strip()
        return default

    def _pick_int(v: int, meta_key: str, default: int) -> int:
        if v and v != 0:
            return int(v)
        if meta and meta_key in meta:
            try:
                return int(meta[meta_key])
            except Exception:
                return default
        return default

    env_name = _pick_str(args.env_name, "env_name", "maze")
    distribution_mode = _pick_str(args.distribution_mode, "distribution_mode", "easy")
    arch = _pick_str(args.arch, "arch", "large")
    hidden_size = _pick_int(args.hidden_size, "hidden_size", 256)
    recurrent_type = _pick_str(args.recurrent_type, "recurrent_type", "gru")
    mamba_d_state = _pick_int(args.mamba_d_state, "mamba_d_state", 4)
    mamba_d_conv = _pick_int(args.mamba_d_conv, "mamba_d_conv", 4)
    mamba_n_layers = _pick_int(args.mamba_n_layers, "mamba_n_layers", 1)
    mamba_dt_min = float(meta.get("mamba_dt_min", args.mamba_dt_min)) if meta else float(args.mamba_dt_min)
    mamba_dt_max = float(meta.get("mamba_dt_max", args.mamba_dt_max)) if meta else float(args.mamba_dt_max)

    model_ckpt = args.model_ckpt.strip()
    if (not model_ckpt) and run_dir:
        model_ckpt = _infer_model_ckpt_from_run_dir(run_dir) or ""

    if not model_ckpt and args.random_control == 0:
        raise ValueError("Need --model_ckpt (or infer via --run_dir) unless running random_control-only.")
    if model_ckpt and (not os.path.isfile(model_ckpt)):
        raise FileNotFoundError(f"model_ckpt not found: {model_ckpt}")

    if args.out_dir.strip():
        out_dir = args.out_dir.strip()
    else:
        # Default: save into the current gpt folder under results/<run_name>/
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        if run_dir:
            out_dir = os.path.join(base, os.path.basename(run_dir.rstrip("/")))
        else:
            out_dir = base

    tag = f"_{args.tag.strip()}" if args.tag.strip() else ""
    out_npz = os.path.join(out_dir, f"fig32_lyapunov{tag}.npz")
    out_png = os.path.join(out_dir, f"fig32_lyapunov{tag}.png")

    eps_list = np.asarray([float(x) for x in args.eps_list.split(",") if x.strip()], dtype=np.float64)
    if eps_list.size == 0:
        raise ValueError("eps_list is empty")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(int(args.seed))

    # Build policies
    actor_tr, rec_size_tr = _load_policy(
        model_ckpt=model_ckpt if model_ckpt else None,
        device=device,
        env_name=env_name,
        arch=arch,
        hidden_size=hidden_size,
        recurrent_type=recurrent_type,
        mamba_d_state=mamba_d_state,
        mamba_d_conv=mamba_d_conv,
        mamba_n_layers=mamba_n_layers,
        mamba_dt_min=mamba_dt_min,
        mamba_dt_max=mamba_dt_max,
        random_weights=False,
    )

    actor_ct = None
    rec_size_ct = None
    if int(args.random_control) == 1:
        actor_ct, rec_size_ct = _load_policy(
            model_ckpt=None,
            device=device,
            env_name=env_name,
            arch=arch,
            hidden_size=hidden_size,
            recurrent_type=("gru" if recurrent_type == "" else recurrent_type),
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_n_layers=mamba_n_layers,
            mamba_dt_min=mamba_dt_min,
            mamba_dt_max=mamba_dt_max,
            random_weights=True,
        )

    # Compute FTLI
    seeds = [int(args.seed_offset) + i for i in range(int(args.num_tasks))]
    ftli_tr = np.full((eps_list.size, len(seeds)), np.nan, dtype=np.float64)
    ftli_ct = np.full((eps_list.size, len(seeds)), np.nan, dtype=np.float64) if actor_ct is not None else None

    def _save_partial(done_n: int):
        if int(args.save_every) <= 0:
            return
        if done_n <= 0:
            return
        if done_n % int(args.save_every) != 0 and done_n != len(seeds):
            return
        partial_tag = f"{tag}_partial{done_n:05d}"
        p_npz = os.path.join(out_dir, f"fig32_lyapunov{partial_tag}.npz")
        p_png = os.path.join(out_dir, f"fig32_lyapunov{partial_tag}.png")
        save = dict(
            eps_list=eps_list,
            ftli_trained=ftli_tr[:, :done_n],
            ftli_control=(ftli_ct[:, :done_n] if ftli_ct is not None else None),
            seeds=np.asarray(seeds[:done_n], dtype=np.int64),
            meta=dict(
                run_dir=run_dir,
                model_ckpt=model_ckpt,
                env_name=env_name,
                distribution_mode=distribution_mode,
                arch=arch,
                hidden_size=int(hidden_size),
                recurrent_type=recurrent_type,
                mamba=dict(
                    d_state=int(mamba_d_state),
                    d_conv=int(mamba_d_conv),
                    n_layers=int(mamba_n_layers),
                    dt_min=float(mamba_dt_min),
                    dt_max=float(mamba_dt_max),
                ),
                num_tasks=int(done_n),
                seed_offset=int(args.seed_offset),
                adapt_episodes=int(args.adapt_episodes),
                max_steps=int(args.max_steps),
                t0_step=int(args.t0_step),
                K=int(args.K),
                deterministic=bool(int(args.deterministic)),
                physical_mode=str(args.physical_mode),
                delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
                h_unit=float(args.h_unit),
                q_unit=float(args.q_unit),
                protocol=str(args.protocol),
                perturb_prob=float(args.perturb_prob),
                force_perturb=bool(int(args.force_perturb)),
                burn_in_steps=int(args.burn_in_steps),
                max_total_steps=int(args.max_total_steps),
                hist_eps=float(args.hist_eps),
                rng_seed=int(args.seed),
                partial=True,
            ),
        )
        np.savez_compressed(p_npz, **save)
        title = f"Procgen {env_name} — Fig32 Lyapunov (FTLI)  |  partial {done_n}/{len(seeds)}"
        _plot_fig32(out_path=p_png, eps_list=eps_list, ftli_trained=save["ftli_trained"], ftli_control=save["ftli_control"], hist_eps=float(args.hist_eps), title=title)
        print(json.dumps({"saved_partial_npz": p_npz, "saved_partial_png": p_png}, indent=2), flush=True)

    for j, seed in enumerate(seeds):
        if int(args.log_every) > 0 and (j % int(args.log_every) == 0):
            print(f"[progress] task {j}/{len(seeds)} seed={seed}", flush=True)

        snap_tr = _rollout_snapshot_after_adapt(
            seed=seed,
            env_name=env_name,
            distribution_mode=distribution_mode,
            actor_critic=actor_tr,
            recurrent_state_size=rec_size_tr,
            device=device,
            adapt_episodes=int(args.adapt_episodes),
            max_steps=int(args.max_steps),
            t0_step_in_record_ep=int(args.t0_step),
            deterministic=bool(int(args.deterministic)),
        )
        for i, eps_h in enumerate(eps_list):
            if args.protocol == "paired_init":
                ftli_tr[i, j] = _paired_ftli_from_snapshot(
                    snap=snap_tr,
                    actor_critic=actor_tr,
                    recurrent_state_size=rec_size_tr,
                    device=device,
                    epsilon_h=float(eps_h),
                    h_unit=float(args.h_unit),
                    q_unit=float(args.q_unit),
                    K=int(args.K),
                    deterministic=bool(int(args.deterministic)),
                    rng=rng,
                    physical_mode=str(args.physical_mode),
                    delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
                )
            else:
                ftli_tr[i, j] = _paired_ftli_single_perturb(
                    snap=snap_tr,
                    actor_critic=actor_tr,
                    recurrent_state_size=rec_size_tr,
                    device=device,
                    epsilon_h=float(eps_h),
                    h_unit=float(args.h_unit),
                    q_unit=float(args.q_unit),
                    deterministic=bool(int(args.deterministic)),
                    rng=rng,
                    physical_mode=str(args.physical_mode),
                    delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
                    max_total_steps=int(args.max_total_steps),
                    perturb_prob=float(args.perturb_prob),
                    force_perturb=bool(int(args.force_perturb)),
                    burn_in_steps=int(args.burn_in_steps),
                    K=int(args.K),
                )

        if actor_ct is not None and rec_size_ct is not None and ftli_ct is not None:
            snap_ct = _rollout_snapshot_after_adapt(
                seed=seed,
                env_name=env_name,
                distribution_mode=distribution_mode,
                actor_critic=actor_ct,
                recurrent_state_size=rec_size_ct,
                device=device,
                adapt_episodes=int(args.adapt_episodes),
                max_steps=int(args.max_steps),
                t0_step_in_record_ep=int(args.t0_step),
                deterministic=bool(int(args.deterministic)),
            )
            for i, eps_h in enumerate(eps_list):
                if args.protocol == "paired_init":
                    ftli_ct[i, j] = _paired_ftli_from_snapshot(
                        snap=snap_ct,
                        actor_critic=actor_ct,
                        recurrent_state_size=rec_size_ct,
                        device=device,
                        epsilon_h=float(eps_h),
                        h_unit=float(args.h_unit),
                        q_unit=float(args.q_unit),
                        K=int(args.K),
                        deterministic=bool(int(args.deterministic)),
                        rng=rng,
                        physical_mode=str(args.physical_mode),
                        delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
                    )
                else:
                    ftli_ct[i, j] = _paired_ftli_single_perturb(
                        snap=snap_ct,
                        actor_critic=actor_ct,
                        recurrent_state_size=rec_size_ct,
                        device=device,
                        epsilon_h=float(eps_h),
                        h_unit=float(args.h_unit),
                        q_unit=float(args.q_unit),
                        deterministic=bool(int(args.deterministic)),
                        rng=rng,
                        physical_mode=str(args.physical_mode),
                        delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
                        max_total_steps=int(args.max_total_steps),
                        perturb_prob=float(args.perturb_prob),
                        force_perturb=bool(int(args.force_perturb)),
                        burn_in_steps=int(args.burn_in_steps),
                        K=int(args.K),
                    )

        _save_partial(j + 1)

    # Save + plot
    os.makedirs(out_dir, exist_ok=True)
    save = dict(
        eps_list=eps_list,
        ftli_trained=ftli_tr,
        ftli_control=ftli_ct,
        seeds=np.asarray(seeds, dtype=np.int64),
        meta=dict(
            run_dir=run_dir,
            model_ckpt=model_ckpt,
            env_name=env_name,
            distribution_mode=distribution_mode,
            arch=arch,
            hidden_size=int(hidden_size),
            recurrent_type=recurrent_type,
            mamba=dict(
                d_state=int(mamba_d_state),
                d_conv=int(mamba_d_conv),
                n_layers=int(mamba_n_layers),
                dt_min=float(mamba_dt_min),
                dt_max=float(mamba_dt_max),
            ),
            num_tasks=int(args.num_tasks),
            seed_offset=int(args.seed_offset),
            adapt_episodes=int(args.adapt_episodes),
            max_steps=int(args.max_steps),
            t0_step=int(args.t0_step),
            K=int(args.K),
            deterministic=bool(int(args.deterministic)),
            physical_mode=str(args.physical_mode),
            delta_mode=(args.delta_mode if args.delta_mode else ("hds" if args.physical_mode == "maze_shift" else "hidden")),
            h_unit=float(args.h_unit),
            q_unit=float(args.q_unit),
            protocol=str(args.protocol),
            perturb_prob=float(args.perturb_prob),
            force_perturb=bool(int(args.force_perturb)),
            burn_in_steps=int(args.burn_in_steps),
            max_total_steps=int(args.max_total_steps),
            hist_eps=float(args.hist_eps),
            rng_seed=int(args.seed),
        ),
    )
    np.savez_compressed(out_npz, **save)

    title = f"Procgen {env_name} — Fig32 Lyapunov (FTLI)  |  {os.path.basename(model_ckpt) if model_ckpt else 'random'}"
    _plot_fig32(
        out_path=out_png,
        eps_list=eps_list,
        ftli_trained=ftli_tr,
        ftli_control=ftli_ct,
        hist_eps=float(args.hist_eps),
        title=title,
    )

    print(json.dumps({"saved_npz": out_npz, "saved_png": out_png}, indent=2))


if __name__ == "__main__":
    main()


