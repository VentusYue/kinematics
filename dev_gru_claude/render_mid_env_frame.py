#!/usr/bin/env python3
"""
Render a "mid" environment frame by rolling out a trained policy for N steps.

This is intended for Procgen env screenshots where the initial frame and a short
rollout can look almost identical. We therefore also save a diff image to verify
movement.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageChops


@dataclass(frozen=True)
class Paths:
    out_dir: str
    prefix: str

    @property
    def t0_png(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}_t0.png")

    @property
    def mid_png(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}_tmid.png")

    @property
    def t0_8x_png(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}_t0_8x.png")

    @property
    def mid_8x_png(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}_tmid_8x.png")

    @property
    def diff_8x_png(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}_diff_8x.png")


def _ensure_out_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _upscale_nearest(rgb: np.ndarray, factor: int) -> Image.Image:
    img = Image.fromarray(rgb)
    w, h = img.size
    return img.resize((w * factor, h * factor), Image.NEAREST)


def _diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    # a/b: uint8 RGB arrays (H,W,3)
    da = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed_pixels = int(np.count_nonzero(np.any(da != 0, axis=-1)))
    max_diff = int(da.max()) if da.size else 0
    return {"changed_pixels": changed_pixels, "max_diff": max_diff, "total_pixels": int(a.shape[0] * a.shape[1])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", type=str, default="", help="Optional if --trace_npz provides ckpt_path.")
    p.add_argument("--env_name", type=str, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--snap_at", type=int, default=120, help="Capture frame at this step index (1-based).")
    p.add_argument(
        "--trace_npz",
        type=str,
        default="",
        help="If set, replay actions from this trace_full.npz instead of running the policy.",
    )
    p.add_argument("--out_dir", type=str, default="env_upscaled_8x")
    p.add_argument("--prefix", type=str, default="", help="Output filename prefix (default auto).")
    p.add_argument("--upscale", type=int, default=8)
    p.add_argument("--deterministic", type=int, default=0, help="1 for deterministic policy actions.")
    args = p.parse_args()

    # Local import to reuse the exact pipeline helpers (obs conversion + env wrappers).
    from plot_gru_limit_cycle_claude import (  # pylint: disable=import-error
        _ckpt_args_to_env_kwargs,
        _ckpt_args_to_policy_args,
        _obs_to_rgb_uint8,
        _policy_step_with_features,
        build_gru_policy,
        make_lr_venv,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trace_npz_path = str(args.trace_npz).strip()
    ckpt_path = str(args.ckpt_path).strip()
    if trace_npz_path and not ckpt_path:
        # trace_full.npz written by plot_gru_limit_cycle_claude stores ckpt_path
        with np.load(trace_npz_path, allow_pickle=False) as z:
            if "ckpt_path" in z:
                ckpt_path = str(z["ckpt_path"])
    if not ckpt_path:
        raise ValueError("Provide --ckpt_path or pass --trace_npz that contains ckpt_path.")

    ckpt = torch.load(ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    env_kwargs = _ckpt_args_to_env_kwargs(saved_args)
    policy_args = _ckpt_args_to_policy_args(saved_args)
    meta_attach = bool(saved_args.get("meta_attach_task_id", False))

    out_dir = _ensure_out_dir(os.path.abspath(args.out_dir))
    prefix = (
        args.prefix.strip()
        if str(args.prefix).strip()
        else (
            f"env_{args.env_name}-trace-seed{int(args.seed)}"
            if trace_npz_path
            else f"env_{args.env_name}-{policy_args.recurrent_type}-seed{int(args.seed)}"
        )
    )
    paths = Paths(out_dir=out_dir, prefix=prefix)

    envs, _ = make_lr_venv(
        num_envs=1,
        env_name=str(args.env_name),
        seeds=[int(args.seed)],
        device=device,
        num_levels=1,
        start_level=int(args.seed),
        attach_task_id=False,
        **env_kwargs,
    )

    base_obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n
    obs_shape = (base_obs_shape[0] + 1, base_obs_shape[1], base_obs_shape[2]) if meta_attach else base_obs_shape

    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    def attach_task_channel(obs3: torch.Tensor, seed_i: int) -> torch.Tensor:
        if not meta_attach:
            return obs3
        expand = torch.full_like(obs3[:, :1, :, :], float(seed_i))
        return torch.cat([expand, obs3], dim=1)

    rgb0 = _obs_to_rgb_uint8(obs, meta_attach_task_id=meta_attach)

    snap_rgb = None
    snap_at = int(args.snap_at)
    steps = int(args.steps)
    det = bool(int(args.deterministic) != 0)

    if trace_npz_path:
        with np.load(trace_npz_path, allow_pickle=False) as z:
            actions = z["actions"].astype(np.int64, copy=False)
        if snap_at <= 0 or snap_at > int(actions.shape[0]):
            raise ValueError(f"--snap_at must be in [1, {int(actions.shape[0])}] for this trace.")
        # Replay up to snap_at using recorded actions.
        for t in range(int(snap_at)):
            act = int(actions[t])
            # VecEnv wrapper expects torch Tensor actions (same type used by the policy).
            obs, reward, done, infos = envs.step(torch.tensor([act], device=device, dtype=torch.int64))
            if isinstance(obs, tuple):
                obs = obs[0]
            if int(t + 1) == snap_at:
                snap_rgb = _obs_to_rgb_uint8(obs, meta_attach_task_id=meta_attach)
            if bool(done[0]):
                obs = envs.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]
    else:
        actor_critic = build_gru_policy(policy_args, obs_shape, num_actions, device)
        actor_critic.load_state_dict(ckpt["model_state_dict"])
        actor_critic.eval()

        h = torch.zeros(1, actor_critic.recurrent_hidden_state_size, device=device)
        masks = torch.zeros(1, 1, device=device)

        with torch.inference_mode():
            for t in range(steps):
                obs_in = attach_task_channel(obs, int(args.seed))
                action, h_next, _ = _policy_step_with_features(
                    actor_critic,
                    obs_in=obs_in,
                    rnn_h=h,
                    masks=masks,
                    deterministic=det,
                )

                obs, reward, done, infos = envs.step(action)
                if isinstance(obs, tuple):
                    obs = obs[0]

                h = h_next
                masks = torch.ones(1, 1, device=device)  # keep hidden across episodes (RL^2 style)

                if int(t + 1) == snap_at:
                    snap_rgb = _obs_to_rgb_uint8(obs, meta_attach_task_id=meta_attach)

                if bool(done[0]):
                    obs = envs.reset()
                    if isinstance(obs, tuple):
                        obs = obs[0]

    envs.close()

    if snap_rgb is None:
        raise RuntimeError(f"Failed to capture snap_at={snap_at}. Try smaller --snap_at or larger --steps.")

    # Save raw 64x64
    Image.fromarray(rgb0).save(paths.t0_png)
    Image.fromarray(snap_rgb).save(paths.mid_png)

    # Save upscaled
    _upscale_nearest(rgb0, int(args.upscale)).save(paths.t0_8x_png)
    _upscale_nearest(snap_rgb, int(args.upscale)).save(paths.mid_8x_png)

    # Save diff (amplified for visibility) then upscale
    d = ImageChops.difference(Image.fromarray(rgb0).convert("RGB"), Image.fromarray(snap_rgb).convert("RGB"))
    d = d.point(lambda v: min(255, int(v) * 8))  # amplify
    w, h = d.size
    d.resize((w * int(args.upscale), h * int(args.upscale)), Image.NEAREST).save(paths.diff_8x_png)

    stats = _diff_stats(rgb0, snap_rgb)
    print(f"saved: {paths.t0_8x_png}")
    print(f"saved: {paths.mid_8x_png}")
    print(f"saved: {paths.diff_8x_png}")
    print(
        f"diff: changed_pixels={stats['changed_pixels']}/{stats['total_pixels']} "
        f"max_diff={stats['max_diff']}"
    )


if __name__ == "__main__":
    main()

