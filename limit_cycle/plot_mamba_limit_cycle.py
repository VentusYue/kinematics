import sys
import os
import re
import json
import time
import logging
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from collections import deque
import argparse

# Add parent directory to path to import level_replay
sys.path.append("/root/backup/kinematics")

from level_replay.model import Policy
from level_replay.envs import make_lr_venv, PROCGEN_ENVS

def _get_progress_iterator(total: int, desc: str):
    """
    Progress iterator with optional tqdm support.
    Does NOT affect determinism; only UI.
    """
    try:
        from tqdm import trange  # type: ignore

        return trange(total, desc=desc, dynamic_ncols=True)
    except Exception:
        # Fallback: simple range; we will print periodic updates via logging.
        return range(total)


def _safe_stem(s: str) -> str:
    # filesystem-friendly stem (keep alnum, dash, underscore, dot)
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s or "run"


def _infer_step_id(model_path: str) -> str | None:
    m = re.search(r"model_step_(\d+)", os.path.basename(model_path))
    return m.group(1) if m else None


def _setup_logging(log_path: Path | None, verbose: bool):
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, mode="w"))

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
    )


def build_recurrent_policy(args, envs, device):
    """
    Re-implementation/Adaptation of build_recurrent_policy from train_ppo_recurrent_mamba.py
    """
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n

    recurrent_type = getattr(args, "recurrent_type", "gru")
    
    base_kwargs = dict(
        recurrent=True,
        hidden_size=args.hidden_size,
        recurrent_type=recurrent_type,
    )

    # Mamba hyperparameters
    if recurrent_type == "mamba":
        base_kwargs.update(
            mamba_d_state=getattr(args, "mamba_d_state", 4),
            mamba_d_conv=getattr(args, "mamba_d_conv", 4),
            mamba_n_layers=getattr(args, "mamba_n_layers", 1),
            mamba_dt_min=getattr(args, "mamba_dt_min", 1e-3),
            mamba_dt_max=getattr(args, "mamba_dt_max", 1e-1),
        )

    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs=base_kwargs,
    )

    actor_critic.to(device)
    return actor_critic

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/saved/model_step_93323264.tar")
    parser.add_argument("--env_name", type=str, default="jumper")
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # Args needed for model reconstruction (defaults based on likely config)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--arch", type=str, default="impala") 
    parser.add_argument("--recurrent_type", type=str, default="mamba")
    parser.add_argument("--mamba_d_state", type=int, default=16) # Common default, will try to load from args
    parser.add_argument("--mamba_d_conv", type=int, default=4)
    parser.add_argument("--mamba_n_layers", type=int, default=1)
    
    # Env args
    parser.add_argument("--num_processes", type=int, default=1)
    # Keep default behavior consistent with the original script:
    # the visualization env used "hard" distribution unless explicitly overridden.
    parser.add_argument("--distribution_mode", type=str, default="hard")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False) # Often true for eval
    
    # Meta RL args (implied by folder name)
    parser.add_argument("--meta_rl", action="store_true", default=True)
    parser.add_argument("--meta_trials_per_task", type=int, default=10) # from folder name trial10
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True) # Usually true for meta-rl
    # Output args
    # - default to ./output
    # - accept --output as a friendlier alias (keeps backward compat with --output_root)
    parser.add_argument(
        "--output",
        "--output_root",
        dest="output_root",
        type=str,
        default="output",
        help="Directory to write plots into (default: ./output).",
    )
    parser.add_argument("--save_data", action="store_true", default=True, help="Save debug artifacts (.npz/.json).")
    parser.add_argument("--no_save_data", action="store_true", default=False, help="Disable saving debug artifacts.")
    parser.add_argument("--log_every", type=int, default=200, help="Log progress every N steps (fallback mode).")
    parser.add_argument("--verbose", action="store_true", default=False, help="Enable debug logging.")

    args = parser.parse_args()
    if args.no_save_data:
        args.save_data = False
    
    # Load checkpoint to get actual args
    # Build output directory + filenames early (also used for logging)
    step_id = _infer_step_id(args.model_path)
    exp_name = _safe_stem(os.path.basename(os.path.dirname(os.path.dirname(args.model_path))))
    base_stem = f"limit_cycle_{args.env_name}_{args.recurrent_type}_step{step_id or 'unknown'}"
    out_dir = Path(args.output_root) / _safe_stem(args.env_name) / _safe_stem(args.recurrent_type) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / f"{base_stem}.png"
    log_path = out_dir / f"{base_stem}.log"
    data_path = out_dir / f"{base_stem}.npz"
    meta_path = out_dir / f"{base_stem}.json"

    _setup_logging(log_path=log_path, verbose=args.verbose)
    logging.info("Loading checkpoint from %s", args.model_path)
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # Update args from checkpoint if available
    if "args" in checkpoint:
        saved_args = checkpoint["args"]
        logging.info("Found args in checkpoint, updating model-reconstruction args...")
        for k, v in saved_args.items():
            # Do NOT let checkpoint override CLI/env/output choices.
            # We only need checkpoint args for model reconstruction (e.g. arch/mamba dims).
            if k in {
                "model_path",
                "env_name",
                "device",
                "num_steps",
                "num_processes",
                "distribution_mode",
                "output_root",
            }:
                continue
            setattr(args, k, v)
    
    # Force single process for visualization
    args.num_processes = 1
    
    device = torch.device(args.device)
    
    # Create Environment
    logging.info(
        "Creating env=%s distribution_mode=%s (fixed single level, seed=123)",
        args.env_name,
        args.distribution_mode,
    )
    
    envs, _ = make_lr_venv(
        num_envs=args.num_processes,
        env_name=args.env_name,
        seeds=[123], # Fixed seed
        device=device,
        num_levels=1, # Single repeating level
        start_level=0,
        no_ret_normalization=args.no_ret_normalization,
        distribution_mode=args.distribution_mode,
        paint_vel_info=args.paint_vel_info,
        use_sequential_levels=args.use_sequential_levels,
        level_sampler_args=None,
    )
    
    # Create Model
    logging.info("Building policy arch=%s recurrent_type=%s hidden_size=%s", args.arch, args.recurrent_type, args.hidden_size)
    
    actor_critic = build_recurrent_policy(args, envs, device)
    
    # Load Weights
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    
    # Collection Loop
    logging.info("Collecting %d steps (deterministic=True)...", args.num_steps)
    
    hidden_states: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[bool] = []
    
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
        
    recurrent_hidden_states = torch.zeros(args.num_processes, actor_critic.recurrent_hidden_state_size).to(device)
    masks = torch.zeros(args.num_processes, 1).to(device)
    
    logging.info("Starting collection loop...")
    t0 = time.time()
    
    it = _get_progress_iterator(args.num_steps, desc=f"{args.env_name}:{args.recurrent_type}")
    for step in it:
        with torch.no_grad():
            value, action, _, recurrent_hidden_states = actor_critic.act(
                obs, recurrent_hidden_states, masks, deterministic=True
            )
        
        # Store hidden state
        h_flat = recurrent_hidden_states[0].detach().cpu().numpy()
        hidden_states.append(h_flat)
        actions.append(int(action[0].item()) if hasattr(action, "__len__") else int(action.item()))
        
        obs, reward, done, infos = envs.step(action)
        rewards.append(float(reward[0].item()) if hasattr(reward, "__len__") else float(reward.item()))
        dones.append(bool(done[0]) if hasattr(done, "__len__") else bool(done))
        
        if (hasattr(done, "__len__") and done[0]) or (not hasattr(done, "__len__") and done):
            logging.info("Step %d: episode end. reward=%s", step, rewards[-1])

        # Update masks
        masks = torch.FloatTensor([[0.0] if done_ else [1.0] for done_ in done]).to(device)
        if isinstance(it, range) and args.log_every > 0 and (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            logging.info("Progress %d/%d (%.1f%%) elapsed=%.1fs", step + 1, args.num_steps, 100.0 * (step + 1) / args.num_steps, dt)

    hidden_states = np.array(hidden_states)
    actions_arr = np.asarray(actions, dtype=np.int64)
    rewards_arr = np.asarray(rewards, dtype=np.float32)
    dones_arr = np.asarray(dones, dtype=np.bool_)

    hs_std = float(np.std(hidden_states, axis=0).mean())
    logging.info("Collected hidden_states shape=%s std_mean=%.6f", tuple(hidden_states.shape), hs_std)
    
    # PCA and Plotting
    if len(hidden_states) > 10:
        logging.info("Performing PCA...")
        pca = PCA(n_components=3)
        pca_states = pca.fit_transform(hidden_states)
        
        explained_variance = pca.explained_variance_ratio_
        logging.info("Explained variance: %s", explained_variance)
        
        # Plotting
        logging.info("Plotting limit cycles...")
        fig = plt.figure(figsize=(15, 5))
        
        alpha_ = 0.2
        
        # 1. PC1 vs PC2
        ax1 = fig.add_subplot(131)
        for i in range(len(pca_states) - 1):
             ax1.plot([pca_states[i, 0], pca_states[i+1, 0]], 
                      [pca_states[i, 1], pca_states[i+1, 1]], 
                      'b-', alpha=alpha_, linewidth=1)
        ax1.set_xlabel(f'PC1 ({explained_variance[0]:.3f})')
        ax1.set_ylabel(f'PC2 ({explained_variance[1]:.3f})')
        ax1.set_title('Neural Trajectory (PC1-PC2)')
        ax1.grid(True, alpha=0.3)

        # 2. PC2 vs PC3
        ax2 = fig.add_subplot(132)
        for i in range(len(pca_states) - 1):
             ax2.plot([pca_states[i, 1], pca_states[i+1, 1]], 
                      [pca_states[i, 2], pca_states[i+1, 2]], 
                      'r-', alpha=alpha_, linewidth=1)
        ax2.set_xlabel(f'PC2 ({explained_variance[1]:.3f})')
        ax2.set_ylabel(f'PC3 ({explained_variance[2]:.3f})')
        ax2.set_title('Neural Trajectory (PC2-PC3)')
        ax2.grid(True, alpha=0.3)
        
        # 3. PC1 vs PC3
        ax3 = fig.add_subplot(133)
        for i in range(len(pca_states) - 1):
             ax3.plot([pca_states[i, 0], pca_states[i+1, 0]], 
                      [pca_states[i, 2], pca_states[i+1, 2]], 
                      'g-', alpha=alpha_, linewidth=1)
        ax3.set_xlabel(f'PC1 ({explained_variance[0]:.3f})')
        ax3.set_ylabel(f'PC3 ({explained_variance[2]:.3f})')
        ax3.set_title('Neural Trajectory (PC1-PC3)')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plt.savefig(plot_path, dpi=300)
        logging.info("Saved plot to %s", str(plot_path))

        if args.save_data:
            meta = {
                "model_path": args.model_path,
                "env_name": args.env_name,
                "distribution_mode": args.distribution_mode,
                "num_steps": args.num_steps,
                "seed": 123,
                "arch": args.arch,
                "recurrent_type": args.recurrent_type,
                "hidden_size": getattr(args, "hidden_size", None),
                "mamba_d_state": getattr(args, "mamba_d_state", None),
                "mamba_d_conv": getattr(args, "mamba_d_conv", None),
                "mamba_n_layers": getattr(args, "mamba_n_layers", None),
                "hs_std_mean": hs_std,
                "explained_variance_ratio": explained_variance.tolist(),
                "output_dir": str(out_dir),
                "plot_path": str(plot_path),
                "data_path": str(data_path),
                "log_path": str(log_path),
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            np.savez_compressed(
                data_path,
                hidden_states=hidden_states.astype(np.float32, copy=False),
                pca_states=pca_states.astype(np.float32, copy=False),
                explained_variance_ratio=explained_variance.astype(np.float32, copy=False),
                pca_components=pca.components_.astype(np.float32, copy=False),
                pca_mean=pca.mean_.astype(np.float32, copy=False),
                actions=actions_arr,
                rewards=rewards_arr,
                dones=dones_arr,
            )
            logging.info("Saved debug data to %s (and meta to %s)", str(data_path), str(meta_path))
        
    else:
        logging.warning("Not enough data for PCA (len=%d).", len(hidden_states))

if __name__ == "__main__":
    main()
