import sys
import os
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
    parser.add_argument("--distribution_mode", type=str, default="easy")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False) # Often true for eval
    
    # Meta RL args (implied by folder name)
    parser.add_argument("--meta_rl", action="store_true", default=True)
    parser.add_argument("--meta_trials_per_task", type=int, default=10) # from folder name trial10
    parser.add_argument("--meta_attach_task_id", action="store_true", default=True) # Usually true for meta-rl
    parser.add_argument("--output_root", type=str, default=".")

    args = parser.parse_args()
    
    # Load checkpoint to get actual args
    print(f"Loading checkpoint from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # Update args from checkpoint if available
    if "args" in checkpoint:
        saved_args = checkpoint["args"]
        print("Found args in checkpoint, updating...")
        for k, v in saved_args.items():
            # Update if it exists in our parser (or just set it)
            setattr(args, k, v)
    
    # Force single process for visualization
    args.num_processes = 1
    
    device = torch.device(args.device)
    
    # Create Environment
    print(f"Creating environment: {args.env_name} (Standard Mode, Hard, Fixed Level)")
    
    envs, _ = make_lr_venv(
        num_envs=args.num_processes,
        env_name=args.env_name,
        seeds=[123], # Fixed seed
        device=device,
        num_levels=1, # Single repeating level
        start_level=0,
        no_ret_normalization=args.no_ret_normalization,
        distribution_mode="hard", 
        paint_vel_info=args.paint_vel_info,
        use_sequential_levels=args.use_sequential_levels,
        level_sampler_args=None,
    )
    
    # Create Model
    print("Building policy...")
    
    actor_critic = build_recurrent_policy(args, envs, device)
    
    # Load Weights
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    
    # Collection Loop
    print(f"Collecting {args.num_steps} steps...")
    
    hidden_states = []
    
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
        
    recurrent_hidden_states = torch.zeros(args.num_processes, actor_critic.recurrent_hidden_state_size).to(device)
    masks = torch.zeros(args.num_processes, 1).to(device)
    
    print("Starting collection...")
    
    for step in range(args.num_steps):
        with torch.no_grad():
            value, action, _, recurrent_hidden_states = actor_critic.act(
                obs, recurrent_hidden_states, masks, deterministic=True
            )
        
        # Store hidden state
        h_flat = recurrent_hidden_states[0].cpu().numpy()
        hidden_states.append(h_flat)
        
        obs, reward, done, infos = envs.step(action)
        
        if done[0]:
             print(f"Step {step}: Episode End. Reward={reward.item()}")

        # Update masks
        masks = torch.FloatTensor([[0.0] if done_ else [1.0] for done_ in done]).to(device)

    hidden_states = np.array(hidden_states)
    print(f"Collected hidden states shape: {hidden_states.shape}")
    print(f"Hidden states std: {np.std(hidden_states, axis=0).mean()}")
    
    # PCA and Plotting
    if len(hidden_states) > 10:
        print("Performing PCA...")
        pca = PCA(n_components=3)
        pca_states = pca.fit_transform(hidden_states)
        
        explained_variance = pca.explained_variance_ratio_
        print(f"Explained variance: {explained_variance}")
        
        # Plotting
        print("Plotting limit cycles...")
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
        
        # Construct output path
        os.makedirs(args.output_root, exist_ok=True)
        model_name = os.path.basename(args.model_path).replace(".tar", "")
        # Try to use run name from parent directory if possible for more context
        try:
            run_name = os.path.basename(os.path.dirname(os.path.dirname(args.model_path)))
            output_filename = f"limit_cycle_{args.env_name}_{args.recurrent_type}_{run_name}.png"
        except:
             output_filename = f"limit_cycle_{args.env_name}_{args.recurrent_type}_{model_name}.png"

        output_path = os.path.join(args.output_root, output_filename)
        plt.savefig(output_path, dpi=300)
        print(f"Saved plot to {output_path}")
        
    else:
        print("Not enough data for PCA.")

if __name__ == "__main__":
    main()
