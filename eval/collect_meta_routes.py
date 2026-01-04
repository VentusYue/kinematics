#!/usr/bin/env python
"""
Collect meta-RL evaluation routes for Figure 5 analysis.

This script runs meta-evaluation on a trained recurrent PPO policy and saves
successful routes with their obs/actions/xy/hidden states for downstream
PKD (Periodic Kinematic Drive) analysis and CCA alignment.

Usage:
    python eval/collect_meta_routes.py \
        --model_ckpt /path/to/model.tar \
        --num_tasks 200 \
        --trials_per_task 5 \
        --deterministic 1 \
        --out_npz analysis_data/routes_meta_eval.npz
"""

import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

# Compatibility shim for older numpy APIs used by baselines
np.bool = np.bool_
np.float = np.float64
np.int = np.int_

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from level_replay.envs import make_lr_venv
from level_replay.model import Policy
from analysis.procgen_xy import get_xy, XYCaptureWrapper


def load_checkpoint(model_path, device):
    """Load a trained model checkpoint."""
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    args_dict = ckpt.get('args', {})
    return ckpt, args_dict


def build_policy_from_checkpoint(ckpt, args_dict, obs_shape, num_actions, device):
    """Build a Policy model from checkpoint."""
    arch = args_dict.get('arch', 'large')
    hidden_size = args_dict.get('hidden_size', 256)
    
    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=arch,
        base_kwargs={'recurrent': True, 'hidden_size': hidden_size},
    )
    actor_critic.load_state_dict(ckpt['model_state_dict'])
    actor_critic.to(device)
    actor_critic.eval()
    
    return actor_critic


def collect_meta_routes(
    model_path,
    num_tasks=200,
    trials_per_task=5,
    deterministic=True,
    device=None,
    test_seed_start=0,
    verbose=True,
    num_envs=32,
):
    """
    Collect meta-RL evaluation routes with (x,y) trajectory data.
    
    This implements a vectorized meta-RL evaluation loop that:
    1. Runs multiple environments in parallel for speed
    2. Manages hidden state (reset on task switch, keep between trials)
    3. Tracks trial count and switches tasks appropriately
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model checkpoint.
    num_tasks : int
        Number of task seeds to evaluate.
    trials_per_task : int
        Number of trials per task (K in meta-RL).
    deterministic : bool
        Use deterministic policy (mode) vs stochastic (sample).
    device : torch.device
        Device to run on.
    test_seed_start : int
        Starting seed for test tasks.
    verbose : bool
        Print progress.
    num_envs : int
        Number of parallel environments.
        
    Returns:
    --------
    dict: Route data with keys:
        - routes_obs: list of (T, 3, 64, 64) float32 arrays
        - routes_actions: list of (T,) int arrays
        - routes_xy: list of (T, 2) float arrays
        - routes_hidden: list of (T, H) float arrays
        - routes_rewards: list of (T,) float arrays
        - routes_seed: list of ints
        - routes_trial_id: list of ints
        - routes_ep_len: list of ints
        - routes_return: list of floats
        - routes_success: list of bools
        - grid_step: float
        - hidden_size: int
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    ckpt, args_dict = load_checkpoint(model_path, device)
    
    env_name = args_dict.get('env_name', 'maze')
    distribution_mode = args_dict.get('distribution_mode', 'easy')
    no_ret_normalization = args_dict.get('no_ret_normalization', False)
    paint_vel_info = args_dict.get('paint_vel_info', False)
    
    # Calculate seeds for each environment to ensure diversity
    total_episodes_needed = num_tasks * trials_per_task
    # Space out start seeds to avoid overlap
    spacing = max(1, total_episodes_needed // num_envs + 10)
    initial_seeds = [test_seed_start + i * spacing for i in range(num_envs)]
    
    # Create vectorized envs
    # passing seeds triggers LevelSampler, which allows us to control initial seeds
    envs, _ = make_lr_venv(
        num_envs=num_envs,
        env_name=env_name,
        seeds=initial_seeds,
        device=device,
        num_levels=0,
        start_level=0, 
        no_ret_normalization=no_ret_normalization,
        distribution_mode=distribution_mode,
        paint_vel_info=paint_vel_info,
        use_sequential_levels=True,
        level_sampler_args={'strategy': 'sequential'},
    )
    
    # Wrap environment to capture XY in info
    envs = XYCaptureWrapper(envs)
    
    # Build policy
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n
    actor_critic = build_policy_from_checkpoint(ckpt, args_dict, obs_shape, num_actions, device)
    hidden_size = actor_critic.recurrent_hidden_state_size
    
    # Storage for all routes (grouped by seed)
    routes_by_seed = defaultdict(list)
    
    # Initialize
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    
    recurrent_hidden_states = torch.zeros(num_envs, hidden_size, device=device)
    masks = torch.zeros(num_envs, 1, device=device)  # Start with mask=0 (new task)
    
    # Track state per env
    current_trial_ids = np.zeros(num_envs, dtype=np.int32)
    trials_completed_per_env = np.zeros(num_envs, dtype=np.int32)
    
    # Accumulators per env
    # Initialize with starting state
    env_accumulators = []
    
    # Get initial (x, y) and grid_step for each env
    grid_step = 1.0 # Default fallback
    for i in range(num_envs):
        acc = {
            'obs': [obs[i].cpu().numpy()],
            'actions': [],
            'xy': [],
            'hidden': [recurrent_hidden_states[i].cpu().numpy()],
            'rewards': [],
            'valid': True
        }
        try:
            cx, cy, gs, _ = get_xy(envs, idx=i)
            acc['xy'].append([cx, cy])
            grid_step = gs
        except Exception as e:
            if verbose: print(f"Initial XY failed for env {i}: {e}")
            acc['xy'].append([0.0, 0.0])
            acc['valid'] = False
        env_accumulators.append(acc)
        
    episodes_collected = 0
    pbar = tqdm(total=total_episodes_needed, desc='Collecting routes', disable=not verbose)
    
    while episodes_collected < total_episodes_needed:
        # Get action
        with torch.no_grad():
            _, actions, _, new_hidden_states = actor_critic.act(
                obs, recurrent_hidden_states, masks, deterministic=deterministic
            )
        
        # Step env
        obs, rewards, dones, infos = envs.step(actions)
        
        # Process each env
        for i in range(num_envs):
            # Record action and reward
            env_accumulators[i]['actions'].append(actions[i].item())
            env_accumulators[i]['rewards'].append(rewards[i].item())
            
            # Check XY
            info = infos[i]
            xy_data = info.get('xy')
            if xy_data is None:
                if env_accumulators[i]['valid']:
                    if verbose: 
                        print(f"XY extraction failed in env {i}: {info.get('xy_error', 'Unknown')}")
                env_accumulators[i]['valid'] = False
                cx, cy = 0.0, 0.0
            else:
                cx, cy = xy_data
            
            if dones[i]:
                # Episode done
                ep_info = info.get('episode', {})
                ep_return = ep_info.get('r', sum(env_accumulators[i]['rewards']))
                ep_len = ep_info.get('l', len(env_accumulators[i]['actions']))
                seed = info.get('level_seed', -1) # -1 if unknown
                success = ep_return > 0
                
                # Store route data if valid
                if env_accumulators[i]['valid']:
                    route_data = {
                        'obs': np.stack(env_accumulators[i]['obs'], axis=0).astype(np.float32),
                        'actions': np.array(env_accumulators[i]['actions'], dtype=np.int32),
                        'xy': np.array(env_accumulators[i]['xy'], dtype=np.float32),
                        'hidden': np.stack(env_accumulators[i]['hidden'], axis=0).astype(np.float32),
                        'rewards': np.array(env_accumulators[i]['rewards'], dtype=np.float32),
                        'seed': seed,
                        'trial_id': current_trial_ids[i],
                        'ep_len': ep_len,
                        'ep_return': float(ep_return),
                        'success': success,
                    }
                    routes_by_seed[seed].append(route_data)
                    
                    episodes_collected += 1
                    pbar.update(1)
                elif verbose:
                    print(f"Skipping invalid trial (seed {seed})")
                
                # Update task/trial state
                trials_completed_per_env[i] += 1
                
                if trials_completed_per_env[i] >= trials_per_task:
                    # Task switch: reset hidden state
                    masks[i] = 0.0
                    trials_completed_per_env[i] = 0
                    current_trial_ids[i] = 0
                else:
                    # Same task: keep hidden state
                    masks[i] = 1.0
                    current_trial_ids[i] += 1
                
                # Reset accumulators for new episode
                env_accumulators[i]['obs'] = [obs[i].cpu().numpy()]
                env_accumulators[i]['actions'] = []
                env_accumulators[i]['rewards'] = []
                
                # Get initial state for new episode
                try:
                    cx_new, cy_new, _, _ = get_xy(envs, idx=i)
                    env_accumulators[i]['xy'] = [[cx_new, cy_new]]
                    env_accumulators[i]['valid'] = True
                except:
                    env_accumulators[i]['xy'] = [[0.0, 0.0]]
                    env_accumulators[i]['valid'] = False
                
                # Set initial hidden state for new episode
                # If mask=0, hidden state is effectively zeroed for next act call
                # But we need to store the correct starting hidden state in the accumulator
                if masks[i] == 0:
                    env_accumulators[i]['hidden'] = [np.zeros(hidden_size, dtype=np.float32)]
                else:
                    env_accumulators[i]['hidden'] = [new_hidden_states[i].cpu().numpy()]

            else:
                # Continue episode
                masks[i] = 1.0
                
                # Append current step data
                env_accumulators[i]['obs'].append(obs[i].cpu().numpy())
                env_accumulators[i]['xy'].append([cx, cy])
                env_accumulators[i]['hidden'].append(new_hidden_states[i].cpu().numpy())
        
        # Update recurrent states for next step
        recurrent_hidden_states = new_hidden_states.clone()
        recurrent_hidden_states = recurrent_hidden_states * masks

    pbar.close()
    envs.close()
    
    # Select best route per seed (successful + shortest)
    selected_routes = []
    # Sort seeds to be deterministic
    for seed in sorted(routes_by_seed.keys()):
        trials = routes_by_seed[seed]
        # Filter successful trials
        successful = [t for t in trials if t['success']]
        
        if successful:
            # Select shortest successful trial
            best = min(successful, key=lambda t: t['ep_len'])
            selected_routes.append(best)
    
    # Limit to num_tasks if we collected more
    if len(selected_routes) > num_tasks:
        selected_routes = selected_routes[:num_tasks]
    
    if verbose:
        print(f"\nCollected {len(selected_routes)} successful routes")
    
    # Pack into final format
    result = {
        'routes_obs': [r['obs'] for r in selected_routes],
        'routes_actions': [r['actions'] for r in selected_routes],
        'routes_xy': [r['xy'] for r in selected_routes],
        'routes_hidden': [r['hidden'] for r in selected_routes],
        'routes_rewards': [r['rewards'] for r in selected_routes],
        'routes_seed': np.array([r['seed'] for r in selected_routes], dtype=np.int32),
        'routes_trial_id': np.array([r['trial_id'] for r in selected_routes], dtype=np.int32),
        'routes_ep_len': np.array([r['ep_len'] for r in selected_routes], dtype=np.int32),
        'routes_return': np.array([r['ep_return'] for r in selected_routes], dtype=np.float32),
        'routes_success': np.array([r['success'] for r in selected_routes], dtype=bool),
        'grid_step': grid_step,
        'hidden_size': hidden_size,
    }
    
    return result


def save_routes(routes_data, output_path):
    """Save routes data to npz file."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    
    # Convert lists to object arrays for variable-length sequences
    np.savez_compressed(
        output_path,
        routes_obs=np.array(routes_data['routes_obs'], dtype=object),
        routes_actions=np.array(routes_data['routes_actions'], dtype=object),
        routes_xy=np.array(routes_data['routes_xy'], dtype=object),
        routes_hidden=np.array(routes_data['routes_hidden'], dtype=object),
        routes_rewards=np.array(routes_data['routes_rewards'], dtype=object),
        routes_seed=routes_data['routes_seed'],
        routes_trial_id=routes_data['routes_trial_id'],
        routes_ep_len=routes_data['routes_ep_len'],
        routes_return=routes_data['routes_return'],
        routes_success=routes_data['routes_success'],
        grid_step=routes_data['grid_step'],
        hidden_size=routes_data['hidden_size'],
    )
    print(f"Saved routes to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Collect meta-RL routes for Figure 5 analysis')
    parser.add_argument('--model_ckpt', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--num_tasks', type=int, default=200,
                        help='Number of task seeds to evaluate')
    parser.add_argument('--trials_per_task', type=int, default=5,
                        help='Number of trials per task')
    parser.add_argument('--deterministic', type=int, default=1,
                        help='Use deterministic policy (1) or stochastic (0)')
    parser.add_argument('--test_seed_start', type=int, default=0,
                        help='Starting seed for test tasks')
    parser.add_argument('--out_npz', type=str, default='analysis_data/routes_meta_eval.npz',
                        help='Output path for routes data')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, cpu, or auto')
    parser.add_argument('--num_envs', type=int, default=32,
                        help='Number of parallel environments')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    print(f"Loading model from: {args.model_ckpt}")
    
    # Collect routes
    routes_data = collect_meta_routes(
        model_path=args.model_ckpt,
        num_tasks=args.num_tasks,
        trials_per_task=args.trials_per_task,
        deterministic=bool(args.deterministic),
        device=device,
        test_seed_start=args.test_seed_start,
        verbose=True,
        num_envs=args.num_envs,
    )
    
    # Save
    save_routes(routes_data, args.out_npz)
    
    # Print summary
    print(f"\nSummary:")
    print(f"  Total routes: {len(routes_data['routes_seed'])}")
    if len(routes_data['routes_success']) > 0:
        print(f"  Success rate: {routes_data['routes_success'].mean():.1%}")
        print(f"  Mean episode length: {routes_data['routes_ep_len'].mean():.1f}")
        print(f"  Mean return: {routes_data['routes_return'].mean():.2f}")


if __name__ == '__main__':
    main()
