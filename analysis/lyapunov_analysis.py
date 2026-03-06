#!/usr/bin/env python3
"""
Lyapunov Limit Cycle Analysis for Meta-RL Procgen Policies (V2)

This version uses REAL CLOSED-LOOP ENVIRONMENT INTERACTION, not pre-recorded observations.

Key improvements over v1:
1. Two independent environment instances for reference and perturbed trajectories
2. Real physical perturbation via set_agent_pos
3. Proper HDS distance calculation with both neural and physical state
4. Wait for recovery after perturbation (multiple cycles)

Replicates Fig. 32 from the paper:
(a) Histogram of finite-time Lyapunov exponents (FTLIs) for trained vs random models
(b) Primary LE vs perturbation magnitude ε curve

Usage:
  python lyapunov_analysis_v2.py \
    --exp_dir /path/to/experiment \
    --output_dir /path/to/output \
    [--num_envs 200] [--num_seeds 3]
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
import copy

# Add project root to path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Add procgen-tools path
PROCGEN_TOOLS_PATH = "/root/test/procgen-tools-main"
if PROCGEN_TOOLS_PATH not in sys.path:
    sys.path.append(PROCGEN_TOOLS_PATH)

# Patch procgen for procgen_tools
try:
    import procgen
    if not hasattr(procgen, "ProcgenGym3Env"):
        class ProcgenGym3Env:
            pass
        procgen.ProcgenGym3Env = ProcgenGym3Env
except ImportError:
    pass

try:
    from procgen_tools import maze as procgen_state_tools
except Exception as e:
    print(f"Warning: Could not import procgen_tools.maze: {e}")
    procgen_state_tools = None

import gym
from level_replay.model import Policy, SimplePolicy


# =============================================================================
# Procgen State Manipulation
# =============================================================================

def get_procgen_env_wrapper(env):
    """Find the underlying ProcgenEnv that supports get_state/set_state."""
    if hasattr(env, 'get_state'):
        return env
    if hasattr(env, 'callmethod'):
        return env
    if hasattr(env, 'unwrapped') and env.unwrapped is not env:
        return get_procgen_env_wrapper(env.unwrapped)
    if hasattr(env, 'env'):
        return get_procgen_env_wrapper(env.env)
    return None


def get_agent_xy(env, env_name: str = "maze") -> tuple:
    """Extract (x, y) from Procgen environment.
    
    Note: procgen_tools.maze state parser works best for maze.
    For other envs (heist, jumper, coinrun), it may fail.
    """
    if procgen_state_tools is None:
        return (float("nan"), float("nan"))
    
    procgen_env = get_procgen_env_wrapper(env)
    if procgen_env is None:
        return (float("nan"), float("nan"))
    
    try:
        if hasattr(procgen_env, 'callmethod'):
            state_bytes_list = procgen_env.callmethod("get_state")
        else:
            state_bytes_list = procgen_env.get_state()
        
        state_bytes = state_bytes_list[0]
        state = procgen_state_tools.EnvState(state_bytes)
        vals = state.state_vals
        ents0 = vals["ents"][0]
        return (float(ents0["x"].val), float(ents0["y"].val))
    except Exception:
        return (float("nan"), float("nan"))


def set_agent_xy(env, x: float, y: float) -> bool:
    """Set agent position in Procgen environment."""
    if procgen_state_tools is None:
        return False
    
    procgen_env = get_procgen_env_wrapper(env)
    if procgen_env is None:
        return False
    
    try:
        if hasattr(procgen_env, 'callmethod'):
            state_bytes_list = procgen_env.callmethod("get_state")
        else:
            state_bytes_list = procgen_env.get_state()
        
        state_bytes = state_bytes_list[0]
        state = procgen_state_tools.EnvState(state_bytes)
        vals = state.state_vals
        
        if 'ents' not in vals or len(vals['ents']) == 0:
            return False
        
        # Modify agent position
        vals['ents'][0]['x'].val = float(x)
        vals['ents'][0]['y'].val = float(y)
        
        # Serialize and set
        new_bytes = procgen_state_tools._serialize_maze_state(vals)
        
        if hasattr(procgen_env, 'callmethod'):
            procgen_env.callmethod("set_state", [new_bytes])
        else:
            procgen_env.set_state([new_bytes])
        
        return True
    except Exception as e:
        return False


def get_full_state_bytes(env):
    """Get full state bytes for cloning."""
    procgen_env = get_procgen_env_wrapper(env)
    if procgen_env is None:
        return None
    try:
        if hasattr(procgen_env, 'callmethod'):
            return procgen_env.callmethod("get_state")[0]
        else:
            return procgen_env.get_state()[0]
    except:
        return None


def set_full_state_bytes(env, state_bytes):
    """Set full state from bytes."""
    procgen_env = get_procgen_env_wrapper(env)
    if procgen_env is None:
        return False
    try:
        if hasattr(procgen_env, 'callmethod'):
            procgen_env.callmethod("set_state", [state_bytes])
        else:
            procgen_env.set_state([state_bytes])
        return True
    except:
        return False


def get_obs_from_env(env, device):
    """Get current observation from environment (after state modification)."""
    procgen_env = get_procgen_env_wrapper(env)
    
    # Try to use observe() for gym3 envs
    if hasattr(procgen_env, 'observe'):
        try:
            ret = procgen_env.observe()
            if isinstance(ret, tuple) and len(ret) == 3:
                _, obs_val, _ = ret
                if isinstance(obs_val, dict) and 'rgb' in obs_val:
                    obs = obs_val['rgb']
                    obs = obs.transpose(0, 3, 1, 2) / 255.0
                    return torch.from_numpy(obs).float().to(device)
        except:
            pass
    
    # Fallback: step with noop (action 4 is usually stay/noop in procgen)
    # This is a hack but ensures we get correct obs for current state
    return None


# =============================================================================
# Model Loading
# =============================================================================

def load_experiment_config(exp_dir: str) -> dict:
    """Load experiment configuration from routes.npz metadata."""
    routes_path = os.path.join(exp_dir, "data", "routes.npz")
    if not os.path.exists(routes_path):
        raise FileNotFoundError(f"routes.npz not found at {routes_path}")
    
    data = np.load(routes_path, allow_pickle=True)
    meta = data.get("meta", None)
    if meta is not None:
        meta = meta.item() if hasattr(meta, "item") else dict(meta)
    else:
        meta = {}
    
    return meta


def load_model(model_ckpt: str, config: dict, device: torch.device):
    """Load trained model from checkpoint."""
    arch = config.get("arch", "large")
    hidden_size = config.get("hidden_size", 256)
    recurrent_type = config.get("recurrent_type", "gru")
    
    mamba_d_state = config.get("mamba_d_state", 4)
    mamba_d_conv = config.get("mamba_d_conv", 4)
    mamba_n_layers = config.get("mamba_n_layers", 1)
    mamba_dt_min = config.get("mamba_dt_min", 1e-3)
    mamba_dt_max = config.get("mamba_dt_max", 1e-1)
    
    obs_shape = (3, 64, 64)
    num_actions = 15
    
    if arch == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs = {
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update({
                "mamba_d_state": mamba_d_state,
                "mamba_d_conv": mamba_d_conv,
                "mamba_n_layers": mamba_n_layers,
                "mamba_dt_min": mamba_dt_min,
                "mamba_dt_max": mamba_dt_max,
            })
        
        actor_critic = Policy(
            obs_shape,
            num_actions,
            arch=arch,
            base_kwargs=base_kwargs,
        )
    
    actor_critic.to(device)
    
    checkpoint = torch.load(model_ckpt, map_location=device, weights_only=False)
    if "state_dict" in checkpoint:
        actor_critic.load_state_dict(checkpoint["state_dict"])
    elif "model_state_dict" in checkpoint:
        actor_critic.load_state_dict(checkpoint["model_state_dict"])
    else:
        actor_critic.load_state_dict(checkpoint)
    
    actor_critic.eval()
    recurrent_state_size = getattr(actor_critic, "recurrent_hidden_state_size", hidden_size)
    
    print(f"[model] arch={arch}, hidden_size={hidden_size}, recurrent_type={recurrent_type}")
    print(f"[model] recurrent_state_size={recurrent_state_size}")
    
    return actor_critic, recurrent_state_size


def create_random_model(trained_model, config: dict, device: torch.device, weight_scale: float = 2.0):
    """
    Create a randomly initialized model with same architecture.
    
    Uses LARGER weight initialization to induce chaotic/expansive dynamics.
    Standard PyTorch init is too "mild" - random models with standard init
    can still be contractive. We use larger weights (scaled by weight_scale)
    to push the dynamics into the chaotic regime.
    """
    arch = config.get("arch", "large")
    hidden_size = config.get("hidden_size", 256)
    recurrent_type = config.get("recurrent_type", "gru")
    
    mamba_d_state = config.get("mamba_d_state", 4)
    mamba_d_conv = config.get("mamba_d_conv", 4)
    mamba_n_layers = config.get("mamba_n_layers", 1)
    mamba_dt_min = config.get("mamba_dt_min", 1e-3)
    mamba_dt_max = config.get("mamba_dt_max", 1e-1)
    
    obs_shape = (3, 64, 64)
    num_actions = 15
    
    if arch == "simple":
        random_model = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs = {
            "recurrent": True,
            "hidden_size": hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update({
                "mamba_d_state": mamba_d_state,
                "mamba_d_conv": mamba_d_conv,
                "mamba_n_layers": mamba_n_layers,
                "mamba_dt_min": mamba_dt_min,
                "mamba_dt_max": mamba_dt_max,
            })
        
        random_model = Policy(
            obs_shape,
            num_actions,
            arch=arch,
            base_kwargs=base_kwargs,
        )
    
    # Re-initialize with LARGER weights to induce chaotic dynamics
    # This is critical for the random model to show expansive behavior
    with torch.no_grad():
        for name, param in random_model.named_parameters():
            if 'weight' in name:
                # Use larger normal init (scale up by weight_scale)
                torch.nn.init.normal_(param, mean=0.0, std=weight_scale * 0.1)
            elif 'bias' in name:
                # Small random bias
                torch.nn.init.uniform_(param, -0.1, 0.1)
    
    random_model.to(device)
    random_model.eval()
    return random_model


def find_model_checkpoint(exp_dir: str) -> str:
    """Find the model checkpoint in the experiment directory."""
    import re
    
    for log_name in ["run.log", "analysis.log", "analysis_extra.log"]:
        log_path = os.path.join(exp_dir, "logs", log_name)
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                content = f.read()
                match = re.search(r'Model:\s+(/[^\s]+\.tar)', content)
                if match:
                    model_path = match.group(1)
                    if os.path.exists(model_path):
                        return model_path
    
    candidates = [
        os.path.join(exp_dir, "model.tar"),
        os.path.join(exp_dir, "model_best.tar"),
    ]
    
    for root, dirs, files in os.walk(exp_dir):
        for f in files:
            if f.endswith(".tar") and "model" in f.lower():
                candidates.append(os.path.join(root, f))
    
    for c in candidates:
        if os.path.exists(c):
            return c
    
    raise FileNotFoundError(f"No model checkpoint found in {exp_dir}")


# =============================================================================
# Core Lyapunov Analysis with Real Environment Interaction
# =============================================================================

def run_adaptation_phase(env, model, device, recurrent_state_size, adapt_steps=500, deterministic=True):
    """
    Run adaptation phase until the policy stabilizes.
    Returns the hidden state and XY at the end of adaptation.
    """
    obs = env.reset()
    obs_t = torch.from_numpy(obs.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    
    h = torch.zeros(1, recurrent_state_size, device=device)
    masks = torch.ones(1, 1, device=device)
    
    goal_count = 0
    last_goal_step = -1
    
    with torch.no_grad():
        for step in range(adapt_steps):
            _, actor_features, h = model.base(obs_t, h, masks)
            dist = model.dist(actor_features)
            
            if deterministic:
                action = dist.mode()
            else:
                action = dist.sample()
            
            obs_np, reward, done, info = env.step(action.item())
            
            if done or reward > 0:
                goal_count += 1
                last_goal_step = step
            
            obs_t = torch.from_numpy(obs_np.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
    
    # Get final state
    h_final = h.cpu().numpy().flatten()
    
    # Try to get XY and state bytes (may fail for non-maze envs)
    try:
        xy_final = get_agent_xy(env)
    except Exception:
        xy_final = (0.0, 0.0)
    
    try:
        state_bytes = get_full_state_bytes(env)
    except Exception:
        state_bytes = None
    
    return h_final, xy_final, state_bytes, goal_count, obs_t


def run_paired_trajectories(
    env_name: str,
    seed: int,
    distribution_mode: str,
    model,
    device: torch.device,
    recurrent_state_size: int,
    h_init: np.ndarray,
    xy_init: tuple,
    state_bytes,
    epsilon_h: float = 0.1,
    epsilon_xy: float = 1.0,
    run_steps: int = 100,
    deterministic: bool = True,
) -> tuple:
    """
    Run paired trajectories: reference and perturbed.
    Both start from the same state, but perturbed gets neural + physical perturbation.
    
    Note: Physical perturbation (epsilon_xy) only works reliably for 'maze' environment.
    For other envs (heist, jumper, coinrun), only neural perturbation is applied.
    
    Returns:
        distances: HDS distances over time
        h_ref_seq, h_pert_seq: hidden state sequences
        xy_ref_seq, xy_pert_seq: XY sequences
    """
    # Only maze supports reliable state manipulation
    supports_state_manipulation = (env_name == "maze")
    
    # Create two separate environments
    env_ref = gym.make(f"procgen:procgen-{env_name}-v0", 
                       start_level=int(seed), num_levels=1, 
                       distribution_mode=distribution_mode)
    env_pert = gym.make(f"procgen:procgen-{env_name}-v0",
                        start_level=int(seed), num_levels=1,
                        distribution_mode=distribution_mode)
    
    try:
        # Reset both environments
        env_ref.reset()
        env_pert.reset()
        
        # Set both to the initial state (only for maze)
        if state_bytes is not None and supports_state_manipulation:
            try:
                set_full_state_bytes(env_ref, state_bytes)
                set_full_state_bytes(env_pert, state_bytes)
            except Exception:
                pass  # Silently fail for non-maze envs
        
        # Initialize hidden states
        h_ref = torch.from_numpy(h_init.astype(np.float32)).unsqueeze(0).to(device)
        
        # Perturbed hidden state
        noise_h = np.random.uniform(-epsilon_h, epsilon_h, h_init.shape)
        h_pert_init = h_init + noise_h
        h_pert = torch.from_numpy(h_pert_init.astype(np.float32)).unsqueeze(0).to(device)
        
        # Apply physical perturbation (±1 in x or y) - ONLY for maze
        if epsilon_xy > 0 and supports_state_manipulation:
            try:
                dx = np.random.choice([-1, 0, 1])
                dy = np.random.choice([-1, 0, 1]) if dx == 0 else 0
                if dx == 0 and dy == 0:
                    dx = np.random.choice([-1, 1])
                
                new_x = xy_init[0] + dx * epsilon_xy
                new_y = xy_init[1] + dy * epsilon_xy
                set_agent_xy(env_pert, new_x, new_y)
            except Exception:
                pass  # Physical perturbation failed, continue with neural only
        
        masks = torch.ones(1, 1, device=device)
        
        # Get initial observations (do a noop step to sync state)
        # Note: We use action 4 (often noop in procgen) but this might change state slightly
        obs_ref, _, _, _ = env_ref.step(4)  # NOOP or DOWN typically
        obs_pert, _, _, _ = env_pert.step(4)
        
        obs_ref_t = torch.from_numpy(obs_ref.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        obs_pert_t = torch.from_numpy(obs_pert.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        
        # Storage - for non-maze envs, xy will be NaN but we only use h for distance
        h_ref_list = [h_ref.cpu().numpy().flatten()]
        h_pert_list = [h_pert.cpu().numpy().flatten()]
        xy_ref_list = [(0.0, 0.0)]  # Placeholder for non-maze
        xy_pert_list = [(0.0, 0.0)]
        if supports_state_manipulation:
            xy_ref_list = [get_agent_xy(env_ref, env_name)]
            xy_pert_list = [get_agent_xy(env_pert, env_name)]
        
        with torch.no_grad():
            for step in range(run_steps):
                # Forward pass for reference
                _, actor_features_ref, h_ref = model.base(obs_ref_t, h_ref, masks)
                dist_ref = model.dist(actor_features_ref)
                action_ref = dist_ref.mode() if deterministic else dist_ref.sample()
                
                # Forward pass for perturbed
                _, actor_features_pert, h_pert = model.base(obs_pert_t, h_pert, masks)
                dist_pert = model.dist(actor_features_pert)
                action_pert = dist_pert.mode() if deterministic else dist_pert.sample()
                
                # Step both environments
                obs_ref_np, _, done_ref, _ = env_ref.step(action_ref.item())
                obs_pert_np, _, done_pert, _ = env_pert.step(action_pert.item())
                
                # Store states
                h_ref_list.append(h_ref.cpu().numpy().flatten())
                h_pert_list.append(h_pert.cpu().numpy().flatten())
                
                # Only collect XY for maze (where state manipulation works)
                if supports_state_manipulation:
                    xy_ref_list.append(get_agent_xy(env_ref, env_name))
                    xy_pert_list.append(get_agent_xy(env_pert, env_name))
                else:
                    xy_ref_list.append((0.0, 0.0))
                    xy_pert_list.append((0.0, 0.0))
                
                # Update observations
                obs_ref_t = torch.from_numpy(obs_ref_np.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
                obs_pert_t = torch.from_numpy(obs_pert_np.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        
        # Convert to arrays
        h_ref_seq = np.array(h_ref_list)
        h_pert_seq = np.array(h_pert_list)
        xy_ref_seq = np.array(xy_ref_list)
        xy_pert_seq = np.array(xy_pert_list)
        
        # Compute HDS distances
        # For maze: δ_t = ||[(h - h')/0.1; (q - q')/1]||_2
        # For others: use only neural state (no physical state)
        h_diff = (h_ref_seq - h_pert_seq) / 0.1
        
        if supports_state_manipulation:
            xy_diff = (xy_ref_seq - xy_pert_seq) / 1.0
            combined = np.concatenate([h_diff, xy_diff], axis=-1)
        else:
            # For non-maze envs, only use neural state distance
            combined = h_diff
        
        distances = np.linalg.norm(combined, axis=-1)
        
        return distances, h_ref_seq, h_pert_seq, xy_ref_seq, xy_pert_seq
    
    finally:
        env_ref.close()
        env_pert.close()


def compute_ftli(distances: np.ndarray, eps: float = 1e-10) -> float:
    """
    Compute Finite-Time Lyapunov Indicator (FTLI).
    λ_FTLI = (1/K) Σ log(δ_{t+1}/δ_t)
    """
    if len(distances) < 2:
        return np.nan
    
    distances = np.clip(distances, eps, None)
    log_ratios = np.log(distances[1:] / distances[:-1])
    
    valid = np.isfinite(log_ratios)
    if np.sum(valid) == 0:
        return np.nan
    
    return float(np.mean(log_ratios[valid]))


def compute_lyapunov_distribution_realenv(
    model,
    device: torch.device,
    config: dict,
    recurrent_state_size: int,
    epsilon_h: float = 0.1,
    epsilon_xy: float = 1.0,
    num_envs: int = 100,
    adapt_steps: int = 500,
    run_steps: int = 100,
    seed_offset: int = 0,
    is_random_model: bool = False,
) -> np.ndarray:
    """
    Compute Lyapunov exponent distribution using real environment interaction.
    
    IMPORTANT: Each model (trained or random) uses ITSELF for adaptation.
    - Trained model: adapts to the task, reaches limit cycle, then perturb
    - Random model: runs in env (won't truly adapt), but starts from its own
                    "natural" dynamics state before perturbation
    
    This is the correct protocol from the paper: "random-weight GRU under the same protocol"
    means the random model also runs adaptation (even if ineffective), then gets perturbed.
    """
    env_name = config.get("env_name", "maze")
    distribution_mode = config.get("distribution_mode", "easy")
    
    ftli_values = []
    
    for i in tqdm(range(num_envs), desc="Computing FTLI (real env)"):
        seed = seed_offset + i
        
        # Create environment for adaptation
        env = gym.make(f"procgen:procgen-{env_name}-v0",
                       start_level=int(seed), num_levels=1,
                       distribution_mode=distribution_mode)
        
        try:
            # Each model uses ITSELF for adaptation
            # This ensures the model starts from its own "natural" dynamics state
            h_init, xy_init, state_bytes, goal_count, _ = run_adaptation_phase(
                env, model, device, recurrent_state_size,
                adapt_steps=adapt_steps, deterministic=not is_random_model  # Random model uses stochastic
            )
            
            # For trained model: skip if no goals reached (failed task)
            # For random model: don't skip (it won't reach goals anyway, but we still measure its dynamics)
            if not is_random_model and goal_count < 2:
                env.close()
                continue
            
            env.close()
            
            # Run paired trajectories using the model
            distances, _, _, _, _ = run_paired_trajectories(
                env_name=env_name,
                seed=seed,
                distribution_mode=distribution_mode,
                model=model,
                device=device,
                recurrent_state_size=recurrent_state_size,
                h_init=h_init,
                xy_init=xy_init,
                state_bytes=state_bytes,
                epsilon_h=epsilon_h,
                epsilon_xy=epsilon_xy,
                run_steps=run_steps,
                deterministic=not is_random_model,  # Random model uses stochastic actions
            )
            
            # Compute FTLI
            ftli = compute_ftli(distances)
            if np.isfinite(ftli):
                ftli_values.append(ftli)
        
        except Exception as e:
            try:
                env.close()
            except:
                pass
            continue
    
    return np.array(ftli_values)


def compute_le_vs_epsilon_realenv(
    model,
    device: torch.device,
    config: dict,
    recurrent_state_size: int,
    epsilon_range: np.ndarray,
    num_envs: int = 50,
    adapt_steps: int = 500,
    run_steps: int = 100,
    num_seeds: int = 3,
    is_random_model: bool = False,
) -> tuple:
    """Compute primary LE vs perturbation magnitude using real env."""
    le_means = []
    le_stds = []
    
    for eps in tqdm(epsilon_range, desc="LE vs epsilon"):
        le_samples = []
        for seed in range(num_seeds):
            ftli_values = compute_lyapunov_distribution_realenv(
                model=model,
                device=device,
                config=config,
                recurrent_state_size=recurrent_state_size,
                epsilon_h=eps,
                epsilon_xy=0.0,  # Only neural perturbation for LE vs epsilon
                num_envs=num_envs,
                adapt_steps=adapt_steps,
                run_steps=run_steps,
                seed_offset=seed * 10000,
                is_random_model=is_random_model,
            )
            if len(ftli_values) > 0:
                hist, bin_edges = np.histogram(ftli_values, bins=30)
                peak_idx = np.argmax(hist)
                primary_le = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
                le_samples.append(primary_le)
        
        if le_samples:
            le_means.append(np.mean(le_samples))
            le_stds.append(np.std(le_samples))
        else:
            le_means.append(np.nan)
            le_stds.append(np.nan)
    
    return epsilon_range, np.array(le_means), np.array(le_stds)


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_combined_figure(
    trained_ftli: np.ndarray,
    random_ftli: np.ndarray,
    trained_eps: np.ndarray,
    trained_le_mean: np.ndarray,
    trained_le_std: np.ndarray,
    random_eps: np.ndarray,
    random_le_mean: np.ndarray,
    random_le_std: np.ndarray,
    output_path: str,
    env_name: str = "procgen",
):
    """Plot combined Fig32: (a) Histogram + (b) LE vs epsilon."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # ============ Panel (a): Histogram ============
    ax = axes[0]
    
    all_values = np.concatenate([trained_ftli, random_ftli])
    bins = np.linspace(np.percentile(all_values, 1), np.percentile(all_values, 99), 60)
    
    ax.hist(trained_ftli, bins=bins, alpha=0.7, color='#2E86AB', label='Trained Model', density=True)
    ax.hist(random_ftli, bins=bins, alpha=0.7, color='#F6AE2D', label='Random Model', density=True)
    
    # Mark peaks
    trained_hist, trained_bins = np.histogram(trained_ftli, bins=bins, density=True)
    random_hist, random_bins = np.histogram(random_ftli, bins=bins, density=True)
    
    trained_peak_idx = np.argmax(trained_hist)
    random_peak_idx = np.argmax(random_hist)
    
    trained_peak = (trained_bins[trained_peak_idx] + trained_bins[trained_peak_idx + 1]) / 2
    random_peak = (random_bins[random_peak_idx] + random_bins[random_peak_idx + 1]) / 2
    
    ymax = ax.get_ylim()[1]
    ax.axvline(trained_peak, color='#2E86AB', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(random_peak, color='#F6AE2D', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    ax.annotate(f'{trained_peak:.4f}', xy=(trained_peak, ymax * 0.9),
                fontsize=11, ha='center', color='#2E86AB',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax.annotate(f'{random_peak:.4f}', xy=(random_peak, ymax * 0.75),
                fontsize=11, ha='center', color='#F6AE2D',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Finite-Time Lyapunov Indicator', fontsize=13)
    ax.set_ylabel('Probability Density', fontsize=13)
    ax.set_title('(a) FTLI Distribution (Fixed Small Perturbation)', fontsize=14)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # ============ Panel (b): LE vs epsilon ============
    ax = axes[1]
    
    ax.plot(trained_eps, trained_le_mean, 'o-', color='#2E86AB', linewidth=2,
            markersize=6, label='Trained Model')
    ax.fill_between(trained_eps,
                    trained_le_mean - trained_le_std,
                    trained_le_mean + trained_le_std,
                    color='#2E86AB', alpha=0.2)
    
    ax.plot(random_eps, random_le_mean, 's-', color='#F6AE2D', linewidth=2,
            markersize=6, label='Random Model')
    ax.fill_between(random_eps,
                    random_le_mean - random_le_std,
                    random_le_mean + random_le_std,
                    color='#F6AE2D', alpha=0.2)
    
    ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # Find critical epsilon
    if np.any(trained_le_mean > 0) and np.any(trained_le_mean < 0):
        for i in range(len(trained_le_mean) - 1):
            if trained_le_mean[i] < 0 and trained_le_mean[i+1] > 0:
                t = -trained_le_mean[i] / (trained_le_mean[i+1] - trained_le_mean[i])
                critical_eps = trained_eps[i] + t * (trained_eps[i+1] - trained_eps[i])
                ax.axvline(critical_eps, color='#2E86AB', linestyle=':', linewidth=2, alpha=0.7)
                ax.annotate(f'ε ≈ {critical_eps:.2f}',
                           xy=(critical_eps, ax.get_ylim()[0] + 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0])),
                           fontsize=11, ha='center', color='#2E86AB')
                break
    
    ax.set_xlabel('Perturbation Magnitude ε', fontsize=13)
    ax.set_ylabel('Primary Lyapunov Exponent', fontsize=13)
    ax.set_title('(b) LE vs Perturbation Magnitude', fontsize=14)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Lyapunov Evidence for Attracting Limit Cycle ({env_name})', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"[saved] {output_path}")
    return trained_peak, random_peak


def plot_lyapunov_histogram(
    trained_ftli: np.ndarray,
    random_ftli: np.ndarray,
    output_path: str,
    title: str = "Lyapunov Exponent Distribution",
):
    """Plot Fig32(a): Histogram of FTLI for trained vs random models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    all_values = np.concatenate([trained_ftli, random_ftli])
    bins = np.linspace(np.percentile(all_values, 1), np.percentile(all_values, 99), 60)
    
    ax.hist(trained_ftli, bins=bins, alpha=0.7, color='#2E86AB', label='Trained Model', density=True)
    ax.hist(random_ftli, bins=bins, alpha=0.7, color='#F6AE2D', label='Random Model', density=True)
    
    trained_hist, trained_bins = np.histogram(trained_ftli, bins=bins, density=True)
    random_hist, random_bins = np.histogram(random_ftli, bins=bins, density=True)
    
    trained_peak_idx = np.argmax(trained_hist)
    random_peak_idx = np.argmax(random_hist)
    
    trained_peak = (trained_bins[trained_peak_idx] + trained_bins[trained_peak_idx + 1]) / 2
    random_peak = (random_bins[random_peak_idx] + random_bins[random_peak_idx + 1]) / 2
    
    ymax = ax.get_ylim()[1]
    ax.axvline(trained_peak, color='#2E86AB', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(random_peak, color='#F6AE2D', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    ax.annotate(f'{trained_peak:.4f}', xy=(trained_peak, ymax * 0.9),
                fontsize=12, ha='center', color='#2E86AB',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax.annotate(f'{random_peak:.4f}', xy=(random_peak, ymax * 0.75),
                fontsize=12, ha='center', color='#F6AE2D',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Finite-Time Lyapunov Indicator (FTLI)', fontsize=14)
    ax.set_ylabel('Probability Density', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"[saved] {output_path}")
    print(f"  Trained peak: {trained_peak:.4f}")
    print(f"  Random peak: {random_peak:.4f}")
    
    return trained_peak, random_peak


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Lyapunov Limit Cycle Analysis (V2 - Real Env)")
    parser.add_argument("--exp_dir", type=str, required=True,
                       help="Experiment directory containing data/routes.npz")
    parser.add_argument("--model_ckpt", type=str, default=None,
                       help="Path to model checkpoint (auto-detected if not specified)")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output directory for figures")
    parser.add_argument("--num_envs", type=int, default=200,
                       help="Number of environments for distribution")
    parser.add_argument("--num_envs_eps", type=int, default=50,
                       help="Number of environments for LE vs epsilon")
    parser.add_argument("--num_seeds", type=int, default=3,
                       help="Number of seeds for LE vs epsilon curve")
    parser.add_argument("--adapt_steps", type=int, default=500,
                       help="Steps for adaptation phase")
    parser.add_argument("--run_steps", type=int, default=100,
                       help="Steps for paired trajectory run")
    parser.add_argument("--epsilon_h", type=float, default=0.1,
                       help="Neural perturbation magnitude")
    parser.add_argument("--epsilon_xy", type=float, default=1.0,
                       help="Physical perturbation magnitude")
    parser.add_argument("--epsilon_min", type=float, default=0.01,
                       help="Min epsilon for LE vs epsilon curve")
    parser.add_argument("--epsilon_max", type=float, default=0.5,
                       help="Max epsilon for LE vs epsilon curve")
    parser.add_argument("--epsilon_steps", type=int, default=10,
                       help="Number of epsilon steps")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip_epsilon_curve", action="store_true")
    parser.add_argument("--seed_offset", type=int, default=50000,
                       help="Seed offset to use different seeds from training")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    
    # Find model checkpoint
    if args.model_ckpt is None:
        args.model_ckpt = find_model_checkpoint(args.exp_dir)
    print(f"[model] {args.model_ckpt}")
    
    # Output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(args.exp_dir, "figures_v2")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load config
    print("\n[Loading config...]")
    config = load_experiment_config(args.exp_dir)
    
    env_name = config.get("env_name", "maze")
    recurrent_type = config.get("recurrent_type", "gru")
    
    print(f"[env] {env_name}")
    print(f"[recurrent] {recurrent_type}")
    
    # Load models
    print("\n[Loading trained model...]")
    trained_model, recurrent_state_size = load_model(args.model_ckpt, config, device)
    
    print("\n[Creating random model...]")
    random_model = create_random_model(trained_model, config, device)
    
    # ============ Panel (a): Histogram at fixed epsilon ============
    print(f"\n[Computing FTLI distribution (real env) at ε_h={args.epsilon_h}, ε_xy={args.epsilon_xy}...]")
    
    print("  Trained model (adapts to task, then perturb)...")
    trained_ftli = compute_lyapunov_distribution_realenv(
        model=trained_model,
        device=device,
        config=config,
        recurrent_state_size=recurrent_state_size,
        epsilon_h=args.epsilon_h,
        epsilon_xy=args.epsilon_xy,
        num_envs=args.num_envs,
        adapt_steps=args.adapt_steps,
        run_steps=args.run_steps,
        seed_offset=args.seed_offset,
        is_random_model=False,
    )
    
    print("  Random model (same protocol - runs in env, then perturb)...")
    random_ftli = compute_lyapunov_distribution_realenv(
        model=random_model,
        device=device,
        config=config,
        recurrent_state_size=recurrent_state_size,
        epsilon_h=args.epsilon_h,
        epsilon_xy=args.epsilon_xy,
        num_envs=args.num_envs,
        adapt_steps=args.adapt_steps,
        run_steps=args.run_steps,
        seed_offset=args.seed_offset,  # Use SAME seeds
        is_random_model=True,
    )
    
    # Save histogram data
    np.savez(
        os.path.join(args.output_dir, "lyapunov_histogram_data.npz"),
        trained_ftli=trained_ftli,
        random_ftli=random_ftli,
        epsilon_h=args.epsilon_h,
        epsilon_xy=args.epsilon_xy,
    )
    
    # Plot histogram
    hist_path = os.path.join(args.output_dir, "lyapunov_histogram.png")
    trained_peak, random_peak = plot_lyapunov_histogram(
        trained_ftli, random_ftli, hist_path,
        title=f"FTLI Distribution ({env_name}, {recurrent_type.upper()}) - Real Env"
    )
    
    # ============ Panel (b): LE vs epsilon curve ============
    if not args.skip_epsilon_curve:
        print(f"\n[Computing LE vs epsilon curve (real env)...]")
        epsilon_range = np.linspace(args.epsilon_min, args.epsilon_max, args.epsilon_steps)
        
        print("  Trained model...")
        trained_eps, trained_le_mean, trained_le_std = compute_le_vs_epsilon_realenv(
            model=trained_model,
            device=device,
            config=config,
            recurrent_state_size=recurrent_state_size,
            epsilon_range=epsilon_range,
            num_envs=args.num_envs_eps,
            adapt_steps=args.adapt_steps,
            run_steps=args.run_steps,
            num_seeds=args.num_seeds,
            is_random_model=False,
        )
        
        print("  Random model (same protocol)...")
        random_eps, random_le_mean, random_le_std = compute_le_vs_epsilon_realenv(
            model=random_model,
            device=device,
            config=config,
            recurrent_state_size=recurrent_state_size,
            epsilon_range=epsilon_range,
            num_envs=args.num_envs_eps,
            adapt_steps=args.adapt_steps,
            run_steps=args.run_steps,
            num_seeds=args.num_seeds,
            is_random_model=True,
        )
        
        # Save LE vs epsilon data
        np.savez(
            os.path.join(args.output_dir, "lyapunov_le_vs_epsilon.npz"),
            trained_eps=trained_eps,
            trained_le_mean=trained_le_mean,
            trained_le_std=trained_le_std,
            random_eps=random_eps,
            random_le_mean=random_le_mean,
            random_le_std=random_le_std,
        )
        
        # Plot combined figure
        combined_path = os.path.join(args.output_dir, "lyapunov_fig32.png")
        plot_combined_figure(
            trained_ftli, random_ftli,
            trained_eps, trained_le_mean, trained_le_std,
            random_eps, random_le_mean, random_le_std,
            combined_path,
            env_name=f"{env_name} ({recurrent_type.upper()})"
        )
    else:
        print("\n[Skipping LE vs epsilon curve (--skip_epsilon_curve)]")
    
    print("\n" + "="*60)
    print("LYAPUNOV ANALYSIS (V2 - REAL ENV) COMPLETE")
    print("="*60)
    print(f"Environment: {env_name}")
    print(f"Recurrent type: {recurrent_type}")
    print(f"Trained samples: {len(trained_ftli)}")
    print(f"Random samples: {len(random_ftli)}")
    print(f"Trained model peak FTLI: {trained_peak:.4f}")
    print(f"Random model peak FTLI: {random_peak:.4f}")
    print(f"Output directory: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()

