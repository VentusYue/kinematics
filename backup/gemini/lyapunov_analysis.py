
import os
import sys
import numpy as np
import torch
import gym
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import copy

# Add paths
PROCGEN_TOOLS_PATH = "/root/test/procgen-tools-main"
if PROCGEN_TOOLS_PATH not in sys.path:
    sys.path.append(PROCGEN_TOOLS_PATH)

# Try to import procgen_tools, but handle missing gym3/procgen exports
try:
    import procgen
    if not hasattr(procgen, "ProcgenGym3Env"):
        class ProcgenGym3Env:
            pass
        procgen.ProcgenGym3Env = ProcgenGym3Env
except ImportError:
    pass

from procgen_tools import maze

# Add project root
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from level_replay.model import Policy, SimplePolicy

def get_procgen_env_wrapper(env):
    """Find the underlying ProcgenEnv"""
    if hasattr(env, 'get_state'):
        return env
    if hasattr(env, 'callmethod'):
        return env
    if hasattr(env, 'unwrapped') and env.unwrapped is not env:
        return get_procgen_env_wrapper(env.unwrapped)
    if hasattr(env, 'env'):
        return get_procgen_env_wrapper(env.env)
    return None

def set_agent_pos(env, x, y, env_name="maze"):
    procgen_env = get_procgen_env_wrapper(env)
    if procgen_env is None:
        return False
    
    try:
        if hasattr(procgen_env, 'callmethod'):
            state_bytes_list = procgen_env.callmethod("get_state")
        else:
            state_bytes_list = procgen_env.get_state()
            
        state_bytes = state_bytes_list[0]
        
        # We use maze.EnvState for all envs if possible, assuming 'ents' structure is similar
        # For non-maze envs, this might be risky, but 'ents' usually exists
        state = maze.EnvState(state_bytes)
        vals = state.state_vals
        
        # Check if ents exist
        if 'ents' not in vals or len(vals['ents']) == 0:
            return False
            
        # Set pos
        vals['ents'][0]['x'].val = float(x)
        vals['ents'][0]['y'].val = float(y)
        
        new_bytes = maze._serialize_maze_state(vals)
        
        if hasattr(procgen_env, 'callmethod'):
            procgen_env.callmethod("set_state", [new_bytes])
        else:
            procgen_env.set_state([new_bytes])
            
        return True
    except Exception as e:
        print(f"Error setting pos: {e}")
        return False

def load_model(model_ckpt, args, device, obs_shape, num_actions):
    # Similar to pkd_cycle_sampler
    recurrent_type = getattr(args, "recurrent_type", "gru")
    
    if args.arch == "simple":
        actor_critic = SimplePolicy(obs_shape, num_actions)
    else:
        base_kwargs = {
            "recurrent": True,
            "hidden_size": args.hidden_size,
            "recurrent_type": recurrent_type,
        }
        if recurrent_type == "mamba":
            base_kwargs.update({
                "mamba_d_state": getattr(args, "mamba_d_state", 4),
                "mamba_d_conv": getattr(args, "mamba_d_conv", 4),
                "mamba_n_layers": getattr(args, "mamba_n_layers", 1),
                "mamba_dt_min": getattr(args, "mamba_dt_min", 1e-3),
                "mamba_dt_max": getattr(args, "mamba_dt_max", 1e-1),
            })
            
        actor_critic = Policy(
            obs_shape,
            num_actions,
            arch=args.arch,
            base_kwargs=base_kwargs,
        )
    
    actor_critic.to(device)
    checkpoint = torch.load(model_ckpt, map_location=device)
    
    if 'state_dict' in checkpoint:
        actor_critic.load_state_dict(checkpoint['state_dict'])
    elif 'model_state_dict' in checkpoint:
        actor_critic.load_state_dict(checkpoint['model_state_dict'])
    else:
        actor_critic.load_state_dict(checkpoint)
        
    actor_critic.eval()
    return actor_critic

def run_trajectory(env, model, h_init, steps, device, recurrent_type="gru"):
    """
    Run the environment for `steps` using model initialized with `h_init`.
    Returns:
        states: (T, H)
        xy: (T, 2)
        obs: (T, ...)
    """
    obs = env.reset() # This resets to the state we set? No, reset() resets to seed.
    # We shouldn't call reset() if we already set the state.
    # But gym usually requires reset() to get first obs.
    # If we used set_state, we should get obs from set_state or just step.
    # Procgen set_state doesn't return obs.
    # We can get obs via env.observe() or just step(0) or similar?
    # Standard gym doesn't support "get current obs".
    # BUT, we can call reset() first, THEN set_state.
    # Then we have the obs from reset(), but that's the obs BEFORE set_state.
    # If we set_state, the obs changes.
    
    # Workaround: reset(), then set_state(), then step with NOOP to get obs?
    # No, stepping advances time.
    
    # Procgen wrapper:
    procgen_env = get_procgen_env_wrapper(env)
    if hasattr(procgen_env, 'callmethod'):
        # We can get obs from gym3 interface
        # But we are using gym wrapper.
        pass
        
    # For now, let's assume we call reset(), then set_state.
    # How to get the *correct* observation for the new state?
    # reset() returns obs.
    # If we change state, that obs is stale.
    # We can force a step with action -1 or similar? No.
    
    # Actually, we can use the fact that we run paired trajectories.
    # If both start from same set_state, we can just use the obs from the first step?
    # No, we need h_init to act on the *first* obs.
    
    # HACK: The only way to get fresh obs without stepping is to rely on the fact that
    # ProcgenGym3Env might expose it, or we accept a 1-step lag in "correct" observation,
    # OR we assume the first observation doesn't change much (bad assumption).
    
    # Better approach:
    # 1. env.reset()
    # 2. set_agent_pos(...)
    # 3. obs, _, _, _ = env.step(no_op) # Waste one step? 
    # But this changes state.
    
    # Wait, test_state_perturb.py used gym.make().
    # Let's check how to get obs after set_state.
    # In gym3: env.observe() returns (reward, obs, first).
    
    # Let's try to access observe() through the wrapper.
    if hasattr(procgen_env, 'observe'):
        ret = procgen_env.observe()
        # print(f"DEBUG: observe() returned type {type(ret)}")
        # If it returns tuple (rew, obs, first)
        if isinstance(ret, tuple) and len(ret) == 3:
             _, obs_val, _ = ret
             if isinstance(obs_val, dict) and 'rgb' in obs_val:
                 obs = obs_val['rgb']
                 obs = obs.transpose(0, 3, 1, 2) / 255.0 # (1, C, H, W)
                 obs = torch.from_numpy(obs).float().to(device)
             elif isinstance(obs_val, np.ndarray):
                 # Maybe it's already the array? But usually it's dict.
                 # If wrapped by some gym adapter, maybe observe() behaves differently?
                 # But get_procgen_env_wrapper looks for inner env.
                 obs = obs_val
                 # Assuming (B, H, W, C)
                 obs = obs.transpose(0, 3, 1, 2) / 255.0
                 obs = torch.from_numpy(obs).float().to(device)
             else:
                 print(f"Unknown obs type from observe(): {type(obs_val)}")
                 # Fallback
                 obs = env.reset()
                 # (H, W, C) -> (C, H, W)
                 obs = obs.transpose(2, 0, 1)
                 obs = torch.from_numpy(obs).float().to(device).unsqueeze(0) / 255.0
        else:
             print(f"Unknown observe() return structure: {ret}")
             obs = env.reset()
             obs = obs.transpose(2, 0, 1)
             obs = torch.from_numpy(obs).float().to(device).unsqueeze(0) / 255.0
    else:
        # Fallback: Just reset
        obs = env.reset()
        obs = obs.transpose(2, 0, 1)
        obs = torch.from_numpy(obs).float().to(device).unsqueeze(0) / 255.0
    
    # Prepare hidden state
    h = torch.from_numpy(h_init).float().to(device).unsqueeze(0) # (1, H)
    if recurrent_type == "mamba":
        # Mamba state shape? h_init from PKD is likely (1, recurrent_state_size)
        # If we use batch size 1, it should be (1, recurrent_state_size)
        pass
        
    collected_h = []
    collected_xy = []
    
    # Create masks
    masks = torch.ones(1, 1, device=device)
    
    # Run
    for _ in range(steps):
        # Forward
        with torch.no_grad():
            _, actor_features, h_next = model.base(obs, h, masks)
            dist = model.dist(actor_features)
            action = dist.mode()
            
        action_scalar = action.item()
        
        # Step
        obs_np, _, done, info = env.step(action_scalar)
        
        # Store h (before update? or after? PKD uses h_current)
        # PKD: _, _, h_current = model.base(obs_t, h_current, masks)
        # So h_next corresponds to state AFTER seeing obs.
        collected_h.append(h_next.cpu().numpy().flatten())
        
        # Get XY
        # Standard gym procgen doesn't give XY in info easily, we need to extract it
        if hasattr(procgen_env, 'get_state'):
             # This is slow, but accurate
             state_bytes = procgen_env.get_state()[0]
             state = maze.EnvState(state_bytes)
             agent = state.state_vals['ents'][0]
             xy = (agent['x'].val, agent['y'].val)
             collected_xy.append(xy)
        else:
             collected_xy.append((0,0))
             
        # Update obs/h
        h = h_next
        # obs_np is (H, W, C)
        obs_np = obs_np.transpose(2, 0, 1)
        obs = torch.from_numpy(obs_np).float().to(device).unsqueeze(0) / 255.0
        
        if done:
            break
            
    return np.array(collected_h), np.array(collected_xy)

def analyze_lyapunov(args):
    device = torch.device(args.device)
    
    # Load data
    print(f"Loading {args.routes_npz}")
    routes_data = np.load(args.routes_npz, allow_pickle=True)
    print(f"Loading {args.pkd_cycles_npz}")
    cycles_data = np.load(args.pkd_cycles_npz, allow_pickle=True)
    
    cycles_hidden = cycles_data["cycles_hidden"]
    cycles_route_id = cycles_data["cycles_route_id"]
    
    # Load model
    sample_obs = routes_data["routes_obs"][0]
    obs_shape = sample_obs.shape[1:]
    model = load_model(args.model_ckpt, args, device, obs_shape, 15)
    
    results = []
    
    # Select subset of cycles
    indices = np.random.choice(len(cycles_hidden), min(args.num_samples, len(cycles_hidden)), replace=False)
    
    for idx in tqdm(indices):
        route_id = cycles_route_id[idx]
        # cycles_hidden stores the full cycle (T, H). We take the first state.
        h_star_seq = cycles_hidden[idx]
        h_star = h_star_seq[0] # (H,)
        
        # Get Seed
        seed = routes_data["routes_seed"][route_id]
        
        # Get start XY from route (optional, can just rely on seed)
        xy_star = routes_data["routes_xy"][route_id][0]
        
        # Create Pair
        # Run 1: Reference
        # Run 2: Perturbed
        
        trajs = []
        for run_type in ["ref", "pert"]:
            env = gym.make(f"procgen-{args.env_name}-v0", start_level=int(seed), num_levels=1, distribution_mode="hard")
            
            # Reset to get base state
            env.reset()
            
            # Force XY (to match route exactly)
            set_agent_pos(env, xy_star[0], xy_star[1], args.env_name)
            
            h_init = h_star.copy()
            
            # Perturb
            if run_type == "pert":
                # Neural Perturbation
                if args.perturb_h > 0:
                    h_init = h_init + np.random.uniform(-args.perturb_h, args.perturb_h, size=h_init.shape)
                
                # Physical Perturbation
                if args.perturb_xy > 0:
                    # Randomly +1 or -1 in x or y
                    dx = np.random.choice([-1, 0, 1])
                    dy = np.random.choice([-1, 0, 1]) if dx == 0 else 0
                    if dx == 0 and dy == 0: dx = 1 # Ensure some perturbation
                    
                    new_x = xy_star[0] + dx * args.perturb_xy
                    new_y = xy_star[1] + dy * args.perturb_xy
                    set_agent_pos(env, new_x, new_y, args.env_name)
            
            # Run
            hs, xys = run_trajectory(env, model, h_init, args.steps, device, args.recurrent_type)
            trajs.append((hs, xys))
            env.close()
            
        # Compute divergence
        h1, xy1 = trajs[0]
        h2, xy2 = trajs[1]
        
        min_len = min(len(h1), len(h2))
        h1, h2 = h1[:min_len], h2[:min_len]
        xy1, xy2 = xy1[:min_len], xy2[:min_len]
        
        # HDS Norm
        # delta_t = || [(h - h')/0.1 ; (q - q')/1] ||
        
        delta_h = np.linalg.norm(h1 - h2, axis=1) / 0.1
        delta_q = np.linalg.norm(xy1 - xy2, axis=1) / 1.0
        
        delta_t = np.sqrt(delta_h**2 + delta_q**2)
        
        # FTLI
        # log growth
        # We need average log(delta_{t+1}/delta_t) ?
        # Or just log(delta_T / delta_0) / T ?
        # Paper says: (1/K) sum log(delta_{t+k+1}/delta_{t+k})
        # This is equivalent to (1/K) log(delta_{t+K}/delta_t)
        
        if len(delta_t) > 1 and delta_t[0] > 1e-9:
             ftli = np.log(delta_t[-1] / delta_t[0]) / len(delta_t)
             results.append(ftli)
             
    # Plot histogram
    plt.figure()
    plt.hist(results, bins=20)
    plt.title(f"FTLI Distribution ({args.env_name})")
    plt.xlabel("FTLI")
    plt.savefig(args.output_plot)
    print(f"Saved plot to {args.output_plot}")
    
    np.savez(args.output_data, ftli=results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", type=str, default="maze")
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--routes_npz", type=str, required=True)
    parser.add_argument("--pkd_cycles_npz", type=str, required=True)
    parser.add_argument("--output_plot", type=str, default="lyapunov_hist.png")
    parser.add_argument("--output_data", type=str, default="lyapunov_data.npz")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--perturb_h", type=float, default=0.1)
    parser.add_argument("--perturb_xy", type=float, default=1.0)
    parser.add_argument("--recurrent_type", type=str, default="gru")
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--arch", type=str, default="impala")
    parser.add_argument("--device", type=str, default="cuda")
    
    # Mamba args
    parser.add_argument("--mamba_d_state", type=int, default=16)
    parser.add_argument("--mamba_d_conv", type=int, default=4)
    parser.add_argument("--mamba_n_layers", type=int, default=1)
    
    args = parser.parse_args()
    analyze_lyapunov(args)

