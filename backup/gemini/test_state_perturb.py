
import sys
import os
import numpy as np
import gym
import torch

# Add paths
PROCGEN_TOOLS_PATH = "/root/test/procgen-tools-main"
if PROCGEN_TOOLS_PATH not in sys.path:
    sys.path.append(PROCGEN_TOOLS_PATH)

# Try to import procgen_tools, but handle missing gym3/procgen exports
try:
    import procgen
    # Patch for procgen_tools if needed
    if not hasattr(procgen, "ProcgenGym3Env"):
        class ProcgenGym3Env:
            pass
        procgen.ProcgenGym3Env = ProcgenGym3Env
except ImportError:
    pass

from procgen_tools import maze

def get_procgen_env_wrapper(env):
    """Find the underlying ProcgenEnv"""
    if hasattr(env, 'get_state'):
        return env
    if hasattr(env, 'callmethod'):
        # gym3 envs often use callmethod to bridge to C++
        return env
    if hasattr(env, 'unwrapped') and env.unwrapped is not env:
        return get_procgen_env_wrapper(env.unwrapped)
    if hasattr(env, 'env'):
        return get_procgen_env_wrapper(env.env)
    return None

def test_perturbation(env_name):
    print(f"\nTesting {env_name}...")
    # Use standard gym make
    try:
        env = gym.make(f"procgen-{env_name}-v0", start_level=0, num_levels=1, distribution_mode="easy")
        env.reset()
        
        procgen_env = get_procgen_env_wrapper(env)
        
        if procgen_env is None:
            print(f"Could not find underlying ProcgenEnv for {env_name}")
            return

        # Check if it uses get_state() directly or callmethod("get_state")
        if hasattr(procgen_env, 'get_state'):
            state_bytes_list = procgen_env.get_state()
        elif hasattr(procgen_env, 'callmethod'):
             state_bytes_list = procgen_env.callmethod("get_state")
        else:
            print("Found env but no get_state method")
            return
            
        state_bytes = state_bytes_list[0]
        
        # Only Maze has easy x/y parsing in procgen_tools currently?
        # Let's check if we can parse it.
        try:
            state = maze.EnvState(state_bytes)
            # Just print keys to see if it parsed something useful for non-maze envs
            # maze.EnvState is specific to maze but might share structure
            
            if env_name == "maze":
                # Important: state.state_vals returns a deep copy every time!
                # We must capture it, modify it, and then serialize it.
                vals = state.state_vals
                ents = vals['ents']
                
                # Print all entities types to be sure
                print(f"Entities count: {len(ents)}")
                for i, e in enumerate(ents):
                    print(f"Ent {i}: type={e['type'].val}, x={e['x'].val}, y={e['y'].val}")
                
                agent = ents[0]
                
                x_orig = agent['x'].val
                y_orig = agent['y'].val
                
                # Perturb
                print(f"Attempting to move agent from ({x_orig}, {y_orig}) to ({x_orig+1.0}, {y_orig+1.0})")
                
                vals['ents'][0]['x'].val = x_orig + 1.0
                vals['ents'][0]['y'].val = y_orig + 1.0
                
                new_bytes = maze._serialize_maze_state(vals)
                
                # Verify serialization changed something
                if new_bytes == state_bytes:
                    print("WARNING: Serialized bytes are IDENTICAL to original!")
                else:
                    print("Serialized bytes differ from original.")

                if hasattr(procgen_env, 'callmethod'):
                    procgen_env.callmethod("set_state", [new_bytes])
                else:
                    procgen_env.set_state([new_bytes])
                
                # Check
                if hasattr(procgen_env, 'callmethod'):
                     state_bytes_new = procgen_env.callmethod("get_state")[0]
                else:
                     state_bytes_new = procgen_env.get_state()[0]
                state_new = maze.EnvState(state_bytes_new)
                x_new = state_new.state_vals['ents'][0]['x'].val
                y_new = state_new.state_vals['ents'][0]['y'].val
                
                print(f"New Pos: ({x_new}, {y_new})")
                
                if abs(x_new - (x_orig + 1.0)) < 1e-3:
                    print("SUCCESS: X position updated correctly.")
                else:
                    print("FAILURE: X position did not update as expected.")
            else:
                print(f"Skipping detailed perturbation check for {env_name} (maze-specific tools), but get_state worked.")
                # For non-maze, we can still try to parse standard entity fields if they exist
                # But procgen-tools/maze.py might be maze-specific.
                
        except Exception as e:
            print(f"Parsing failed (expected for non-maze if schema differs): {e}")
            
    except Exception as e:
        print(f"FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_perturbation("maze")
    test_perturbation("coinrun")
    test_perturbation("jumper")

