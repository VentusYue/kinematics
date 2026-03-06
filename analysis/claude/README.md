# Lyapunov Limit Cycle Analysis for Procgen Meta-RL

## Overview

This folder contains the implementation and results of the Lyapunov limit cycle analysis for Procgen meta-RL policies, aiming to replicate Figure 32 from the paper.

## Files

- `lyapunov_analysis.py` - Main analysis script
- `results_mamba_maze/` - Results for Mamba model on Maze environment
- `results_coinrun/` - Results for GRU model on CoinRun environment  
- `results_mamba_jumper/` - Results for Mamba model on Jumper environment

## Methodology

### Paper's Approach (Reference) - Author's Clarification

**Key insight from the author:**
> "maze的物理的扰动就是：x/y 坐标的正负1，以一个很小的概率去施加这个扰动就行
> 别加的太狠了，过了的话就收敛不了了
> 大概就是整条路径上，只施加一次扰动，而且施加完了之后要等几个cycle让他recover"

**Translation:**
1. Physical perturbation: ±1 grid cell in x/y coordinates
2. Apply perturbation with very low probability - **only ONCE per trajectory**
3. Don't perturb too aggressively, otherwise it won't converge
4. After perturbation, **wait several cycles** for recovery
5. Same applies to other Procgen environments (CoinRun, Heist, etc.)

### FTLI Computation
The paper computes Finite-Time Lyapunov Indicators (FTLI) via:
1. Run actual closed-loop rollouts in the environment
2. Let the policy adapt and reach the limit cycle
3. Apply a **single** small HDS perturbation:
   - Neural perturbation: Δh ∈ {±0.1}^d added to hidden state
   - Physical perturbation: Δq ∈ {±1}^2 grid cell shift
4. Wait for several cycles and observe recovery
5. Measure divergence/convergence using dimensionless HDS norm:
   ```
   δ_t = ||[(h_t - h̃_t)/0.1; (q_t - q̃_t)/1]||_2
   ```
6. Compute FTLI as average log growth rate:
   ```
   λ_FTLI = (1/K) Σ log(δ_{t+k+1}/δ_{t+k})
   ```

### Current Implementation

This implementation uses pre-recorded PKD cycle data:
1. Load cycle hidden states from `pkd_cycles.npz` (sampled from trained model)
2. Load observation sequences from `routes.npz`
3. Run paired trajectories through the neural network:
   - Reference: starts from cycle hidden state
   - Perturbed: starts from cycle hidden state + ε noise
4. Both runs receive the **same** pre-recorded observations
5. Compute FTLI from neural state divergence

### Key Difference & Limitation

**Issue**: The current implementation drives both models with identical observations.
This means the observation-driven dynamics dominate, leading to similar contractive 
behavior for both trained and random models.

**Observation from results**:
- Mamba Maze: Trained peak = -0.095, Random peak = -0.101 (both negative)
- CoinRun GRU: Trained peak = -0.071, Random peak = -0.045 (both negative)

**Expected from paper**:
- Trained model: FTLI peak slightly below zero (contractive limit cycle) ✓
- Random model: FTLI peak well above zero (expansive/chaotic dynamics) ✗

**Root cause**: Without actual environment interaction, perturbations cannot propagate
through the observation channel. Both models see the same inputs and eventually
converge to observation-driven hidden states.

## Comparison with Other Implementations

### GPT Implementation (`analysis/gpt/fig32_lyapunov_procgen.py`)
- Uses actual environment rollouts with `procgen_tools` for state manipulation
- Shows mixed results: trained model has both positive and negative FTLI
- Control (random) model shows consistently negative FTLI

### Gemini Implementation (`analysis/gemini/lyapunov_procgen.py`)
- Similar approach with live environment rollouts
- Results show negative FTLI values (around -0.04 to -0.08)

## Conclusions

1. **The current PKD-based approach is NOT suitable for Fig 32 replication**
   - Requires actual closed-loop environment interaction
   - Pre-recorded observations force convergent dynamics

2. **Possible reasons both models show contraction**:
   - Observation dominance in recurrent dynamics
   - Architectural priors (Mamba/GRU inherent contractivity)
   - Insufficient perturbation propagation without environment feedback

3. **For proper replication**, use approaches like GPT/Gemini that:
   - Create actual Procgen environments
   - Apply physical state perturbations via `procgen_tools`
   - Let perturbations affect observations naturally

## Usage

```bash
python lyapunov_analysis.py \
  --exp_dir /path/to/experiment \
  --output_dir /path/to/output \
  --num_cycles 100 \
  --num_seeds 3 \
  --epsilon_steps 15 \
  --device cuda:0
```

## Results Summary

| Experiment | Model | Trained Peak | Random Peak | Status |
|------------|-------|--------------|-------------|--------|
| Mamba Maze | Mamba | -0.095 | -0.101 | Both negative (unexpected for random) |
| CoinRun | GRU | -0.071 | -0.045 | Both negative (unexpected for random) |

## Recommendation

For accurate Fig 32 replication, use the GPT implementation (`analysis/gpt/fig32_lyapunov_procgen.py`) 
which performs actual environment rollouts with proper HDS perturbations.

