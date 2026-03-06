# `analysis/gpt/` — Fig32 Lyapunov / FTLI (Procgen meta‑RL)

This folder contains a **Fig32-style** finite-time Lyapunov indicator (FTLI) implementation for Procgen recurrent policies (GRU or Mamba).

## What it does

- Runs **meta‑RL style** rollouts: the environment resets between episodes, but **the recurrent hidden state is NOT reset** (matching your `eval/collect_meta_routes.py` behavior).
- Captures a snapshot after adaptation, then launches **paired executions** with a fixed initial separation and measures contraction/expansion via FTLI.
- Also supports the "single perturbation along the path" protocol (recommended for Maze): with small probability, apply **one** x/y ±1 physical nudge (and optional hidden nudge), then wait a few cycles/steps to recover and compute FTLI on the recovery window.
- Produces a **two‑panel Fig32-style plot**:
  - (a) FTLI histogram at a fixed \(\epsilon\)
  - (b) Mean FTLI vs \(\epsilon\) with a variability band

## Script

- `fig32_lyapunov_procgen.py`: main CLI; saves both `.npz` + `.png` to `--out_dir` (defaults to `run_dir/figures`).
  - Default output (if `--out_dir` is not set): `kinematics/analysis/gpt/results/<run_name>/`

## Usage (Maze: physical + neural perturbations)

Example (your Mamba Maze run):

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ede

python kinematics/analysis/gpt/fig32_lyapunov_procgen.py \
  --run_dir /root/backup/kinematics/experiments/run_20k_mamba_maze_step57016320 \
  --model_ckpt /root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_57016320.tar \
  --device cuda:0 \
  --num_tasks 256 \
  --adapt_episodes 6 \
  --max_steps 256 \
  --protocol single_perturb \
  --perturb_prob 0.01 \
  --burn_in_steps 256 \
  --max_total_steps 4096 \
  --K 256 \
  --eps_list 0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4 \
  --hist_eps 0.1 \
  --physical_mode maze_shift \
  --random_control 1 \
  --tag fig32
```

Outputs:
- `kinematics/analysis/gpt/results/<run_name>/fig32_lyapunov_<tag>.png`
- `kinematics/analysis/gpt/results/<run_name>/fig32_lyapunov_<tag>.npz`

## Notes / limitations

- **Physical perturbations** (`--physical_mode maze_shift`) are only supported for **Procgen Maze** because we rely on a safe serializer via `procgen_tools.maze.EnvState.set_mouse_pos`.
- For other Procgen games, use `--physical_mode none` (neural perturbation only). The script still computes the HDS distance including \((x,y)\) if parsable, but does not apply a controlled position offset.


