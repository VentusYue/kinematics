## Lyapunov (Fig32) limit-cycle stability — Procgen (GRU / Mamba)

This folder contains a **new** Fig32-style Lyapunov analysis for the Procgen meta-RL policies in this repo.

### What this implements (paper protocol)

- **Paired executions** on the *real* environment (closed-loop).
- **Single perturbation** per task:
  - **Neural**: add Rademacher noise \( \Delta h \in \{\pm \epsilon\}^d \) once.
  - **Physical**: shift player **(x,y)** by **±1** in procgen world coords once (via `get_state/set_state`).
- **Recovery window**: wait `--recovery_steps` after perturbation.
- **FTLI** (finite-time Lyapunov indicator):
  - \( \delta_t = \| [(h-\tilde h)/h\_unit;\,(q-\tilde q)/q\_unit] \|_2 \)
  - \( \lambda = \frac{1}{K}\sum_{k=0}^{K-1}\log(\delta_{t+k+1}/\delta_{t+k}) \)
- Outputs:
  - **(a)** FTLI histogram at fixed `epsilon_fixed`
  - **(b)** “primary LE” vs `epsilon` sweep (mode of the FTLI histogram), with band across repeats

### Dependencies

- Use your existing conda env **`ede`** (procgen + baselines + torch).
- Requires `procgen_tools` (already present at `/root/test/procgen-tools-main`) for state parsing + serialization.

### Usage

#### Smoke test (fast)

```bash
conda run -n ede python /root/backup/kinematics/analysis/lyapunov_mamba/lyapunov_mamba.py \
  --exp_dir /root/backup/kinematics/experiments/run_20k_mamba_maze_step57016320 \
  --out_dir /root/backup/kinematics/analysis/lyapunov_mamba/out_smoke_maze \
  --num_tasks 64 \
  --batch_tasks 16 \
  --epsilon_fixed 0.10 \
  --epsilon_min 0.02 --epsilon_max 0.30 --epsilon_steps 6 \
  --adapt_episodes 6 \
  --pre_perturb_steps 64 \
  --recovery_steps 200 \
  --K 200 \
  --device cuda:0
```

#### Full run (slower)

```bash
conda run -n ede python /root/backup/kinematics/analysis/lyapunov_mamba/lyapunov_mamba.py \
  --exp_dir /root/backup/kinematics/experiments/run_20k_mamba_maze_step57016320 \
  --out_dir /root/backup/kinematics/analysis/lyapunov_mamba/out_maze_full \
  --num_tasks 2000 \
  --batch_tasks 64 \
  --epsilon_fixed 0.10 \
  --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 \
  --num_repeats 3 \
  --adapt_episodes 6 \
  --pre_perturb_steps 64 \
  --recovery_steps 200 \
  --K 200 \
  --device cuda:0
```

### Notes / knobs that matter

- If the trained curve never goes negative, increase `--adapt_episodes` and/or `--pre_perturb_steps`.
- If things “don’t recover”, reduce `--epsilon_max` or increase `--recovery_steps`.
- If you want **maze-style** physical perturbation “one grid cell”, `±1` in procgen world coords is the closest analogue (maze mouse uses `.5` offset internally).


