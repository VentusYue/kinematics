#!/usr/bin/env bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

set -euo pipefail

# Start multiple Lyapunov runs in tmux without using `conda run` (which can hang due to env locks).
#
# Usage:
#   ./start_tmux_runs.sh
#
# Attach:
#   tmux attach -t lyap

SESSION="${SESSION:-lyap}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux kill-session -t "$SESSION"
fi

ROOT="${KIN_ROOT}/analysis/lyapunov_mamba"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${ROOT}/runs/${RUN_ID}"
mkdir -p "${OUT_ROOT}"

BASE_PY="${KIN_ROOT}/analysis/lyapunov_mamba/lyapunov_mamba.py"

BOOT="source /root/miniconda3/etc/profile.d/conda.sh && conda activate ede"

CMD0="${BOOT} && python ${BASE_PY} --exp_dir ${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320 --out_dir ${OUT_ROOT}/maze_recover200 --num_tasks 512 --batch_tasks 16 --epsilon_fixed 0.10 --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 --num_repeats 2 --adapt_episodes 6 --pre_perturb_steps 64 --recovery_steps 200 --K 200 --q_shift 1.0 --device cuda:0"
CMD1="${BOOT} && python ${BASE_PY} --exp_dir ${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320 --out_dir ${OUT_ROOT}/maze_recover400 --num_tasks 512 --batch_tasks 16 --epsilon_fixed 0.10 --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 --num_repeats 2 --adapt_episodes 6 --pre_perturb_steps 64 --recovery_steps 400 --K 200 --q_shift 1.0 --device cuda:0"
CMD2="${BOOT} && python ${BASE_PY} --exp_dir ${KIN_ROOT}/experiments/run_20k_mamba_heist_step85983232 --out_dir ${OUT_ROOT}/heist_neural --num_tasks 512 --batch_tasks 16 --epsilon_fixed 0.10 --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 --num_repeats 2 --adapt_episodes 6 --pre_perturb_steps 64 --recovery_steps 200 --K 200 --q_shift 0.0 --device cuda:0"
CMD3="${BOOT} && python ${BASE_PY} --exp_dir ${KIN_ROOT}/experiments/run_20k_mamba_jumper_step93323264 --out_dir ${OUT_ROOT}/jumper_neural --num_tasks 512 --batch_tasks 16 --epsilon_fixed 0.10 --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 --num_repeats 2 --adapt_episodes 6 --pre_perturb_steps 64 --recovery_steps 200 --K 200 --q_shift 0.0 --device cuda:0"

tmux new-session -d -s "$SESSION" -n runs
tmux split-window -h -t "$SESSION":0
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION":0
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION":0
tmux select-layout -t "$SESSION":0 tiled

# Run each pane via bash -lc so the conda activation works reliably.
tmux send-keys -t "$SESSION":0.0 "bash -lc \"$CMD0\"" C-m
tmux send-keys -t "$SESSION":0.1 "bash -lc \"$CMD1\"" C-m
tmux send-keys -t "$SESSION":0.2 "bash -lc \"$CMD2\"" C-m
tmux send-keys -t "$SESSION":0.3 "bash -lc \"$CMD3\"" C-m

echo "[tmux] started session: ${SESSION}"
echo "[out]  ${OUT_ROOT}"
echo "Attach with: tmux attach -t ${SESSION}"


