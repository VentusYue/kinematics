#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

set -e
. /root/miniconda3/etc/profile.d/conda.sh
conda activate ede

MODEL_CKPT="/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_57016320.tar"
ROUTES_NPZ="${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320/data/routes.npz"
CYCLES_NPZ="${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320/data/pkd_cycles.npz"
OUT_DIR="${KIN_ROOT}/analysis/gemini/results_mamba_maze"

mkdir -p "${OUT_DIR}"

python ${KIN_ROOT}/analysis/gemini/lyapunov_analysis.py \
    --env_name="maze" \
    --model_ckpt="${MODEL_CKPT}" \
    --routes_npz="${ROUTES_NPZ}" \
    --pkd_cycles_npz="${CYCLES_NPZ}" \
    --output_plot="${OUT_DIR}/lyapunov_histogram.png" \
    --output_data="${OUT_DIR}/lyapunov_data.npz" \
    --num_samples=100 \
    --steps=50 \
    --perturb_h=0.1 \
    --perturb_xy=1.0 \
    --recurrent_type="mamba" \
    --hidden_size=256 \
    --arch="large" \
    --mamba_d_state=4 \
    --mamba_d_conv=4 \
    --mamba_n_layers=1 \
    --device="cuda:1"


