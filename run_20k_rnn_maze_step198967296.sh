#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

set -e

ENV_NAME="maze" \
MODEL_CKPT="/root/logs/ppo/meta-rl-maze-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_198967296.tar" \
EXP_NAME="run_20k_rnn_maze_step198967296" \
DEVICE="cuda:1" \
exec bash "${KIN_ROOT}/run_20k_rnn_analysis_common.sh" "$@"

