#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

set -e

ENV_NAME="jumper" \
MODEL_CKPT="/root/logs/ppo/meta-rl-jumper-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_191758336.tar" \
EXP_NAME="run_20k_rnn_jumper_step191758336" \
DEVICE="cuda:0" \
exec bash "${KIN_ROOT}/run_20k_rnn_analysis_common.sh" "$@"

