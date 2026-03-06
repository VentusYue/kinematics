#!/usr/bin/env bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

set -euo pipefail

# Convenience wrapper for the new Fig32 Lyapunov analysis.
#
# Usage:
#   ./run_lyapunov_mamba.sh /path/to/experiment [out_dir]
#
# Example:
#   ./run_lyapunov_mamba.sh ${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320

EXP_DIR="${1:-}"
OUT_DIR="${2:-}"

if [[ -z "${EXP_DIR}" ]]; then
  echo "Usage: $0 <exp_dir> [out_dir]"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${OUT_DIR}" ]]; then
  EXP_NAME="$(basename "${EXP_DIR}")"
  OUT_DIR="${SCRIPT_DIR}/out_${EXP_NAME}"
fi

mkdir -p "${OUT_DIR}"

echo "=============================================="
echo "Lyapunov Fig32 (vectorized, single-perturb)   "
echo "=============================================="
echo "exp_dir : ${EXP_DIR}"
echo "out_dir : ${OUT_DIR}"
echo "=============================================="

# Activate conda env 'ede' inside this shell (avoids `conda run` lock contention).
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ede

python "${SCRIPT_DIR}/lyapunov_mamba.py" \
  --exp_dir "${EXP_DIR}" \
  --out_dir "${OUT_DIR}" \
  --num_tasks 200 \
  --batch_tasks 16 \
  --epsilon_fixed 0.10 \
  --epsilon_min 0.02 --epsilon_max 0.50 --epsilon_steps 12 \
  --num_repeats 3 \
  --adapt_episodes 6 \
  --pre_perturb_steps 64 \
  --recovery_steps 200 \
  --K 200 \
  --device cuda:0

echo ""
echo "Done: ${OUT_DIR}"


