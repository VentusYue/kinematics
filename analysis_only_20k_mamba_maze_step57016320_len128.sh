#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

# =============================================================================
# Analysis-only pipeline (NO COLLECTION) for:
#   - Maze / Mamba checkpoint @ step 57,016,320
#   - Length limit: max_length = 128
#
# This re-runs PKD + CCA + trajectory stats on an existing routes.npz.
#
# Usage:
#   ./analysis_only_20k_mamba_maze_step57016320_len128.sh
#   ./analysis_only_20k_mamba_maze_step57016320_len128.sh --skip-pkd
# =============================================================================

set -e

SKIP_PKD=false
while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-pkd)
      SKIP_PKD=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--skip-pkd]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      exit 1
      ;;
  esac
done

# =============================================================================
# INPUTS
# =============================================================================

# Existing collection output (routes)
SOURCE_ROUTES="${KIN_ROOT}/experiments/run_20k_mamba_maze_step57016320/data/routes.npz"

# Model checkpoint used for PKD replay (must match the policy family)
MODEL_CKPT="/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_57016320.tar"

# Model arch / recurrent config (must match checkpoint)
ARCH="large"
HIDDEN_SIZE=256
RECURRENT_TYPE="mamba"
MAMBA_D_STATE=4
MAMBA_D_CONV=4
MAMBA_N_LAYERS=1
MAMBA_DT_MIN="1e-3"
MAMBA_DT_MAX="1e-1"

# =============================================================================
# OUTPUTS
# =============================================================================

EXP_NAME="analysis_20k_mamba_maze_step57016320_len128"
BASE_OUT_DIR="${KIN_ROOT}/experiments"
EXP_DIR="${BASE_OUT_DIR}/${EXP_NAME}"
DATA_DIR="${EXP_DIR}/data"
FIGURES_DIR="${EXP_DIR}/figures"
LOGS_DIR="${EXP_DIR}/logs"

ROUTES_NPZ="${DATA_DIR}/routes.npz"
CYCLES_NPZ="${DATA_DIR}/pkd_cycles.npz"
LOG_FILE="${LOGS_DIR}/analysis.log"

# =============================================================================
# CONFIG
# =============================================================================

DEVICE="cuda:1"

# PKD params
NUM_H0=20
WARMUP_PERIODS=8
SAMPLE_PERIODS=2
AC_MATCH_THRESH=0.5
SEED=42
MIN_LENGTH="5"
MAX_LENGTH="128"

# CCA params (kept consistent with the 20k run script defaults)
NUM_MODES=10
FILTER_OUTLIERS="true"
PCA_DIM_X=50
PCA_DIM_Y=50
RIDGE_NORM="global"
GRID_UNIT_ESTIMATOR="axis_mode"
GLOBAL_SCALE_QUANTILE="0.95"
GLOBAL_TARGET_RADIUS="9.0"
RIDGE_RADIUS_SCALE="0.8"
RIDGE_AGGREGATE="max"
RIDGE_NORMALIZE_PATH="false"

# =============================================================================
# SETUP
# =============================================================================

. /root/miniconda3/etc/profile.d/conda.sh
conda activate ede
cd ${KIN_ROOT}

mkdir -p "${DATA_DIR}" "${FIGURES_DIR}" "${LOGS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║     ANALYSIS ONLY (PKD+CCA+STATS, NO COLLECT) — 20K MAZE      ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Source routes:  ${SOURCE_ROUTES}"
echo "Model ckpt:     ${MODEL_CKPT}"
echo "Device:         ${DEVICE}"
echo "Output dir:     ${EXP_DIR}"
echo ""
echo "PKD params:"
echo "  ├── num_h0:          ${NUM_H0}"
echo "  ├── warmup_periods:  ${WARMUP_PERIODS}"
echo "  ├── sample_periods:  ${SAMPLE_PERIODS}"
echo "  ├── ac_match_thresh: ${AC_MATCH_THRESH}"
echo "  └── max_length:      ${MAX_LENGTH}"
echo ""

if [ ! -f "${SOURCE_ROUTES}" ]; then
  echo "[ERROR] Source routes not found: ${SOURCE_ROUTES}"
  exit 1
fi
if [ ! -f "${MODEL_CKPT}" ]; then
  echo "[ERROR] Model checkpoint not found: ${MODEL_CKPT}"
  exit 1
fi

# Link (or copy) routes into this experiment for reproducibility
if [ ! -f "${ROUTES_NPZ}" ]; then
  ln -s "${SOURCE_ROUTES}" "${ROUTES_NPZ}" 2>/dev/null || cp "${SOURCE_ROUTES}" "${ROUTES_NPZ}"
fi

# =============================================================================
# STEP 1: PKD
# =============================================================================

PKD_TIME=0
if [ "${SKIP_PKD}" = true ]; then
  echo "╭──────────────────────────────────────────────────────────────╮"
  echo "│ STEP 1: PKD Cycle Sampling [SKIPPED]                         │"
  echo "╰──────────────────────────────────────────────────────────────╯"
  echo ""
  if [ ! -f "${CYCLES_NPZ}" ]; then
    echo "[ERROR] Cycles file not found: ${CYCLES_NPZ}"
    exit 1
  fi
else
  echo "╭──────────────────────────────────────────────────────────────╮"
  echo "│ STEP 1: PKD Cycle Sampling                                   │"
  echo "╰──────────────────────────────────────────────────────────────╯"
  echo ""

  PKD_START=$(date +%s)

  LENGTH_ARGS=""
  [ -n "${MIN_LENGTH}" ] && LENGTH_ARGS="${LENGTH_ARGS} --min_length=${MIN_LENGTH}"
  [ -n "${MAX_LENGTH}" ] && LENGTH_ARGS="${LENGTH_ARGS} --max_length=${MAX_LENGTH}"

  python -W ignore analysis/pkd_cycle_sampler.py \
    --model_ckpt="${MODEL_CKPT}" \
    --routes_npz="${ROUTES_NPZ}" \
    --out_npz="${CYCLES_NPZ}" \
    --device="${DEVICE}" \
    --num_h0=${NUM_H0} \
    --warmup_periods=${WARMUP_PERIODS} \
    --sample_periods=${SAMPLE_PERIODS} \
    --ac_match_thresh=${AC_MATCH_THRESH} \
    --seed=${SEED} \
    --arch="${ARCH}" \
    --hidden_size=${HIDDEN_SIZE} \
    --recurrent_type="${RECURRENT_TYPE}" \
    --mamba_d_state=${MAMBA_D_STATE} \
    --mamba_d_conv=${MAMBA_D_CONV} \
    --mamba_n_layers=${MAMBA_N_LAYERS} \
    --mamba_dt_min=${MAMBA_DT_MIN} \
    --mamba_dt_max=${MAMBA_DT_MAX} \
    ${LENGTH_ARGS}

  PKD_END=$(date +%s)
  PKD_TIME=$((PKD_END - PKD_START))
  echo ""
  echo "[STEP 1 COMPLETE] PKD sampling: ${PKD_TIME}s"
  echo ""
fi

# =============================================================================
# STEP 2: CCA
# =============================================================================

echo "╭──────────────────────────────────────────────────────────────╮"
echo "│ STEP 2: CCA Alignment Analysis                               │"
echo "╰──────────────────────────────────────────────────────────────╯"
echo ""

CCA_START=$(date +%s)

CCA_ARGS="--num_modes=${NUM_MODES} --pca_dim_x=${PCA_DIM_X} --pca_dim_y=${PCA_DIM_Y}"
[ "${FILTER_OUTLIERS}" = "true" ] && CCA_ARGS="${CCA_ARGS} --filter_outliers"
CCA_ARGS="${CCA_ARGS} --ridge_norm=${RIDGE_NORM} --grid_unit_estimator=${GRID_UNIT_ESTIMATOR} --global_scale_quantile=${GLOBAL_SCALE_QUANTILE} --global_target_radius=${GLOBAL_TARGET_RADIUS} --ridge_radius_scale=${RIDGE_RADIUS_SCALE} --ridge_aggregate=${RIDGE_AGGREGATE}"
[ "${RIDGE_NORMALIZE_PATH}" = "true" ] && CCA_ARGS="${CCA_ARGS} --ridge_normalize_path"

python -W ignore analysis/cca_alignment.py \
  --cycles_npz="${CYCLES_NPZ}" \
  --routes_npz="${ROUTES_NPZ}" \
  --out_dir="${FIGURES_DIR}" \
  ${CCA_ARGS}

CCA_END=$(date +%s)
CCA_TIME=$((CCA_END - CCA_START))
echo ""
echo "[STEP 2 COMPLETE] CCA analysis: ${CCA_TIME}s"
echo ""

# =============================================================================
# STEP 3: STATS
# =============================================================================

echo "╭──────────────────────────────────────────────────────────────╮"
echo "│ STEP 3: Trajectory Statistics                                │"
echo "╰──────────────────────────────────────────────────────────────╯"
echo ""

STATS_START=$(date +%s)
python -W ignore analysis/trajectory_stats.py \
  --routes_npz="${ROUTES_NPZ}" \
  --out_dir="${FIGURES_DIR}"
STATS_END=$(date +%s)
STATS_TIME=$((STATS_END - STATS_START))

echo ""
echo "[STEP 3 COMPLETE] Statistics: ${STATS_TIME}s"
echo ""

TOTAL_TIME=$((PKD_TIME + CCA_TIME + STATS_TIME))
echo "Done. Total (pkd+cca+stats): ${TOTAL_TIME}s"


