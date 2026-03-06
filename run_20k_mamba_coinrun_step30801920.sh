#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

# =============================================================================
# Run pipeline (COLLECT + PKD + CCA + STATS) for CoinRun / Mamba checkpoint.
#
# Note: file name intentionally starts with "run_" (this script DOES collect).
#
# Usage:
#   ./run_20k_mamba_coinrun_step30801920.sh
#   ./run_20k_mamba_coinrun_step30801920.sh --skip-collect
#   ./run_20k_mamba_coinrun_step30801920.sh --skip-pkd
#   ./run_20k_mamba_coinrun_step30801920.sh --collect-only
# =============================================================================

set -e

SKIP_COLLECT=false
SKIP_PKD=false
COLLECT_ONLY=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-collect)
      SKIP_COLLECT=true
      shift
      ;;
    --skip-pkd)
      SKIP_PKD=true
      shift
      ;;
    --collect-only)
      COLLECT_ONLY=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--skip-collect] [--skip-pkd] [--collect-only]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      exit 1
      ;;
  esac
done

# =============================================================================
# MODEL CHECKPOINT
# =============================================================================

MODEL_CKPT="/root/logs/ppo/meta-rl-coinrun-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_30801920.tar"

# =============================================================================
# EXP OUTPUT
# =============================================================================

EXP_NAME="run_20k_mamba_coinrun_step30801920"
BASE_OUT_DIR="${KIN_ROOT}/experiments"
EXP_DIR="${BASE_OUT_DIR}/${EXP_NAME}"
DATA_DIR="${EXP_DIR}/data"
FIGURES_DIR="${EXP_DIR}/figures"
LOGS_DIR="${EXP_DIR}/logs"

ROUTES_NPZ="${DATA_DIR}/routes.npz"
CYCLES_NPZ="${DATA_DIR}/pkd_cycles.npz"
LOG_FILE="${LOGS_DIR}/run.log"

# =============================================================================
# CONFIG (collection)
# =============================================================================

DEVICE="cuda:1"
ENV_NAME="coinrun"
DISTRIBUTION_MODE="easy"

ARCH="large"
HIDDEN_SIZE=256
RECURRENT_TYPE="mamba"
MAMBA_D_STATE=4
MAMBA_D_CONV=4
MAMBA_N_LAYERS=1
MAMBA_DT_MIN="1e-3"
MAMBA_DT_MAX="1e-1"

NUM_TASKS=20000
SEED_OFFSET=0
NUM_PROCESSES=128
MAX_STEPS=512
ADAPT_EPISODES=6
RECORD_EPISODES=2
MIN_LEN=5
REQUIRE_SUCCESS=1

# PERF (keep compile off for Mamba stability)
USE_COMPILE=0
USE_AMP=1

# =============================================================================
# CONFIG (PKD)
# =============================================================================

NUM_H0=20
WARMUP_PERIODS=8
SAMPLE_PERIODS=2
AC_MATCH_THRESH=0.5
SEED=42
MIN_LENGTH="5"
MAX_LENGTH="256"

# =============================================================================
# CONFIG (CCA)
# =============================================================================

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
echo "║       RUN (COLLECT+PKD+CCA+STATS) — MAMBA COINRUN 20K        ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Experiment:    ${EXP_NAME}"
echo "Model:         ${MODEL_CKPT}"
echo "Device:        ${DEVICE}"
echo "Started:       $(date)"
echo ""

if [ ! -f "${MODEL_CKPT}" ]; then
  echo "[ERROR] Model checkpoint not found: ${MODEL_CKPT}"
  exit 1
fi

# =============================================================================
# STEP 0: COLLECT
# =============================================================================

COLLECT_TIME=0
if [ "${SKIP_COLLECT}" = true ]; then
  echo "╭──────────────────────────────────────────────────────────────╮"
  echo "│ STEP 0: Route Collection [SKIPPED]                          │"
  echo "╰──────────────────────────────────────────────────────────────╯"
  echo ""
  if [ ! -f "${ROUTES_NPZ}" ]; then
    echo "[ERROR] Routes file not found: ${ROUTES_NPZ}"
    exit 1
  fi
else
  echo "╭──────────────────────────────────────────────────────────────╮"
  echo "│ STEP 0: Route Collection                                    │"
  echo "╰──────────────────────────────────────────────────────────────╯"
  echo ""

  COLLECT_START=$(date +%s)
  python -W ignore eval/collect_meta_routes.py \
    --model_ckpt="${MODEL_CKPT}" \
    --out_npz="${ROUTES_NPZ}" \
    --env_name="${ENV_NAME}" \
    --distribution_mode="${DISTRIBUTION_MODE}" \
    --num_tasks=${NUM_TASKS} \
    --seed_offset=${SEED_OFFSET} \
    --num_processes=${NUM_PROCESSES} \
    --arch="${ARCH}" \
    --hidden_size=${HIDDEN_SIZE} \
    --device="${DEVICE}" \
    --recurrent_type="${RECURRENT_TYPE}" \
    --mamba_d_state=${MAMBA_D_STATE} \
    --mamba_d_conv=${MAMBA_D_CONV} \
    --mamba_n_layers=${MAMBA_N_LAYERS} \
    --mamba_dt_min=${MAMBA_DT_MIN} \
    --mamba_dt_max=${MAMBA_DT_MAX} \
    --max_steps=${MAX_STEPS} \
    --adapt_episodes=${ADAPT_EPISODES} \
    --record_episodes=${RECORD_EPISODES} \
    --min_len=${MIN_LEN} \
    --require_success=${REQUIRE_SUCCESS} \
    --use_compile=${USE_COMPILE} \
    --use_amp=${USE_AMP}

  COLLECT_END=$(date +%s)
  COLLECT_TIME=$((COLLECT_END - COLLECT_START))
  echo ""
  echo "[STEP 0 COMPLETE] Route collection: ${COLLECT_TIME}s"
  echo ""
fi

if [ "${COLLECT_ONLY}" = true ]; then
  echo "[collect-only] Done: ${ROUTES_NPZ}"
  exit 0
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

STATS_START=$(date +%s)
python -W ignore analysis/trajectory_stats.py \
  --routes_npz="${ROUTES_NPZ}" \
  --out_dir="${FIGURES_DIR}"
STATS_END=$(date +%s)
STATS_TIME=$((STATS_END - STATS_START))

TOTAL_TIME=$((COLLECT_TIME + PKD_TIME + CCA_TIME + STATS_TIME))
echo ""
echo "Done. Total time: ${TOTAL_TIME}s"


