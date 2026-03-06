#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

# Common analysis pipeline runner (COLLECT + PKD + CCA + STATS).
#
# This script is intentionally parameterized via environment variables so we can
# keep per-checkpoint wrappers tiny.
#
# Required env vars:
#   - ENV_NAME        (coinrun|heist|jumper|maze)
#   - MODEL_CKPT      (path to .tar checkpoint)
#   - EXP_NAME        (experiment folder name under experiments/)
#
# Optional env vars (defaults shown):
#   - DEVICE="cuda:0"
#   - DISTRIBUTION_MODE="easy"
#   - ARCH="large"
#   - HIDDEN_SIZE=256
#   - RECURRENT_TYPE="rnn"
#   - NUM_TASKS=20000
#   - NUM_PROCESSES=128
#   - MAX_STEPS=512
#   - ADAPT_EPISODES=6
#   - RECORD_EPISODES=2
#   - MIN_LEN=5
#   - REQUIRE_SUCCESS=1
#   - USE_COMPILE=0
#   - USE_AMP=1
#
# Usage:
#   ENV_NAME=... MODEL_CKPT=... EXP_NAME=... bash run_20k_rnn_analysis_common.sh
#   ... bash run_20k_rnn_analysis_common.sh --skip-collect
#   ... bash run_20k_rnn_analysis_common.sh --skip-pkd
#   ... bash run_20k_rnn_analysis_common.sh --collect-only

set -e

SKIP_COLLECT=false
SKIP_PKD=false
COLLECT_ONLY=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-collect) SKIP_COLLECT=true; shift ;;
    --skip-pkd) SKIP_PKD=true; shift ;;
    --collect-only) COLLECT_ONLY=true; shift ;;
    -h|--help)
      echo "Usage: $0 [--skip-collect] [--skip-pkd] [--collect-only]"
      echo "Required env: ENV_NAME, MODEL_CKPT, EXP_NAME"
      exit 0
      ;;
    *) echo "[ERROR] Unknown option: $1"; exit 1 ;;
  esac
done

: "${ENV_NAME:?ENV_NAME is required}"
: "${MODEL_CKPT:?MODEL_CKPT is required}"
: "${EXP_NAME:?EXP_NAME is required}"

DEVICE="${DEVICE:-cuda:0}"
DISTRIBUTION_MODE="${DISTRIBUTION_MODE:-easy}"
ARCH="${ARCH:-large}"
HIDDEN_SIZE="${HIDDEN_SIZE:-256}"
RECURRENT_TYPE="${RECURRENT_TYPE:-rnn}"

NUM_TASKS="${NUM_TASKS:-20000}"
SEED_OFFSET="${SEED_OFFSET:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-128}"
MAX_STEPS="${MAX_STEPS:-512}"
ADAPT_EPISODES="${ADAPT_EPISODES:-6}"
RECORD_EPISODES="${RECORD_EPISODES:-2}"
MIN_LEN="${MIN_LEN:-5}"
REQUIRE_SUCCESS="${REQUIRE_SUCCESS:-1}"

USE_COMPILE="${USE_COMPILE:-0}"
USE_AMP="${USE_AMP:-1}"

# PKD defaults
NUM_H0="${NUM_H0:-20}"
WARMUP_PERIODS="${WARMUP_PERIODS:-8}"
SAMPLE_PERIODS="${SAMPLE_PERIODS:-2}"
AC_MATCH_THRESH="${AC_MATCH_THRESH:-0.5}"
SEED="${SEED:-42}"
MIN_LENGTH="${MIN_LENGTH:-5}"
MAX_LENGTH="${MAX_LENGTH:-512}"

# CCA defaults (match mamba pipeline)
NUM_MODES="${NUM_MODES:-10}"
FILTER_OUTLIERS="${FILTER_OUTLIERS:-true}"
RIDGE_NORM="${RIDGE_NORM:-global}"
GRID_UNIT_ESTIMATOR="${GRID_UNIT_ESTIMATOR:-axis_mode}"
GLOBAL_SCALE_QUANTILE="${GLOBAL_SCALE_QUANTILE:-0.95}"
GLOBAL_TARGET_RADIUS="${GLOBAL_TARGET_RADIUS:-9.0}"
RIDGE_RADIUS_SCALE="${RIDGE_RADIUS_SCALE:-0.8}"
RIDGE_AGGREGATE="${RIDGE_AGGREGATE:-max}"
RIDGE_NORMALIZE_PATH="${RIDGE_NORMALIZE_PATH:-false}"

BASE_OUT_DIR="${BASE_OUT_DIR:-${KIN_ROOT}/experiments}"
EXP_DIR="${BASE_OUT_DIR}/${EXP_NAME}"
DATA_DIR="${EXP_DIR}/data"
FIGURES_DIR="${EXP_DIR}/figures"
LOGS_DIR="${EXP_DIR}/logs"
ROUTES_NPZ="${DATA_DIR}/routes.npz"
CYCLES_NPZ="${DATA_DIR}/pkd_cycles.npz"
LOG_FILE="${LOGS_DIR}/run.log"

. /root/miniconda3/etc/profile.d/conda.sh
conda activate ede
cd ${KIN_ROOT}

mkdir -p "${DATA_DIR}" "${FIGURES_DIR}" "${LOGS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[run] EXP_NAME=${EXP_NAME}"
echo "[run] ENV_NAME=${ENV_NAME}"
echo "[run] MODEL_CKPT=${MODEL_CKPT}"
echo "[run] DEVICE=${DEVICE}"
echo "[run] RECURRENT_TYPE=${RECURRENT_TYPE}"

if [ ! -f "${MODEL_CKPT}" ]; then
  echo "[ERROR] Model checkpoint not found: ${MODEL_CKPT}"
  exit 1
fi

# STEP 0: COLLECT
COLLECT_TIME=0
if [ "${SKIP_COLLECT}" = true ]; then
  echo "[step0] collect: SKIPPED"
  [ -f "${ROUTES_NPZ}" ] || { echo "[ERROR] Routes file not found: ${ROUTES_NPZ}"; exit 1; }
else
  echo "[step0] collect: START"
  COLLECT_START=$(date +%s)
  python -W ignore eval/collect_meta_routes.py \
    --model_ckpt="${MODEL_CKPT}" \
    --out_npz="${ROUTES_NPZ}" \
    --env_name="${ENV_NAME}" \
    --distribution_mode="${DISTRIBUTION_MODE}" \
    --num_tasks="${NUM_TASKS}" \
    --seed_offset="${SEED_OFFSET}" \
    --num_processes="${NUM_PROCESSES}" \
    --arch="${ARCH}" \
    --hidden_size="${HIDDEN_SIZE}" \
    --device="${DEVICE}" \
    --recurrent_type="${RECURRENT_TYPE}" \
    --max_steps="${MAX_STEPS}" \
    --adapt_episodes="${ADAPT_EPISODES}" \
    --record_episodes="${RECORD_EPISODES}" \
    --min_len="${MIN_LEN}" \
    --require_success="${REQUIRE_SUCCESS}" \
    --use_compile="${USE_COMPILE}" \
    --use_amp="${USE_AMP}"
  COLLECT_END=$(date +%s)
  COLLECT_TIME=$((COLLECT_END - COLLECT_START))
  echo "[step0] collect: DONE (${COLLECT_TIME}s)"
fi

if [ "${COLLECT_ONLY}" = true ]; then
  echo "[collect-only] Done: ${ROUTES_NPZ}"
  exit 0
fi

# STEP 1: PKD
PKD_TIME=0
if [ "${SKIP_PKD}" = true ]; then
  echo "[step1] pkd: SKIPPED"
  [ -f "${CYCLES_NPZ}" ] || { echo "[ERROR] Cycles file not found: ${CYCLES_NPZ}"; exit 1; }
else
  echo "[step1] pkd: START"
  PKD_START=$(date +%s)
  LENGTH_ARGS=""
  [ -n "${MIN_LENGTH}" ] && LENGTH_ARGS="${LENGTH_ARGS} --min_length=${MIN_LENGTH}"
  [ -n "${MAX_LENGTH}" ] && LENGTH_ARGS="${LENGTH_ARGS} --max_length=${MAX_LENGTH}"
  python -W ignore analysis/pkd_cycle_sampler.py \
    --model_ckpt="${MODEL_CKPT}" \
    --routes_npz="${ROUTES_NPZ}" \
    --out_npz="${CYCLES_NPZ}" \
    --device="${DEVICE}" \
    --num_h0="${NUM_H0}" \
    --warmup_periods="${WARMUP_PERIODS}" \
    --sample_periods="${SAMPLE_PERIODS}" \
    --ac_match_thresh="${AC_MATCH_THRESH}" \
    --seed="${SEED}" \
    --recurrent_type="${RECURRENT_TYPE}" \
    ${LENGTH_ARGS}
  PKD_END=$(date +%s)
  PKD_TIME=$((PKD_END - PKD_START))
  echo "[step1] pkd: DONE (${PKD_TIME}s)"
fi

# STEP 2: CCA
echo "[step2] cca: START"
CCA_START=$(date +%s)
CCA_ARGS="--num_modes=${NUM_MODES}"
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
echo "[step2] cca: DONE (${CCA_TIME}s)"

# STEP 3: STATS
echo "[step3] stats: START"
STATS_START=$(date +%s)
python -W ignore analysis/trajectory_stats.py \
  --routes_npz="${ROUTES_NPZ}" \
  --out_dir="${FIGURES_DIR}"
STATS_END=$(date +%s)
STATS_TIME=$((STATS_END - STATS_START))
echo "[step3] stats: DONE (${STATS_TIME}s)"

TOTAL_TIME=$((COLLECT_TIME + PKD_TIME + CCA_TIME + STATS_TIME))
echo "[done] total_time=${TOTAL_TIME}s"

