#!/bin/bash

# Configurable kinematics root (override via env)
KIN_ROOT="${KIN_ROOT:-/root/kinematics-refactor/kinematics}"

# =============================================================================
# Meta-RL Behavior-Neural Alignment Analysis Pipeline (Mamba model, 10k collection)
#
# This script runs the full analysis pipeline for Mamba-based meta-RL models.
#
# Runs:
#   Step 0: Route Collection (optional, if routes don't exist)
#   Step 1: PKD Cycle Sampling
#   Step 2: CCA Alignment Analysis
#   Step 3: Trajectory Statistics
#
# Usage:
#   ./run_analysis_10k_mamba_maze.sh                    # Run full pipeline
#   ./run_analysis_10k_mamba_maze.sh --skip-collect     # Skip collection, use existing routes
#   ./run_analysis_10k_mamba_maze.sh --skip-pkd         # Skip PKD, use existing cycles
#   ./run_analysis_10k_mamba_maze.sh --collect-only     # Only run collection
# =============================================================================

set -e  # Exit on error

# =============================================================================
# COMMAND-LINE ARGUMENTS
# =============================================================================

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
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-collect  Skip route collection, use existing routes.npz"
            echo "  --skip-pkd      Skip PKD Cycle Sampling, use existing pkd_cycles.npz"
            echo "  --collect-only  Only run collection, skip analysis"
            echo "  -h, --help      Show this help message"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1"
            exit 1
            ;;
    esac
done

# =============================================================================
# CONFIGURATION - MODIFY THESE
# =============================================================================

# Model checkpoint (Mamba model)
MODEL_CKPT="/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_41943040.tar"

# Output experiment name
EXP_NAME="run_10k_mamba_maze_analysis"

# Base output directory
BASE_OUT_DIR="${KIN_ROOT}/experiments"

# Device
DEVICE="cuda:1"

# Environment config
ENV_NAME="maze"
DISTRIBUTION_MODE="easy"

# =============================================================================
# MODEL ARCHITECTURE CONFIG (must match training)
# =============================================================================

ARCH="large"
HIDDEN_SIZE=256
RECURRENT_TYPE="mamba"

# Mamba hyperparameters (must match training config)
MAMBA_D_STATE=4
MAMBA_D_CONV=4
MAMBA_N_LAYERS=1
MAMBA_DT_MIN="1e-3"
MAMBA_DT_MAX="1e-1"

# =============================================================================
# COLLECTION PARAMETERS
# =============================================================================

NUM_TASKS=10000          # Target number of successful trajectories
SEED_OFFSET=0
NUM_PROCESSES=128
MAX_STEPS=512
ADAPT_EPISODES=4
RECORD_EPISODES=2
MIN_LEN=5
REQUIRE_SUCCESS=1

# =============================================================================
# PKD CYCLE SAMPLER PARAMETERS
# =============================================================================

NUM_H0=20               # Number of random h0 to sample per route
WARMUP_PERIODS=6        # Periods to warmup (may need more for Mamba to reach limit cycle)
SAMPLE_PERIODS=2        # Periods to check convergence
AC_MATCH_THRESH=0.8     # Action consistency threshold (0.8 = 80% match)
SEED=42                 # Random seed

# Length filtering
MIN_LENGTH="5"          # Minimum sequence length
MAX_LENGTH="256"        # Maximum sequence length
PCA_DIM_X=50            # PCA dims for Neural state (X)
PCA_DIM_Y=50            # PCA dims for Behavior Ridge (Y)

# =============================================================================
# CCA PARAMETERS
# =============================================================================

NUM_MODES=10            # Number of CCA modes to visualize
FILTER_OUTLIERS="true"  # Filter outliers in alignment plot
TEST_FRAC="0.2"         # Held-out fraction for reporting test correlations

# Ridge defaults
RIDGE_NORM="global"
GRID_UNIT_ESTIMATOR="axis_mode"
GLOBAL_SCALE_QUANTILE="0.95"
GLOBAL_TARGET_RADIUS="9.0"
RIDGE_RADIUS_SCALE="0.8"
RIDGE_AGGREGATE="max"
RIDGE_NORMALIZE_PATH="false"

# PERF FLAGS
USE_COMPILE=0   # Disabled to prevent Mamba compilation hangs
USE_AMP=1

# =============================================================================
# DERIVED PATHS
# =============================================================================

EXP_DIR="${BASE_OUT_DIR}/${EXP_NAME}"
DATA_DIR="${EXP_DIR}/data"
FIGURES_DIR="${EXP_DIR}/figures"
LOGS_DIR="${EXP_DIR}/logs"

ROUTES_NPZ="${DATA_DIR}/routes.npz"
CYCLES_NPZ="${DATA_DIR}/pkd_cycles.npz"
LOG_FILE="${LOGS_DIR}/analysis.log"

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

. /root/miniconda3/etc/profile.d/conda.sh
conda activate ede
cd ${KIN_ROOT}

mkdir -p "${DATA_DIR}" "${FIGURES_DIR}" "${LOGS_DIR}"

# Log to both console and file
exec > >(tee -a "${LOG_FILE}") 2>&1

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║      META-RL ALIGNMENT ANALYSIS PIPELINE (MAMBA)             ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Experiment:    ${EXP_NAME}"
echo "Model:         ${MODEL_CKPT}"
echo "Device:        ${DEVICE}"
echo "Started:       $(date)"
echo ""
echo "Model config:"
echo "  Arch:           ${ARCH}"
echo "  Hidden size:    ${HIDDEN_SIZE}"
echo "  Recurrent type: ${RECURRENT_TYPE}"
echo "  Mamba d_state:  ${MAMBA_D_STATE}"
echo "  Mamba d_conv:   ${MAMBA_D_CONV}"
echo "  Mamba n_layers: ${MAMBA_N_LAYERS}"
echo ""
echo "Output: ${EXP_DIR}/"
echo "  ├── data/     - routes and cycles"
echo "  ├── figures/  - CCA plots"
echo "  └── logs/     - pipeline log"
echo ""

# Verify model checkpoint exists
if [ ! -f "${MODEL_CKPT}" ]; then
    echo "[ERROR] Model checkpoint not found: ${MODEL_CKPT}"
    exit 1
fi

# =============================================================================
# STEP 0: Route Collection (optional)
# =============================================================================

COLLECT_TIME=0

if [ "${SKIP_COLLECT}" = true ]; then
    echo "╭──────────────────────────────────────────────────────────────╮"
    echo "│ STEP 0: Route Collection [SKIPPED]                          │"
    echo "╰──────────────────────────────────────────────────────────────╯"
    echo ""
    
    if [ ! -f "${ROUTES_NPZ}" ]; then
        echo "[ERROR] Routes file not found: ${ROUTES_NPZ}"
        echo "Run without --skip-collect first."
        exit 1
    fi
    echo "[INFO] Using existing: ${ROUTES_NPZ}"
    echo ""
else
    echo "╭──────────────────────────────────────────────────────────────╮"
    echo "│ STEP 0: Route Collection                                    │"
    echo "╰──────────────────────────────────────────────────────────────╯"
    echo ""
    echo "Parameters:"
    echo "  ├── num_tasks:       ${NUM_TASKS}"
    echo "  ├── num_processes:   ${NUM_PROCESSES}"
    echo "  ├── max_steps:       ${MAX_STEPS}"
    echo "  ├── adapt_episodes:  ${ADAPT_EPISODES}"
    echo "  └── record_episodes: ${RECORD_EPISODES}"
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

# Exit early if collect-only mode
if [ "${COLLECT_ONLY}" = true ]; then
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║               COLLECTION COMPLETE (--collect-only)           ║"
    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
    echo "Routes saved to: ${ROUTES_NPZ}"
    echo ""
    exit 0
fi

# Show routes info
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Routes Info:"
python -W ignore -c "
import numpy as np
data = np.load('${ROUTES_NPZ}', allow_pickle=True)
seeds = data['routes_seed']
ep_lens = data['routes_ep_len']
success = data['routes_success'] if 'routes_success' in data.files else None
meta = data['meta'].item() if 'meta' in data.files else {}
print(f'  Trajectories: {len(seeds)}')
print(f'  Unique seeds: {len(np.unique(seeds))}')
print(f'  Ep lengths:   min={ep_lens.min()}, max={ep_lens.max()}, mean={ep_lens.mean():.1f}')
if success is not None:
    print(f'  Success rate: {100.0*success.mean():.1f}%')
if meta:
    print(f'  Recurrent type: {meta.get(\"recurrent_type\", \"unknown\")}')
    print(f'  Recurrent state size: {meta.get(\"recurrent_state_size\", \"unknown\")}')
"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# =============================================================================
# STEP 1: PKD Cycle Sampling
# =============================================================================

PKD_TIME=0

if [ "${SKIP_PKD}" = true ]; then
    echo "╭──────────────────────────────────────────────────────────────╮"
    echo "│ STEP 1: PKD Cycle Sampling [SKIPPED]                         │"
    echo "╰──────────────────────────────────────────────────────────────╯"
    echo ""

    if [ ! -f "${CYCLES_NPZ}" ]; then
        echo "[ERROR] Cycles file not found: ${CYCLES_NPZ}"
        echo "Run without --skip-pkd first."
        exit 1
    fi
    echo "[INFO] Using existing: ${CYCLES_NPZ}"
    echo ""
else
    echo "╭──────────────────────────────────────────────────────────────╮"
    echo "│ STEP 1: PKD Cycle Sampling                                   │"
    echo "╰──────────────────────────────────────────────────────────────╯"
    echo ""
    echo "Parameters:"
    echo "  ├── num_h0:          ${NUM_H0}"
    echo "  ├── warmup_periods:  ${WARMUP_PERIODS}"
    echo "  ├── sample_periods:  ${SAMPLE_PERIODS}"
    echo "  ├── ac_match_thresh: ${AC_MATCH_THRESH}"
    echo "  ├── min_length:      ${MIN_LENGTH:-none}"
    echo "  └── max_length:      ${MAX_LENGTH:-none}"
    echo ""

    PKD_START=$(date +%s)

    # Build length filter arguments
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
# STEP 2: CCA Alignment Analysis
# =============================================================================

echo "╭──────────────────────────────────────────────────────────────╮"
echo "│ STEP 2: CCA Alignment Analysis                               │"
echo "╰──────────────────────────────────────────────────────────────╯"
echo ""
echo "Parameters:"
echo "  ├── num_modes:       ${NUM_MODES}"
echo "  └── filter_outliers: ${FILTER_OUTLIERS}"
echo "  ├── ridge_norm:      ${RIDGE_NORM}"
echo "  ├── grid_unit:       ${GRID_UNIT_ESTIMATOR}"
echo "  ├── global_scale_q:  ${GLOBAL_SCALE_QUANTILE}"
echo "  ├── target_radius:   ${GLOBAL_TARGET_RADIUS}"
echo "  └── ridge_radius:    ${RIDGE_RADIUS_SCALE}"
echo ""

CCA_START=$(date +%s)

# Build CCA arguments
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
# STEP 3: Trajectory Statistics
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

# =============================================================================
# SUMMARY
# =============================================================================

TOTAL_TIME=$((COLLECT_TIME + PKD_TIME + CCA_TIME + STATS_TIME))

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                    ANALYSIS COMPLETE                         ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Experiment: ${EXP_NAME}"
echo "Finished:   $(date)"
echo ""
echo "Timing:"
if [ "${SKIP_COLLECT}" = true ]; then
    echo "  Collection:    skipped"
else
    echo "  Collection:    ${COLLECT_TIME}s"
fi
if [ "${SKIP_PKD}" = true ]; then
    echo "  PKD Sampling:  skipped"
else
    echo "  PKD Sampling:  ${PKD_TIME}s"
fi
echo "  CCA Analysis:  ${CCA_TIME}s"
echo "  Statistics:    ${STATS_TIME}s"
echo "  Total:         ${TOTAL_TIME}s"
echo ""
echo "Output: ${EXP_DIR}/"
echo "  data/"
echo "    ├── routes.npz"
echo "    └── pkd_cycles.npz"
echo "  figures/"
echo "    ├── cca_lollipop.png"
echo "    ├── fig5_by_length.png"
echo "    ├── fig5_by_displacement.png"
echo "    ├── fig5_by_angle.png"
echo "    ├── alignment_3d.html"
echo "    ├── all_paths_overlay.png"
echo "    ├── cca_results.npz"
echo "    ├── length_distribution.png"
echo "    ├── xy_trajectories.png"
echo "    ├── seed_coverage.png"
echo "    └── action_distribution.png"
echo "  logs/"
echo "    └── analysis.log"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

