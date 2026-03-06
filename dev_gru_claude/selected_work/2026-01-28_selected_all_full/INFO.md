# Selected work folder: 2026-01-28_selected_all_full

## Paths
- selected_dir: `/root/backup/kinematics/dev_gru_claude/selected`
- limit_cycle_runs: `/root/backup/kinematics/dev_gru_claude/limit_cycle_runs`
- work_dir: `/root/backup/kinematics/dev_gru_claude/selected_work/2026-01-28_selected_all_full`

## Naming conventions parsed
- Regex: `^(env_raw|env|phase)_(env)-(gru|rnn|mamba)-seed(\d+)(_green)?\\.png$`

## Phase tick-label removal
- Method: detect axis spines (black rectangle) in PNG, crop to that rectangle.
- Params: dark_thresh=60, min_spine_frac=0.550, pad_px=0

## Montages
- Tile sizes: env_tile_px=96, phase_tile_px=256, max_cols=6
- `_montage/<arch>/<env>/`: `montage_env.png`, `montage_phase.png`, `montage_phase_green.png`, `montage_pair.png`

## Panels (requested 2x3)
- Seeds per (arch, env): 3
- Output: `_panel/<arch>/<env>/panel_2xN.png`
- Legend image: `/root/backup/kinematics/dev_gru_claude/limit_cycle_runs/gru/coinrun/2026-01-28_152554_step/legend.png`
- Phase styling: axis arrowheads, only ONE minimal tick label per axis + centered `0,0` (all inside the plot).
- Font: Calibri requested; will fallback if missing.

## Manifest
- `manifest.csv` includes original PNG, parsed arch/env/seed, output PNG, and latest run `trace_*.npz` / `metrics.json` (if found).

## Folder-vs-filename env mismatches (handled by parsing filename)
- `/root/backup/kinematics/dev_gru_claude/selected/mamba/coinrun/env_heist-mamba-seed1.png` (folder `coinrun` != parsed env `heist`)
- `/root/backup/kinematics/dev_gru_claude/selected/mamba/coinrun/phase_heist-mamba-seed1.png` (folder `coinrun` != parsed env `heist`)
- `/root/backup/kinematics/dev_gru_claude/selected/rnn/jumper/phase_maze-rnn-seed16_green.png` (folder `jumper` != parsed env `maze`)

## How to re-run

conda run -n ede python prepare_selected_panels.py \
  --selected_dir selected \
  --limit_cycle_runs limit_cycle_runs \
  --work_root selected_work
```
