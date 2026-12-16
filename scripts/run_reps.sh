#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1

"$PY" -c "import torch; torch.zeros(1).cuda()" || { echo "GPU недоступна"; exit 1; }

if [ ! -f "$S/reps" ]; then
  "$PY" scripts/run_grid.py --grid configs/grid_reps.yaml && touch "$S/reps"
fi
echo "ALL DONE"
