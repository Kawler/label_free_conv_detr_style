#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1

"$PY" -c "import torch; torch.zeros(1).cuda()" || { echo "GPU недоступна"; exit 1; }

if [ ! -f "$S/video640" ]; then
  echo "== 640 =="
  "$PY" scripts/video_pilot.py --imgsz 640 --stability && touch "$S/video640"
fi
if [ ! -f "$S/video1280" ]; then
  echo "== 1280 =="
  "$PY" scripts/video_pilot.py --imgsz 1280 && touch "$S/video1280"
fi
echo "ALL DONE"
