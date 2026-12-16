#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1

"$PY" -c "import torch; torch.zeros(1).cuda()" || { echo "GPU недоступна"; exit 1; }

if [ ! -f "$S/video640b" ]; then
  echo "== видео 640 (per-scene) =="
  "$PY" scripts/video_pilot.py --imgsz 640 --stability && touch "$S/video640b"
fi
if [ ! -f "$S/video1280b" ]; then
  echo "== видео 1280 (per-scene) =="
  "$PY" scripts/video_pilot.py --imgsz 1280 && touch "$S/video1280b"
fi
if [ ! -f "$S/coco" ]; then
  echo "== COCO AP_s/m/l =="
  "$PY" scripts/eval_coco.py && touch "$S/coco"
fi
echo "== статистики =="
"$PY" scripts/stats_video.py
echo "ALL DONE"
