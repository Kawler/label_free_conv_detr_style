#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1
YAML=data/UA-DETRAC/detrac_det/data.yaml
FT=runs/teacher_ft_detrac/weights/best.pt

if ! timeout 300 "$PY" -c "
import warnings; warnings.filterwarnings('ignore')
import torch
from ultralytics import RTDETR
m = RTDETR('rtdetr-l.pt').model.cuda().eval()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    m(torch.rand(1,3,640,640, device='cuda'))" > /dev/null 2>&1; then
  echo "GPU-проб провален"; exit 1
fi

run() {
  local st="$1"; shift
  if [ ! -f "$S/$st" ]; then
    echo "== $st =="
    if "$@"; then touch "$S/$st"; else echo "СТАДИЯ $st УПАЛА – стоп"; exit 1; fi
  else
    echo "== $st (уже готово) =="
  fi
}

run nv5_ft "$PY" scripts/fine_tune_teacher.py --data "$YAML" --name teacher_ft_detrac \
    --epochs 5 --imgsz 640 --batch 2
run nv5_distill "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --targets aifi \
    --teacher "$FT" --data-root data/UA-DETRAC/detrac_det --imgsz 640 --epochs 2 \
    --limit 1000 --name detrac_mix05_full
run nv5_smoke "$PY" scripts/video_pilot.py --data-root data/UA-DETRAC --teacher "$FT" \
    --student-ckpt runs/detrac_mix05_full/student.pt --tag-prefix detrac --smoke
run nv5_pilot "$PY" scripts/video_pilot.py --data-root data/UA-DETRAC --teacher "$FT" \
    --student-ckpt runs/detrac_mix05_full/student.pt --tag-prefix detrac --imgsz 640 \
    --frames-limit 400 --modes teacher_ff,teacher_buf8,teacher_kv8,gdn_ff,gdn_stream
echo "ALL DONE"
