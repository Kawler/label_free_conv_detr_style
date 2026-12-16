#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1
FT=runs/teacher_ft_visdrone/weights/best.pt

if ! timeout 300 "$PY" -c "
import warnings; warnings.filterwarnings('ignore')
import torch
from ultralytics import RTDETR
m = RTDETR('$FT').model.cuda().eval()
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

run nv4_1920_teacher "$PY" scripts/eval_model.py --tag det1920_teacher --imgsz 1920 --teacher "$FT"
run nv4_1920_mix0   "$PY" scripts/eval_model.py --tag det1920_mix0 --imgsz 1920 --mix 0 --kernel gdn \
    --student-ckpt runs/r12_mix0_s1/student.pt --teacher "$FT"
run nv4_scaling     "$PY" scripts/attn_scaling_bench.py
echo "ALL DONE"
