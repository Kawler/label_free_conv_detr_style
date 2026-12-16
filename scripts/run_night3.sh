#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1

if ! timeout 300 "$PY" -c "
import warnings; warnings.filterwarnings('ignore')
import torch
from ultralytics import RTDETR
m = RTDETR('runs/teacher_ft_visdrone/weights/best.pt').model.cuda().eval()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    m(torch.rand(1,3,640,640, device='cuda'))
print('probe ok')" > /dev/null 2>&1; then
  echo "GPU-проб провален (клин/висок драйвера) – перезагрузка обязательна"; exit 1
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

run nv3_gate    "$PY" scripts/gate_audit.py
run nv3_kbench  "$PY" scripts/kernel_bench.py
run nv3_interv  "$PY" scripts/video_pilot.py --imgsz 640 --modes gdn_zero,gdn_noreset,gdn_shuffle
run nv3_kvsweep640  "$PY" scripts/video_pilot.py --imgsz 640 --scenes 1 --frames-limit 120 \
    --modes teacher_kv1,teacher_kv2,teacher_kv4,teacher_kv8,teacher_kv16,teacher_kv32,teacher_kv64,teacher_kv128,teacher_kv256
run nv3_kvsweep1280 "$PY" scripts/video_pilot.py --imgsz 1280 --scenes 1 --frames-limit 120 \
    --modes teacher_kv1,teacher_kv2,teacher_kv4,teacher_kv8,teacher_kv16,teacher_kv32,teacher_kv64
run nv3_kvfull1280  "$PY" scripts/video_pilot.py --imgsz 1280 --modes teacher_kv8,teacher_kv16
run nv3_kvfull640   "$PY" scripts/video_pilot.py --imgsz 640 --modes teacher_kv32
run nv3_longhor     "$PY" scripts/video_pilot.py --imgsz 640 --long-horizon
run nv3_cachepreds  "$PY" scripts/eval_coco.py
run nv3_maxdets     "$PY" scripts/eval_coco.py --reeval
echo "== статистика =="
"$PY" scripts/stats_video.py
echo "ALL DONE"
