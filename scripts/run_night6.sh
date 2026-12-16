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

run nv6_fetch "$PY" scripts/fetch_soda4k.py --n 600
run nv6_bench "$PY" scripts/bench_4k.py --n 20
run nv6_smoke4k bash -c "\"$PY\" scripts/eval_4k.py --modes teacher_ff --imgsz-w 800 \
    --imgsz-h 640 --n 30 --step 18 --out results/eval_4k_smoke.jsonl && \
    \"$PY\" -c \"import json; r=json.loads(open('results/eval_4k_smoke.jsonl').read().splitlines()[0]); \
assert r['mAP50'] and r['mAP50'] >= 0.15, f'rect-нормализация сломана: {r}'; print('смоук rect ок:', r['mAP50'])\""
run nv6_eval4k "$PY" scripts/eval_4k.py
run nv6_maxdets "$PY" scripts/eval_coco.py --reeval
run nv6_stats "$PY" scripts/stats_video.py
echo "ALL DONE"
