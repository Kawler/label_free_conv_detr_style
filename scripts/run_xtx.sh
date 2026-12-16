#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=0
FT=runs/teacher_ft_visdrone/weights/best.pt

"$PY" scripts/xtx_probe.py || { echo "ПРОБ XTX ПРОВАЛЕН – стоп"; exit 1; }

run() {
  local st="$1"; shift
  if [ ! -f "$S/$st" ]; then
    echo "== $st =="
    if "$@"; then touch "$S/$st"; else echo "СТАДИЯ $st УПАЛА – стоп"; exit 1; fi
  else
    echo "== $st (уже готово) =="
  fi
}

run xtx_kernels bash -c "\"$PY\" scripts/kernel_bench.py --out results/kernel_bench_xtx.jsonl && \
    \"$PY\" scripts/attn_scaling_bench.py --out results/attn_scaling_xtx.jsonl"

for v in 2 3 4 5 6; do
  run "xtx_ginit$v" "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --targets aifi \
      --teacher "$FT" --imgsz 640 --epochs 2 --limit 1000 --g-init "$v" --name "ginit${v}_xtx"
  run "xtx_geval$v" "$PY" scripts/eval_model.py --tag "ginit${v}_xtx" --imgsz 640 --mix 0.5 \
      --student-ckpt "runs/ginit${v}_xtx/student.pt" --teacher "$FT"
done

run xtx_video "$PY" scripts/video_pilot.py --tag-prefix xtx --imgsz 640 \
    --modes teacher_ff,teacher_buf8,teacher_kv8,gdn_ff,gdn_stream

run xtx_4k "$PY" scripts/bench_4k.py --n 20 --out results/bench_4k_xtx.jsonl
run xtx_4kflex env SDPA_MODE=flex "$PY" scripts/bench_4k.py --n 20 \
    --out results/bench_4k_xtx_flex.jsonl

run xtx_eval4k bash -c "\"$PY\" scripts/eval_4k.py --modes teacher_ff --imgsz-w 800 --imgsz-h 640 \
      --n 30 --step 18 --out results/eval_4k_smoke_xtx.jsonl && \
    \"$PY\" -c \"import json; r=json.loads(open('results/eval_4k_smoke_xtx.jsonl').read().splitlines()[0]); \
assert r['mAP50'] and r['mAP50'] >= 0.15, f'rect-нормализация сломана: {r}'\" && \
    \"$PY\" scripts/eval_4k.py --out results/eval_4k_xtx.jsonl"

echo "ALL DONE XTX"
