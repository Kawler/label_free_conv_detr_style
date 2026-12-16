#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1
T=runs/teacher_ft_visdrone/weights/best.pt
run() {
  local st="$1"; shift
  if [ ! -f "$S/$st" ]; then
    echo "== $st =="
    if "$@"; then touch "$S/$st"; else echo "СТАДИЯ $st УПАЛА – стоп"; exit 1; fi
  else
    echo "== $st уже готова, пропуск =="
  fi
}
run h7_raw "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --interface head --imgsz 640 --epochs 2 --name head_raw
run h7_raw_eval "$PY" scripts/eval_model.py --tag head_raw --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/head_raw/student.pt
run h7_match "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --interface head --head-match --bg-w 0 --imgsz 640 --epochs 2 --name head_match
run h7_match_eval "$PY" scripts/eval_model.py --tag head_match --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/head_match/student.pt
echo ALL DONE
