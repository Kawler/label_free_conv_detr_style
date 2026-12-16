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
run h8_rand "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --interface head --head-pairing random --bg-w 0 --imgsz 640 --epochs 2 --name head_rand
run h8_rand_eval "$PY" scripts/eval_model.py --tag head_rand --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/head_rand/student.pt
run h8_idxm "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --interface head --head-pairing index_monly --bg-w 0 --imgsz 640 --epochs 2 --name head_idxm
run h8_idxm_eval "$PY" scripts/eval_model.py --tag head_idxm --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/head_idxm/student.pt
echo ALL DONE
