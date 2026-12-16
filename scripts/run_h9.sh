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
run h9_g20 "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --g-init 20 --imgsz 640 --epochs 2 --name g20
run h9_g20_eval "$PY" scripts/eval_model.py --tag g20 --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/g20/student.pt
run h9_g20_vid "$PY" scripts/video_pilot.py --g-init 20 \
  --student-ckpt runs/g20/student.pt --imgsz 640 --mix 0.5 \
  --modes gdn_ff,gdn_stream,gdn_zero,gdn_shuffle,gdn_noreset --tag-prefix g20
echo ALL DONE
