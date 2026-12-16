#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=1
T=runs/teacher_ft_visdrone/weights/best.pt
FAULTS=0
run() {
  local st="$1"; shift
  if [ -f "$S/$st" ]; then echo "== $st уже готова, пропуск =="; return 0; fi
  echo "== $st =="
  if "$@"; then touch "$S/$st"; FAULTS=0
  else
    FAULTS=$((FAULTS+1)); echo "СТАДИЯ $st УПАЛА (подряд: $FAULTS)"
    [ "$FAULTS" -ge 2 ] && { echo "ДВА СБОЯ ПОДРЯД – СТОП"; exit 1; }
  fi
}
run h11_full "$PY" scripts/clip_adapt.py --name g20_ca2ep
run h11_full_still "$PY" scripts/eval_model.py --tag g20ca2 --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/g20_ca2ep/student.pt
run h11_full_vid "$PY" scripts/video_pilot.py --student-ckpt runs/g20_ca2ep/student.pt \
  --imgsz 640 --mix 0.5 --modes gdn_ff,gdn_stream,gdn_zero --tag-prefix g20ca2
run h11_ms "$PY" scripts/clip_adapt.py --name g20_ca_ms --mix-still 0.25
run h11_ms_still "$PY" scripts/eval_model.py --tag g20cams --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/g20_ca_ms/student.pt
run h11_ms_vid "$PY" scripts/video_pilot.py --student-ckpt runs/g20_ca_ms/student.pt \
  --imgsz 640 --mix 0.5 --modes gdn_ff,gdn_stream,gdn_zero --tag-prefix g20cams
echo ALL DONE
