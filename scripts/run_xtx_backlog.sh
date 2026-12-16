#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
S=runs/.stamps; mkdir -p "$S"
PY=${PY:-python3}
export HIP_VISIBLE_DEVICES=0
T=runs/teacher_ft_visdrone/weights/best.pt
STOCK=rtdetr-l.pt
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

run xtxb_sc250 "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --imgsz 640 --epochs 2 --limit 250 --name sc250
run xtxb_sc250_eval "$PY" scripts/eval_model.py --tag sc250 --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/sc250/student.pt
run xtxb_sc1000 "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --imgsz 640 --epochs 2 --limit 1000 --name sc1000
run xtxb_sc1000_eval "$PY" scripts/eval_model.py --tag sc1000 --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/sc1000/student.pt
run xtxb_sc4000 "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$T" \
  --imgsz 640 --epochs 2 --limit 4000 --name sc4000
run xtxb_sc4000_eval "$PY" scripts/eval_model.py --tag sc4000 --imgsz 640 --mix 0.5 \
  --teacher "$T" --student-ckpt runs/sc4000/student.pt

run xtxb_stock_teacher "$PY" scripts/eval_model.py --tag stock_teacher --imgsz 640 \
  --teacher "$STOCK"
run xtxb_stock_naive "$PY" scripts/eval_model.py --tag stock_naive --imgsz 640 \
  --mix 0.5 --teacher "$STOCK"
run xtxb_stock_aifi "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$STOCK" \
  --interface aifi --imgsz 640 --epochs 2 --name stock_aifi
run xtxb_stock_aifi_eval "$PY" scripts/eval_model.py --tag stock_aifi --imgsz 640 --mix 0.5 \
  --teacher "$STOCK" --student-ckpt runs/stock_aifi/student.pt
run xtxb_stock_idxm "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$STOCK" \
  --interface head --head-pairing index_monly --bg-w 0 --imgsz 640 --epochs 2 --name stock_idxm
run xtxb_stock_idxm_eval "$PY" scripts/eval_model.py --tag stock_idxm --imgsz 640 --mix 0.5 \
  --teacher "$STOCK" --student-ckpt runs/stock_idxm/student.pt
run xtxb_stock_rand "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$STOCK" \
  --interface head --head-pairing random --bg-w 0 --imgsz 640 --epochs 2 --name stock_rand
run xtxb_stock_rand_eval "$PY" scripts/eval_model.py --tag stock_rand --imgsz 640 --mix 0.5 \
  --teacher "$STOCK" --student-ckpt runs/stock_rand/student.pt
run xtxb_stock_match "$PY" scripts/distill_aifi.py --mix 0.5 --kernel gdn --teacher "$STOCK" \
  --interface head --head-pairing hungarian --bg-w 0 --imgsz 640 --epochs 2 --name stock_match
run xtxb_stock_match_eval "$PY" scripts/eval_model.py --tag stock_match --imgsz 640 --mix 0.5 \
  --teacher "$STOCK" --student-ckpt runs/stock_match/student.pt

run xtxb_sodapc "$PY" scripts/eval_soda.py --per-class

echo ALL DONE
