#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=1
PY=${PY:-python3}
LOG=runs/tonight.log
STAMPS=runs/.stamps; mkdir -p "$STAMPS"

say() { echo "[tonight] $* $(date +%F_%T)" | tee -a "$LOG"; }
done_stage() { [ -f "$STAMPS/$1.done" ]; }
stamp() { touch "$STAMPS/$1.done"; say "stage $1 DONE"; }

probe() {
  $PY - <<'EOF' >> "$LOG" 2>&1
import torch, torch.nn as nn
c = nn.Conv2d(3, 64, 3, padding=1).cuda()
x = torch.randn(2, 3, 640, 640, device="cuda")
with torch.autocast("cuda", dtype=torch.float16):
    c(x).square().mean().backward()
print("probe ok")
EOF
  tail -1 "$LOG" | grep -q "probe ok"
}

fail() { say "ABORT: $1"; exit 1; }

say "pipeline START"
while pgrep -f "run_grid\.py" >/dev/null; do sleep 30; done

FT=runs/teacher_ft_visdrone/weights/best.pt

if ! done_stage ft; then
  probe || fail "GPU probe failed before fine-tune"
  if [ -f runs/teacher_ft_visdrone/weights/last.pt ]; then
    say "fine-tune RESUME"
    $PY scripts/fine_tune_teacher.py --resume >> "$LOG" 2>&1 || fail "fine-tune resume rc=$?"
  else
    say "fine-tune START (12 epochs)"
    $PY scripts/fine_tune_teacher.py --epochs 12 >> "$LOG" 2>&1 || fail "fine-tune rc=$?"
  fi
  [ -f "$FT" ] || fail "no $FT after fine-tune"
  stamp ft
fi

if ! done_stage eval_ft; then
  $PY scripts/eval_model.py --tag teacher_ft_640  --imgsz 640  --teacher "$FT" >> "$LOG" 2>&1 || fail "eval teacher 640"
  $PY scripts/eval_model.py --tag teacher_ft_1280 --imgsz 1280 --teacher "$FT" >> "$LOG" 2>&1 || fail "eval teacher 1280"
  $PY scripts/eval_model.py --tag naive_ft_640  --imgsz 640  --mix 0 --kernel gdn --teacher "$FT" >> "$LOG" 2>&1 || fail "eval naive 640"
  $PY scripts/eval_model.py --tag naive_ft_1280 --imgsz 1280 --mix 0 --kernel gdn --teacher "$FT" >> "$LOG" 2>&1 || fail "eval naive 1280"
  stamp eval_ft
fi

if ! done_stage grid_ft640; then
  probe || fail "GPU probe failed before grid ft640"
  say "grid ft640 START"
  $PY scripts/run_grid.py --grid configs/grid_ft640.yaml >> "$LOG" 2>&1
  say "grid ft640 finished (статусы: results/grid_status.jsonl)"
  stamp grid_ft640
fi

if ! done_stage grid_ft1280; then
  probe || fail "GPU probe failed before grid ft1280"
  say "grid ft1280 START"
  $PY scripts/run_grid.py --grid configs/grid_ft1280.yaml >> "$LOG" 2>&1
  say "grid ft1280 finished"
  stamp grid_ft1280
fi

say "ALL DONE"
