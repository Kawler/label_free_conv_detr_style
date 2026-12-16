"""сводка results/*.jsonl → markdown-таблица (для статьи и статуса)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
rows = []
if (HERE / "results/eval.jsonl").exists():
    for line in (HERE / "results/eval.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
if not rows:
    print("нет записей в results/eval.jsonl")
    raise SystemExit
seen, uniq = set(), []
for r in reversed(rows):
    if r["tag"] not in seen:
        seen.add(r["tag"])
        uniq.append(r)
uniq.sort(key=lambda r: -r.get("mAP50", -1))
print("| Модель | imgsz | mix | kernel | mAP50 | mAP50-95 | латентн., мс | VRAM, ГБ |")
print("|---|---|---|---|---|---|---|---|")
for r in uniq:
    print(f"| {r['tag']} | {r['imgsz']} | {r['mix']} | {r['kernel']} | {r['mAP50']:.4f} "
          f"| {r['mAP50-95']:.4f} | {r['latency_ms']} | {r['vram_gb']} |")
if (HERE / "results/grid_status.jsonl").exists():
    print("\nСтатусы ячеек сетки (последние):")
    last = {}
    for line in (HERE / "results/grid_status.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
            last[r["cell"]] = r
        except json.JSONDecodeError:
            continue
    for cell, r in sorted(last.items()):
        print(f"  {cell}: {r['status']} ({r['t']}) {r['note'][:80]}")
