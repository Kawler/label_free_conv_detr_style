"""Т1.6: статистика видео-пилота – bootstrap-ДИ95 по 7 сценам VisDrone-MOT.

Берёт из results/video.jsonl записи с per_scene (перепрогон 08.12), считает по
бутстрапу сценам (с возвращением, 10000 повторов) разницы mAP50:
gdn_stream против teacher_ff (главный тезис «без потери точности») и против
gdn_ff (эффект переноса состояния). Латентность/VRAM детерминированы – ДИ не нужны.

Запуск: python scripts/stats_video.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)
DELTA = 0.005
PAIRS = [("gdn_stream", "teacher_ff"), ("gdn_stream", "gdn_ff"),
         ("teacher_buf8", "teacher_ff"),
         ("gdn_zero", "gdn_ff"),
         ("gdn_noreset", "gdn_stream"),
         ("gdn_shuffle", "gdn_stream"),
         ("teacher_kv8", "teacher_buf8"),
         ("teacher_kv8", "teacher_ff"),
         ("teacher_kv32", "teacher_buf8"),
         ("teacher_kv32", "teacher_ff")]

def boot_ci(d):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), size=(10_000, len(d)))
    m = d[idx].mean(1)
    return float(np.mean(d)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def main():
    latest = {}
    for l in open(HERE / "results" / "video.jsonl"):
        r = json.loads(l)
        if r.get("per_scene"):
            if r.get("frames", 0) >= 2800:
                latest[f"{r['tag']}|{r.get('imgsz')}"] = r
    lines = ["# 1.6 Видео: bootstrap-ДИ95 по сценам (n=7)", ""]
    for res in ("640", "1280"):
        sub = {k: v for k, v in latest.items() if str(v.get("imgsz")) == res}
        if not sub:
            continue
        lines += [f"## {res}px", "",
                  "| сравнение | ΔmAP50 средн. | ДИ95 по сценам | TOST δ=0,5 п.п. | Уилкоксон (n=7) |",
                  "|---|---|---|---|---|"]
        for a, b in PAIRS:
            ka, kb = f"mot_{a}", f"mot_{b}"
            if not (ka in [v["tag"] for v in sub.values()] and kb in [v["tag"] for v in sub.values()]):
                continue
            sa = next(v for v in sub.values() if v["tag"] == ka)["per_scene"]
            sb = next(v for v in sub.values() if v["tag"] == kb)["per_scene"]
            scenes = sorted(set(sa) & set(sb))
            d = [sa[s] - sb[s] for s in scenes]
            mean, lo, hi = boot_ci(d)
            tost = "эквивалентны" if lo > -DELTA and hi < DELTA else "не эквивалентны"
            try:
                p = float(wilcoxon(d, zero_method="zsplit", alternative="two-sided").pvalue)
            except ValueError:
                p = 1.0
            lines.append(f"| {a} – {b} | {mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {tost} | p={p:.3f} |")
        lines.append("")
    out = HERE / "results" / "stats_video.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
