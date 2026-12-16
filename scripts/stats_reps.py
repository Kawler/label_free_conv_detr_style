"""Т1.6: статистика повторных прогонов (n>=3) из results/eval.jsonl.

Для каждой ячейки r6_*/r12_* по сидам: среднее, std, bootstrap-ДИ95 среднего
(бутстрап по сидам с возвращением, 10000 повторов, перцентили); дельта против
учителя/нейивного свопa; Уилкоксон по парам вариантов, спаренных по сиду
(при n=3 минимальный p=0.25 – указываем честно). Вывод – results/stats_reps.md.

Запуск: python scripts/stats_reps.py
"""
from __future__ import annotations
import json, re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)
N_BOOT = 10_000

def boot_ci(vals, n_boot=N_BOOT):
    v = np.asarray(vals, float)
    if len(v) == 1:
        return v[0], v[0]
    idx = RNG.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def main():
    rows = [json.loads(l) for l in open(HERE / "results" / "eval.jsonl")]
    by_tag = {}
    for r in rows:
        by_tag[r.get("tag", "")] = r
    groups = defaultdict(lambda: defaultdict(dict))
    for tag, r in by_tag.items():
        m = re.fullmatch(r"r(6|12)_(.+)_s(\d+)", tag)
        if m and r.get("mAP50") is not None:
            groups[("640" if m.group(1) == "6" else "1280")][m.group(2)][int(m.group(3))] = r["mAP50"]
    ref = {"640": {"teacher": by_tag.get("teacher_ft_640", {}).get("mAP50"),
                  "naive": by_tag.get("naive_ft_640", {}).get("mAP50")},
           "1280": {"teacher": by_tag.get("teacher_ft_1280", {}).get("mAP50"),
                    "naive": by_tag.get("naive_ft_1280", {}).get("mAP50")}}

    lines = ["# 1.6 Статистика повторных прогонов (n по сидам)", ""]
    for res in ("640", "1280"):
        g = groups.get(res)
        if not g:
            continue
        t, nv = ref[res]["teacher"], ref[res]["naive"]
        lines += [f"## {res}px (учитель {t}, нейивный своп {nv})", "",
                  "| вариант | n | mAP50 средн. | std | ДИ95 (bootstrap) | Δ учитель | Δ нейив. |",
                  "|---|---|---|---|---|---|---|"]
        for v in sorted(g):
            vals = [g[v][s] for s in sorted(g[v])]
            lo, hi = boot_ci(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            dt = f"{mean - t:+.4f}" if t else ""
            dn = f"{mean - nv:+.4f}" if nv else ""
            lines.append(f"| {v} | {len(vals)} | {mean:.4f} | {sd:.4f} | [{lo:.4f}, {hi:.4f}] | {dt} | {dn} |")
        lines += ["", "Парные сравнения (Уилкоксон, спарено по сиду; n=3 – мин. p=0,25):", ""]
        for a, b in (("mix05", "mix0"), ("mix075", "mix0"), ("kda", "mix0")):
            if a in g and b in g:
                seeds = sorted(set(g[a]) & set(g[b]))
                if len(seeds) >= 3:
                    x = np.array([g[a][s] for s in seeds]); y = np.array([g[b][s] for s in seeds])
                    st = wilcoxon(x, y, alternative="two-sided", zero_method="zsplit")
                    lines.append(f"- {a} vs {b}: медиана Δ {np.median(x - y):+.4f}, p={st.pvalue:.3f} (n={len(seeds)})")
        lines.append("")
    out = HERE / "results" / "stats_reps.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
