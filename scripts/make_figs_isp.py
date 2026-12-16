"""Рисунки 1–3 для подачи в Труды ИСП РАН: русские подписи на осях,
300 dpi, под ширину колонки 14 см (в docx масштабируются до 13,9 см).

fig1_drift.png  – дрейф сопоставления (§5.4): head nMSE растёт, IoU по индексу
                  падает, множественное удержание стоит на 1,000
                  (results/assignment_drift.jsonl);
fig2_ladder.png – причинная лестница интерфейсов по голове (§5.4) с референсными
                  линиями наивной замены и интерфейса AIFI (results/eval.jsonl);
fig3_state.png  – ΔmAP50 вмешательств в состояние относительно покадрового
                  режима в пределах одного чекпоинта (§5.3, results/video.jsonl).

Запуск:  python scripts/make_figs_isp.py   (из корня проекта)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "Liberation Serif",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
})
CM = 1 / 2.54

def rows(fname):
    return [json.loads(l) for l in open(RES / fname, encoding="utf-8")]


def fig1():
    rs = rows("assignment_drift.jsonl")
    noise = [r for r in rs if r["kind"] == "noise"]
    noise.sort(key=lambda r: r["sigma"])
    labels = [f"шум\n{r['sigma']*100:g} %" for r in noise]
    extra = {r["kind"]: r for r in rs if r["kind"] != "noise"}
    labels += ["наивная\nзамена", "конвертация\nmix 0,5"]
    order = noise + [extra["naive_swap"], extra["mix05_ft"]]

    nmse = [r["head_nmse"] for r in order]
    iou = [r["per_index_iou"] for r in order]
    ret = [r["retention"] for r in order]

    x = range(len(order))
    fig, ax = plt.subplots(figsize=(14 * CM, 8.2 * CM))
    ax.plot(x, nmse, marker="o", ms=5, color="firebrick", lw=1.8,
            label="нормализованная MSE выхода головы")
    ax.plot(x, iou, marker="s", ms=5, color="tab:blue", lw=1.8,
            label="IoU по индексу (сопоставление «слот → объект»)")
    ax.plot(x, ret, marker="^", ms=5, color="tab:green", lw=1.8,
            label="множественное удержание (по венгерскому сопоставлению)")
    ax.axvspan(4.5, 6.5, color="0.85", alpha=0.5, zorder=0)
    ax.text(5.5, 0.03, "реальные конвертации", ha="center", fontsize=8, color="0.3")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("доля / нормализованная MSE")
    ax.legend(loc="lower left", framealpha=0.95)
    fig.tight_layout()
    out = FIGS / "fig1_drift.png"
    fig.savefig(out, dpi=300)
    print("saved:", out)


def fig2():
    ev = {r["tag"]: r for r in rows("eval.jsonl") if r.get("imgsz") == 640}
    cells = [
        ("случайная\nперестановка\n(плацебо)", ev["head_rand"]["mAP50"], "white"),
        ("по\nиндексу", ev["head_idxm"]["mAP50"], "0.8"),
        ("венгерское\nпо IoU", ev["head_match"]["mAP50"], "0.55"),
        ("head_raw\n(по индексу,\ntop-30 + фон)", ev["head_raw"]["mAP50"], None),
    ]
    naive = ev["naive_ft_640"]["mAP50"]
    aifi = 0.4339

    fig, ax = plt.subplots(figsize=(14 * CM, 8.6 * CM))
    xs = range(len(cells))
    for xi, (lab, v, fill) in enumerate(cells):
        hatch = None if fill else "///"
        ax.bar(xi, v, width=0.62, color=fill if fill else "0.9", hatch=hatch,
               edgecolor="0.2", lw=0.8)
        ax.text(xi, v + 0.008, f"{v:.4f}".replace(".", ","), ha="center", fontsize=9)
    ax.axhline(naive, color="tab:orange", ls="--", lw=1.4)
    ax.text(3.45, naive + 0.006, "наивная замена без обучения: 0,3891",
            ha="right", fontsize=8, color="tab:orange")
    ax.axhline(aifi, color="tab:green", ls="--", lw=1.4)
    ax.text(3.45, aifi + 0.006, "дистиллят по выходу блока (AIFI): 0,4339",
            ha="right", fontsize=8, color="tab:green")
    ax.annotate("", xy=(2, 0.235), xytext=(0, 0.235),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.0))
    ax.text(1.0, 0.243, "чистый контраст 12,3 п.п.\n(одни и те же пары, только перестановка)",
            ha="center", fontsize=8.5)
    ax.annotate("", xy=(2.32, naive), xytext=(2.32, 0.166),
                arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.0))
    ax.text(2.38, (naive + 0.166) / 2, "22,3 п.п.\nне объяснено\nвыравниванием",
            ha="left", va="center", fontsize=8.5, color="dimgray")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([c[0] for c in cells])
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("mAP50 @640")
    fig.tight_layout()
    out = FIGS / "fig2_ladder.png"
    fig.savefig(out, dpi=300)
    print("saved:", out)


def fig3():
    vd = {}
    for r in rows("video.jsonl"):
        if r.get("imgsz") == 640 and r.get("mAP50") is not None:
            vd.setdefault(r["tag"], []).append(r["mAP50"])

    def mean(tag):
        return sum(vd[tag]) / len(vd[tag])

    groups = [
        ("эталон\ng_init 4", "mot_gdn"),
        ("g20\nудержание ∞", "g20_gdn"),
        ("клипы\n½ бюджета", "g20ca_gdn"),
        ("клипы\nбюджет 1×", "g20ca2_gdn"),
        ("клипы 1×\n+ mix-still", "g20cams_gdn"),
    ]
    modes = [("поток", "stream", "firebrick"), ("zero", "zero", "tab:blue"),
             ("shuffle", "shuffle", "tab:orange"), ("noreset", "noreset", "tab:purple")]

    fig, ax = plt.subplots(figsize=(14 * CM, 8.6 * CM))
    bw = 0.19
    for gi, (gname, prefix) in enumerate(groups):
        ff = mean(f"{prefix}_ff")
        for mi, (mlabel, mkey, color) in enumerate(modes):
            tag = f"{prefix}_{mkey}"
            if tag not in vd:
                continue
            d = (mean(tag) - ff) * 100
            x = gi + (mi - 1.5) * bw
            ax.bar(x, d, width=bw * 0.92, color=color, edgecolor="0.2", lw=0.5)
            if abs(d) < 0.02:
                continue
            ax.text(x, d + (0.03 if d >= 0 else -0.04), f"{d:+.2f}".replace(".", ","),
                    ha="center", va="bottom" if d >= 0 else "top", fontsize=8)
    ax.text(0, -0.16, "все вмешательства:\n±0,01 п.п.", ha="center", va="top",
            fontsize=8, color="0.3")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(-0.1, 0.1, color="0.8", alpha=0.35, zorder=0)
    ax.text(3.5, 0.115, "коридор ±0,1 п.п.", ha="center", fontsize=8, color="0.35")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylim(-0.95, 0.35)
    ax.set_ylabel("ΔmAP50 относительно покадрового режима, п.п.")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, k, c in modes]
    ax.legend(handles, [m[0] for m in modes], loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=4, framealpha=0.95,
              columnspacing=1.2, handlelength=1.2)
    fig.tight_layout()
    out = FIGS / "fig3_state.png"
    fig.savefig(out, dpi=300)
    print("saved:", out)

if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
