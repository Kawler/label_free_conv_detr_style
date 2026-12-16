"""Assignment-drift: механизм провала head-output matching (paper §6(i)).

Гипотеза: matching по выходу хеда ill-conditioned, потому что малое возмущение
признаков AIFI сдвигает назначение query->объект (перестановка строк 300 слотов),
а не меняет множество детекций. Метод: лестница гауссова шума на выходе AIFI
(относительная сигма к std выхода) + реальные конверсии (naive swap, mix05 ft).
Метрики на кадр: nMSE выхода хеда; per-query-index IoU (сопоставление по индексу
слота, conf>0.3 в обоих); top-1 class flip rate; set-level retention (доля чистых
детекций conf>0.5, у которых есть близнец IoU>0.5 в возмущённом прогоне, без
привязки к индексу). Если per-index IoU падает, а retention стоит ~1 – drift
чистая перестановка: хед-лосс наказывает её как ошибку, AIFI-лосс нет.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))

def iou_cxcywh(a, b):
    """a,b: [n,4] cxcywh нормализ. попарно (одинаковая длина)."""
    inter = (torch.minimum(a[:, 0] + a[:, 2] / 2, b[:, 0] + b[:, 2] / 2)
             - torch.maximum(a[:, 0] - a[:, 2] / 2, b[:, 0] - b[:, 2] / 2)).clamp(min=0) * \
            (torch.minimum(a[:, 1] + a[:, 3] / 2, b[:, 1] + b[:, 3] / 2)
             - torch.maximum(a[:, 1] - a[:, 3] / 2, b[:, 1] - b[:, 3] / 2)).clamp(min=0)
    ua = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return inter / (ua + 1e-9)

def set_retention(tc, ts, thr=0.5, iou_thr=0.5):
    """Доля детекций чистого прогона (conf>thr), имеющих близнца IoU>iou_thr
    в возмущённом (любой слот)."""
    dc = tc[tc[:, 4] > thr]
    ds = ts[ts[:, 4] > 0.3]
    if len(dc) == 0:
        return None
    m = iou_cxcywh(dc[:, :4].unsqueeze(1).expand(-1, len(ds), -1).reshape(-1, 4),
                   ds[:, :4].unsqueeze(0).expand(len(dc), -1, -1).reshape(-1, 4))
    return (m.view(len(dc), len(ds)).max(1).values > iou_thr).float().mean().item()

def metrics(tc, ts):
    """tc/ts: [300,6] одного кадра. Возвращает метрики drift-пары."""
    out = {}
    d = (ts - tc).abs()
    out["head_nmse"] = ((ts - tc) ** 2).sum().item() / ((tc ** 2).sum().item() + 1e-9)
    m = (tc[:, 4] > 0.3) & (ts[:, 4] > 0.3)
    n = m.sum().item()
    out["n_pair"] = n
    if n:
        out["per_index_iou"] = iou_cxcywh(tc[m, :4], ts[m, :4]).mean().item()
        out["class_flip"] = (tc[m, 5] != ts[m, 5]).float().mean().item()
    r = set_retention(tc, ts)
    if r is not None:
        out["retention"] = r
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="runs/teacher_ft_visdrone/weights/best.pt")
    ap.add_argument("--student", default="runs/ft6_mix05_full/student.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sigmas", default="0.005,0.01,0.02,0.05,0.1")
    ap.add_argument("--out", default=str(HERE / "results" / "assignment_drift.jsonl"))
    args = ap.parse_args()

    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    from distill_aifi import find_aifi

    dev = "cuda"
    images = sorted((HERE / "data/VisDrone/images/val").glob("*.jpg"))[: args.n]

    def run(m, xs, noise=0.0):
        store = {}

        def hook(mod, inp, out):
            if noise > 0 and isinstance(out, torch.Tensor):
                std = out.float().std()
                out = out + torch.randn_like(out) * (noise * std)
                store["aifi"] = out
            return out

        h = find_aifi(m).register_forward_hook(hook)
        outs = []
        with torch.no_grad():
            for x in xs:
                o = m(x)
                o = o[0] if isinstance(o, tuple) else o
                outs.append(o[0].float().cpu())
        h.remove()
        return torch.stack(outs)

    def load(ckpt=None, mix=None):
        m = RTDETR(args.teacher).model
        if mix is not None:
            patch_rtdetr_aifi(m, mix_softmax=mix, kernel="gdn")
        if ckpt:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(st["model"], strict=False)
        return m.eval().to(dev)

    xs = []
    from PIL import Image
    import numpy as np
    for p in images:
        im = Image.open(p).convert("RGB").resize((args.imgsz, args.imgsz))
        xs.append(torch.tensor(np.ascontiguousarray(im)).permute(2, 0, 1)
                  .float().div(255).unsqueeze(0).to(dev))

    teacher = load()
    clean = run(teacher, xs)

    variants = [("noise", s, None, None) for s in map(float, args.sigmas.split(","))]
    variants += [("naive_swap", 0.0, None, 0.5), ("mix05_ft", 0.0, args.student, 0.5)]

    fout = open(args.out, "a")
    for kind, sig, ckpt, mix in variants:
        m = teacher if kind == "noise" else load(ckpt, mix)
        pert = run(m, xs, noise=sig) if kind == "noise" else run(m, xs)
        agg = {}
        for i in range(len(xs)):
            for k, v in metrics(clean[i], pert[i]).items():
                agg.setdefault(k, []).append(v)
        row = {"kind": kind, "sigma": sig, "imgsz": args.imgsz, "n_img": len(xs)}
        for k, v in agg.items():
            v = [x for x in v if x is not None]
            row[k] = sum(v) / len(v)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print("DRIFT", json.dumps(row), flush=True)
        if kind != "noise":
            del m
    fout.close()

if __name__ == "__main__":
    main()
