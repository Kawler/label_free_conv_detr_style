"""Т1.6: AP / AP50 / AP75 / AP_s / AP_m / AP_l через pycocotools (методика COCO).

GT: VisDrone val (YOLO-метки -> COCO json, кэш data/VisDrone/val_coco.json).
Предсказания: инференс letterbox(auto=False) на imgsz, боксы возвращены в
координаты оригинального изображения (COCO-согласованные площади для s/m/l).
Учителя грузим из best.pt, студентов – ft-учитель + patch + student.pt.

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/eval_coco.py
"""
from __future__ import annotations
import argparse, json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
DATA = HERE / "data" / "VisDrone"
FT = HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]

MODELS = [
    ("coco_teacher_640", None, 640),
    ("coco_mix05_640", "runs/r6_mix05_s1/student.pt", 640),
    ("coco_mix0_640", "runs/r6_mix0_s1/student.pt", 640),
    ("coco_teacher_1280", None, 1280),
    ("coco_mix0_1280", "runs/r12_mix0_s1/student.pt", 1280),
]

def build_coco_gt():
    from PIL import Image
    cache = DATA / "val_coco.json"
    if cache.exists():
        return json.loads(cache.read_text())
    imgs, anns, aid = [], [], 0
    for i, ip in enumerate(sorted((DATA / "images" / "val").glob("*.jpg"))):
        W, H = Image.open(ip).size
        imgs.append({"id": i, "file_name": ip.name, "width": W, "height": H})
        lp = DATA / "labels" / "val" / f"{ip.stem}.txt"
        if lp.exists():
            for ln in lp.read_text().splitlines():
                c, cx, cy, w, h = map(float, ln.split())
                anns.append({"id": aid, "image_id": i, "category_id": int(c) + 1,
                             "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H],
                             "area": w * W * h * H, "iscrowd": 0})
                aid += 1
    coco = {"images": imgs, "annotations": anns,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]}
    cache.write_text(json.dumps(coco))
    return coco

def predict(model, imgsz, limit=None):
    """Инференс по val; список COCO-предсказаний (боксы в координатах оригинала)."""
    from PIL import Image
    from ultralytics.data.augment import LetterBox
    gt = build_coco_gt()
    cid = {i: c["id"] for i, c in enumerate(gt["categories"])}
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)
    preds = []
    for i, im in enumerate(gt["images"][:limit]):
        path = DATA / "images" / "val" / im["file_name"]
        arr = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
        out = lb({"img": arr})["img"]
        W, H = im["width"], im["height"]
        sc = imgsz / max(W, H)
        dx, dy = (imgsz - W * sc) / 2, (imgsz - H * sc) / 2
        t = torch.from_numpy(np.ascontiguousarray(out[:, :, ::-1].copy())).permute(2, 0, 1) \
            .float().div_(255.0)[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            d = model(t)[0][0].float().cpu().numpy()
        d = d[d[:, 4] > 0.001]
        for cx, cy, bw, bh, cf, cl in d:
            x = (cx * imgsz - bw * imgsz / 2 - dx) / sc
            y = (cy * imgsz - bh * imgsz / 2 - dy) / sc
            preds.append({"image_id": im["id"], "category_id": cid[int(cl)],
                          "bbox": [float(x), float(y), float(bw * imgsz / sc),
                                   float(bh * imgsz / sc)], "score": float(cf)})
    return preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="подстрока тега для одного прогона")
    ap.add_argument("--reeval", action="store_true",
                    help="по кэшу preds прогнать COCOeval с maxDets {100,300,1000} (CPU)")
    args = ap.parse_args()
    gt = build_coco_gt()
    res = HERE / "results"
    if args.reeval:
        import glob
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        cd = COCO(); cd.dataset = gt; cd.createIndex()
        with open(res / "coco_maxdets.jsonl", "w") as fo:
            for pf in sorted(glob.glob(str(res / "preds_*.json"))):
                tag = Path(pf).stem[len("preds_"):]
                preds = json.loads(Path(pf).read_text())
                for md in (100, 300, 1000):
                    ev = COCOeval(cd, cd.loadRes(preds), "bbox")
                    ev.params.maxDets = [10, 100, md]
                    ev.evaluate(); ev.accumulate(); ev.summarize()
                    rec = {"tag": tag, "maxDets": md, "AP": round(ev.stats[0], 4),
                           "AP50": round(ev.stats[1], 4), "AP_s": round(ev.stats[3], 4)}
                    fo.write(json.dumps(rec) + "\n")
                    print("MAXDETS", json.dumps(rec), flush=True)
        return
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    print("GT: картинок", len(gt["images"]), "аннотаций", len(gt["annotations"]))
    out = res / "coco.jsonl"
    done = {json.loads(l)["tag"] for l in open(out)} if out.exists() else set()
    for tag, ckpt, imgsz in MODELS:
        if args.only and args.only not in tag:
            continue
        cache = res / f"preds_{tag}.json"
        if tag in done and cache.exists():
            print("[SKIP]", tag)
            continue
        model = RTDETR(str(FT)).model.cuda().eval()
        if ckpt:
            patch_rtdetr_aifi(model, mix_softmax=0.5 if "mix05" in tag else 0.0,
                              kernel="kda" if "kda" in tag else "gdn")
            st = torch.load(HERE / ckpt, map_location="cuda", weights_only=False)
            model.load_state_dict(st["model"], strict=False)
        if cache.exists():
            preds = json.loads(cache.read_text())
        else:
            preds = predict(model, imgsz)
            cache.write_text(json.dumps(preds))
        del model
        torch.cuda.empty_cache()
        if tag in done:
            print("[PRED-CACHED]", tag, flush=True)
            continue
        coco_dt = COCO()
        coco_dt.dataset = gt
        coco_dt.createIndex()
        ev = COCOeval(coco_dt, coco_dt.loadRes(preds), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
        st = ev.stats
        rec = {"tag": tag, "imgsz": imgsz, "AP": round(st[0], 4), "AP50": round(st[1], 4),
               "AP75": round(st[2], 4), "AP_s": round(st[3], 4), "AP_m": round(st[4], 4),
               "AP_l": round(st[5], 4), "n_det": len(preds)}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("COCO", json.dumps(rec), flush=True)

if __name__ == "__main__":
    main()
