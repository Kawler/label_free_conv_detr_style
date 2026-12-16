"""Т3.7: mAP-паритет на втором нативно-разрешённом датасете (SODA-D 1080p).

Кросс-доменный протокол: таксономии VisDrone (10 кл.) и SODA-D (6 кл.) не
совпадают, поэтому GT и предсказания сворачиваются в 2 суперкласса:
vehicle (Car/Truck/Tram <-> car/van/truck/bus/motor) и person (Pedestrian,
Cyclist <-> pedestrian/people); bicycle/tricycle/awning-tricycle и Tricycle
исключены с обеих сторон. Паритет – разность teacher vs студент, таксономия
должна быть только согласована между ними.

Инференс – letterbox(auto=False) на imgsz (1080p -> даунскейл, НЕ апскейл),
COCO AP50 (maxDets 300) per class + mean. Предсказания: tmp/soda_preds.

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/eval_soda.py
"""
from __future__ import annotations
import json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
SODA = HERE / "data" / "SODA-D" / "SSLAD-2D" / "labeled"
FT = HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"
PRED_CACHE = Path("tmp/soda_preds")
VD2SUP = {0: 0, 1: 0, 2: None, 3: 1, 4: 1, 5: 1, 6: None, 7: None, 8: 1, 9: 1}
SD2SUP = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: None}
SUP = ["person", "vehicle"]
VD2PC = {0: 1, 1: 1, 3: 2, 4: 2, 8: 2, 5: 3}
SD2PC = {1: 1, 3: 2, 4: 3}
PC = ["Pedestrian", "Car", "Truck"]
PER_CLASS = False

MODELS = [
    ("soda_teacher_640", None, 640),
    ("soda_mix05_640", "runs/ft6_mix05_full/student.pt", 640),
    ("soda_teacher_1280", None, 1280),
    ("soda_mix05_1280", "runs/ft6_mix05_full/student.pt", 1280),
]


def build_coco_gt():
    d = json.loads((SODA / "annotations" / "instance_val.json").read_text())
    m = SD2PC if PER_CLASS else SD2SUP
    names = PC if PER_CLASS else SUP
    imgs = [{"id": im["id"], "file_name": im["file_name"],
             "width": im["width"], "height": im["height"]} for im in d["images"]]
    anns = [{"id": a["id"], "image_id": a["image_id"],
             "category_id": m[a["category_id"]] + (0 if PER_CLASS else 1),
             "bbox": a["bbox"], "area": a["area"], "iscrowd": 0}
            for a in d["annotations"]
            if a["category_id"] in m and m[a["category_id"]] is not None]
    return {"images": imgs, "annotations": anns,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}


def predict(model, imgsz, gt):
    from PIL import Image
    from ultralytics.data.augment import LetterBox
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)
    preds = []
    for im in gt["images"]:
        arr = np.asarray(Image.open(SODA / "val" / im["file_name"]).convert("RGB"))[:, :, ::-1]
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
            sup = (VD2PC if PER_CLASS else VD2SUP).get(int(cl))
            if sup is None:
                continue
            x = (cx * imgsz - bw * imgsz / 2 - dx) / sc
            y = (cy * imgsz - bh * imgsz / 2 - dy) / sc
            preds.append({"image_id": im["id"],
                          "category_id": sup if PER_CLASS else sup + 1,
                          "bbox": [float(x), float(y), float(bw * imgsz / sc),
                                   float(bh * imgsz / sc)], "score": float(cf)})
    return preds


def main():
    global PER_CLASS
    PER_CLASS = "--per-class" in sys.argv
    gt = build_coco_gt()
    names = PC if PER_CLASS else SUP
    res = HERE / "results" / ("soda_pc.jsonl" if PER_CLASS else "soda.jsonl")
    done = {json.loads(l)["tag"] for l in open(res)} if res.exists() else set()
    PRED_CACHE.mkdir(parents=True, exist_ok=True)
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    print("GT: картинок", len(gt["images"]), "аннотаций", len(gt["annotations"]), flush=True)
    cd = COCO(); cd.dataset = gt; cd.createIndex()
    for tag, ckpt, imgsz in MODELS:
        tag = ("pc_" + tag if PER_CLASS else tag)
        cache = PRED_CACHE / f"preds_{tag}.json"
        if tag in done:
            print("[SKIP]", tag); continue
        if cache.exists():
            preds = json.loads(cache.read_text())
        else:
            model = RTDETR(str(FT)).model.cuda().eval()
            if ckpt:
                patch_rtdetr_aifi(model, mix_softmax=0.5, kernel="gdn")
                st = torch.load(HERE / ckpt, map_location="cuda", weights_only=False)
                model.load_state_dict(st["model"], strict=False)
            preds = predict(model, imgsz, gt)
            cache.write_text(json.dumps(preds))
            del model
            torch.cuda.empty_cache()
        rec = {"tag": tag, "imgsz": imgsz, "n_det": len(preds)}
        aps = []
        for i, nm in enumerate(names):
            ev = COCOeval(cd, cd.loadRes(preds), "bbox")
            ev.params.catIds = [i + 1]; ev.params.maxDets = [10, 100, 300]
            ev.evaluate(); ev.accumulate()
            with __import__('contextlib').redirect_stdout(__import__('io').StringIO()):
                ev.summarize()
            aps.append(round(ev.stats[1], 4))
            rec[f"AP50_{nm}"] = aps[-1]
        rec["AP50"] = round(float(np.mean(aps)), 4)
        with open(res, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("SODA", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
