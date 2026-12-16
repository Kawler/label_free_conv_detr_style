"""mAP на 4K-класс входе (апскейл VisDrone val 1080p -> 3584x2144).

Стоимость на нативных 4K мерится bench_4k.py; здесь – ТОЧНОСТЬ на входе 4K-класса
там, где есть разметка: детекторы видят объекты в ~3.3x больше пикселей, mAP
мелких объектов должна расти. Проверяем паритет учитель vs студент-mix05 при
одном и том же 4K-входе + латентность/VRAM каждого. OOM пишется в запись как
OOM>16GB (glory честного отчёта).

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/eval_4k.py
"""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(HERE / "scripts"))

DET = HERE / "data" / "VisDrone" / "images" / "val"
ANN = HERE / "data" / "VisDrone" / "annotations"

def rect_preprocess(path, wh):
    from ultralytics.data.augment import LetterBox
    im = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
    w, h = wh
    lb = LetterBox(new_shape=(h, w), auto=False)({"img": im})["img"]
    t = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].copy())).permute(2, 0, 1).float().div_(255.0)
    return t[None].cuda()

def rect_gt(boxes, src_wh, wh):
    """GT xyxy пиксели оригинала -> letterbox-пространство (w,h)."""
    W, H = src_wh
    w, h = wh
    s = min(w / W, h / H)
    dx, dy = (w - W * s) / 2, (h - H * s) / 2
    if not len(boxes):
        return np.zeros((0, 5), dtype=np.float32)
    return np.stack([boxes[:, 0], boxes[:, 1] * s + dx, boxes[:, 2] * s + dy,
                     boxes[:, 3] * s + dx, boxes[:, 4] * s + dy], 1).astype(np.float32)

def load_val_gt():
    """VisDrone-DET val GT из val_coco.json: stem -> (родской wh, [cls,x1,y1,x2,y2] пиксели)."""
    coco = json.load(open(HERE / "data" / "VisDrone" / "val_coco.json"))
    imgs = {i["file_name"]: (i["width"], i["height"]) for i in coco["images"]}
    im2ann = {}
    for a in coco["annotations"]:
        im2ann.setdefault(a["image_id"], []).append(a)
    out = {}
    for i in coco["images"]:
        stem = Path(i["file_name"]).stem
        bs = [[a["category_id"] - 1, a["bbox"][0], a["bbox"][1],
               a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in im2ann.get(i["id"], [])]
        out[stem] = ((i["width"], i["height"]),
                     np.array(bs, dtype=np.float32) if bs else np.zeros((0, 5), np.float32))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="кадров val (val целиком – 548)")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--imgsz-w", type=int, default=3584)
    ap.add_argument("--imgsz-h", type=int, default=2144)
    ap.add_argument("--teacher", default=str(HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"))
    ap.add_argument("--student-ckpt", default=str(HERE / "runs" / "ft6_mix05_full" / "student.pt"))
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--modes", default="teacher_ff,gdn_ff")
    ap.add_argument("--out", default=str(HERE / "results" / "eval_4k.jsonl"))
    args = ap.parse_args()

    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    from video_pilot import ap50

    files = sorted(DET.glob("*.jpg"))[::args.step][:args.n]
    gt_all = load_val_gt()
    wh = (args.imgsz_w, args.imgsz_h)
    print(f"кадров: {len(files)}, вход {wh}, токенов AIFI: {(wh[0]//32)*(wh[1]//32)}")

    teacher = RTDETR(args.teacher).model.cuda().eval()
    student = RTDETR(args.teacher).model.cuda().eval()
    patch_rtdetr_aifi(student, mix_softmax=args.mix, kernel="gdn")
    st = torch.load(args.student_ckpt, map_location="cuda", weights_only=False)
    student.load_state_dict(st["model"], strict=False)

    out = []
    for mode in args.modes.split(","):
        model = student if mode.startswith("gdn") else teacher
        rec = {"mode": mode, "imgsz": list(wh), "n": len(files)}
        try:
            preds, gts, lat, n = {}, {}, 0.0, 0
            torch.cuda.reset_peak_memory_stats()
            for f in files:
                img = rect_preprocess(f, wh)
                t0 = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    d = model(img)[0][0].float().cpu().numpy()
                torch.cuda.synchronize(); lat += time.time() - t0; n += 1
                cx, cy = d[:, 0] * wh[0], d[:, 1] * wh[1]
                bw, bh = d[:, 2] * wh[0], d[:, 3] * wh[1]
                det = np.stack([d[:, 5], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, d[:, 4]], 1)
                preds[f.stem] = det[det[:, 5] > 0.001].astype(np.float32)
                src_wh, gt_boxes = gt_all.get(f.stem, ((1920, 1080), np.zeros((0, 5), np.float32)))
                gts[f.stem] = rect_gt(gt_boxes, src_wh, wh)
            rec["mAP50"] = round(ap50(preds, gts), 4)
            rec["latency_ms"] = round(lat / n * 1000, 1)
            rec["vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except torch.cuda.OutOfMemoryError:
            rec["mAP50"] = rec["latency_ms"] = rec["vram_gb"] = None
            rec["note"] = "OOM>16GB"
            torch.cuda.empty_cache()
        out.append(rec)
        print("E4K", json.dumps(rec), flush=True)

    p = Path(args.out)
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
