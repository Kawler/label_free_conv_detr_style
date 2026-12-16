"""стоимость full-модели RT-DETR на настоящих 4K-кадрах видеонаблюдения.

Камеры NVR снимают 4K; здесь меряем латентность и пик VRAM пяти режимов на
кадрах 3602x2126 (SODA-D unlabeled, без разметки – только стоимость, не mAP):
  teacher_ff   – штатный softmax AIFI покадрово;
  teacher_kv8  – KV-cache скользящее окно (честный bounded-memory baseline);
  teacher_buf8 – наивный буфер: полный softmax по 8N токенов (ожидаем OOM>16ГБ –
                 это и есть рисунок «буфер на 4K физически невозможен»);
  gdn_ff / gdn_stream – студент-гибрид, состояние O(1) (32 КБ).

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/bench_4k.py
"""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from collections import deque
from pathlib import Path
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(HERE / "scripts"))

def preprocess(path, wh):
    from ultralytics.data.augment import LetterBox
    im = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
    w, h = wh
    lb = LetterBox(new_shape=(h, w), auto=False)({"img": im})["img"]
    t = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].copy())).permute(2, 0, 1).float().div_(255.0)
    return t[None]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default=str(HERE / "data" / "SODA-D" / "unlabel4k"))
    ap.add_argument("--n", type=int, default=20, help="кадров на режим (после прогрева)")
    ap.add_argument("--min-w", type=int, default=3584, help="мин. ширина исходного кадра (настоящий 4K)")
    ap.add_argument("--imgsz-w", type=int, default=3584)
    ap.add_argument("--imgsz-h", type=int, default=2144)
    ap.add_argument("--teacher", default=str(HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"))
    ap.add_argument("--student-ckpt", default=str(HERE / "runs" / "ft6_mix05_full" / "student.pt"))
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--modes", default="teacher_ff,teacher_ffsdpa,teacher_kv8,"
                                      "teacher_buf8,gdn_ff,gdn_stream")
    ap.add_argument("--out", default=str(HERE / "results" / "bench_4k.jsonl"))
    args = ap.parse_args()

    files = sorted(Path(args.images_dir).glob("*.jpg"))
    big = []
    for f in files:
        try:
            if Image.open(f).size[0] >= args.min_w:
                big.append(f)
        except Exception:
            continue
        if len(big) >= args.n + 2:
            break
    files = big
    assert files, f"нет кадров >= {args.min_w}px в {args.images_dir}"
    wh = (args.imgsz_w, args.imgsz_h)
    n_tok = (wh[0] // 32) * (wh[1] // 32)
    files = files[:args.n + 2]
    print(f"кадр {wh}, токенов AIFI: {n_tok}, картинок: {len(files)}")

    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi, set_stream
    from video_pilot import aifi_buffer, aifi_kvcache, find_aifi

    teacher = RTDETR(args.teacher).model.cuda().eval()
    student = RTDETR(args.teacher).model.cuda().eval()
    patch_rtdetr_aifi(student, mix_softmax=args.mix, kernel="gdn")
    st = torch.load(args.student_ckpt, map_location="cuda", weights_only=False)
    student.load_state_dict(st["model"], strict=False)

    imgs = [preprocess(f, wh) for f in files]
    out = []
    for mode in args.modes.split(","):
        model = student if mode.startswith("gdn") else teacher
        aifi = find_aifi(model)
        orig = aifi.forward
        rec = {"mode": mode, "imgsz": list(wh), "tokens": n_tok,
               "device": torch.cuda.get_device_name(0)}
        try:
            kv = deque(maxlen=8)
            if mode.startswith("teacher_buf"):
                buf = deque(maxlen=8)

                def buf_fwd(m, x):
                    buf.append(x)
                    return aifi_buffer(m, list(buf))
                aifi.forward = lambda x: buf_fwd(aifi, x)
            elif mode.startswith("teacher_kv"):
                aifi.forward = lambda x: aifi_kvcache(aifi, x, kv, 8)
            elif mode.endswith("ffsdpa"):
                aifi.ma.format = "coreml"
            stream = mode == "gdn_stream"
            if stream:
                set_stream(model, True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for im in imgs[:2]:
                    model(im.cuda())
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for im in imgs[2:]:
                    model(im.cuda())
            torch.cuda.synchronize()
            rec["latency_ms"] = round((time.time() - t0) / (len(imgs) - 2) * 1000, 1)
            rec["vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except torch.cuda.OutOfMemoryError:
            rec["latency_ms"] = rec["vram_gb"] = None
            rec["note"] = f"OOM>{torch.cuda.get_device_properties(0).total_memory // 2**30}GB"
            torch.cuda.empty_cache()
        finally:
            if mode.startswith("teacher_buf") or mode.startswith("teacher_kv"):
                aifi.forward = orig
            if mode.endswith("ffsdpa"):
                aifi.ma.format = None
            if mode == "gdn_stream":
                set_stream(model, False)
            torch.cuda.empty_cache()
        out.append(rec)
        print("B4K", json.dumps(rec), flush=True)

    p = Path(args.out)
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
