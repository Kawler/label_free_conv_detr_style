"""оценка модели на VisDrone val (mAP) + латентность инференса на VII.

Примеры:
  python scripts/eval_model.py --tag teacher_640 --imgsz 640
  python scripts/eval_model.py --tag naive_640 --imgsz 640 --mix 0 --kernel gdn
"""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent.parent

def bench_latency(model, imgsz: int, n=30) -> float:
    model.eval().cuda()
    x = torch.randn(1, 3, imgsz, imgsz, device="cuda:0")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(5):
            model(x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n):
            model(x)
        torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--mix", type=float, default=None, help="если задан – патчить AIFI")
    ap.add_argument("--kernel", default="gdn")
    ap.add_argument("--targets", default="aifi")
    ap.add_argument("--student-ckpt", default="", help="student.pt из runs/<имя>")
    ap.add_argument("--teacher", default=str(HERE / "rtdetr-l.pt"),
                    help="базовые веса (после дообучения учителя – его best.pt)")
    ap.add_argument("--scan-reverse", action="store_true",
                    help="eval-only: GDN-скан в обратном порядке токенов "
                         "(проба порядка скана, раунд-3 ревью)")
    args = ap.parse_args()

    from ultralytics import RTDETR
    m = RTDETR(args.teacher)
    if args.mix is not None:
        from gdn_patch import patch_rtdetr_aifi
        n = patch_rtdetr_aifi(m.model, mix_softmax=args.mix, kernel=args.kernel)
        if args.scan_reverse:
            from gdn_patch import GDNAttention
            for mod in m.model.modules():
                if isinstance(mod, GDNAttention):
                    mod.scan_reverse = True
        if args.student_ckpt:
            st = torch.load(args.student_ckpt, map_location="cuda", weights_only=False)
            missing = m.model.load_state_dict(st["model"], strict=False)
            print("load_state:", missing)
        print(f"patched: {n} AIFI, mix={args.mix}, kernel={args.kernel}", flush=True)

    res = m.val(data=str(HERE / "configs" / "visdrone.yaml"), split="val",
                imgsz=args.imgsz, batch=1, device=0, workers=4, plots=False,
                verbose=False, half=False)
    md = getattr(res, "results_dict", None) or (res if isinstance(res, dict) else {})
    lat = bench_latency(m.model, args.imgsz)
    rec = {"tag": args.tag, "imgsz": args.imgsz, "mix": args.mix, "kernel": args.kernel,
           "mAP50": round(float(md.get("metrics/mAP50(B)", -1)), 4),
           "mAP50-95": round(float(md.get("metrics/mAP50-95(B)", -1)), 4),
           "latency_ms": round(lat, 1),
           "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with open(out / "eval.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("EVAL", json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
