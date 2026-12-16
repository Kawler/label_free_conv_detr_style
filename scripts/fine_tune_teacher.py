"""дообучение учителя rtdetr-l на VisDrone (для таблиц статьи; ночной прогон).

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/fine_tune_teacher.py
Обрывоустойчивость: ultralytics resume – перезапустить с тем же --name.
"""
import argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--name", default="teacher_ft_visdrone")
    ap.add_argument("--data", default=str(HERE / "configs" / "visdrone.yaml"),
                    help="yaml датасета ultralytics")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    from ultralytics import RTDETR
    if args.resume:
        m = RTDETR(str(HERE / "runs" / args.name / "weights" / "last.pt"))
        m.train(resume=True)
        return
    m = RTDETR(str(HERE / "rtdetr-l.pt"))
    m.train(data=args.data, epochs=args.epochs,
            imgsz=args.imgsz, batch=args.batch, device=0, workers=4, plots=False,
            project=str(HERE / "runs"), name=args.name, exist_ok=True,
            patience=5, time=0)
    m.val(data=args.data, split="val",
          imgsz=args.imgsz, device=0, plots=False, verbose=False, half=False)

if __name__ == "__main__":
    main()
