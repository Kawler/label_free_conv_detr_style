"""Смоук 1.1: наивная замена AIFI (softmax) в rtdetr-l на Gated DeltaNet.

Цель – не точность, а проверка пайплайна: патч выживает в трейнере
ultralytics, ядро fla считает fwd+bwd на VII в AMP-fp16, loss конечен.
Запуск строго на VII: HIP_VISIBLE_DEVICES=1.
"""
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import torch
from gdn_patch import patch_rtdetr_aifi

def main():
    from ultralytics import RTDETR
    m = RTDETR("rtdetr-l.pt")
    n = patch_rtdetr_aifi(m.model)
    assert n == 1, f"ожидался 1 AIFI, заменено {n}"
    print(f"AIFI.ma -> GDNAttention (замен: {n})", flush=True)
    m.model.train().cuda()
    img = torch.randn(1, 3, 640, 640, device="cuda:0")
    with torch.autocast("cuda", dtype=torch.float16):
        m.model(img)
    print("fwd OK", flush=True)
    m.train(data="coco8.yaml", epochs=1, imgsz=640, batch=1, device=0, workers=2,
            plots=False, val=False, project=str(Path(__file__).parent.parent / "runs"),
            name="smoke_coco8", exist_ok=True)
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
