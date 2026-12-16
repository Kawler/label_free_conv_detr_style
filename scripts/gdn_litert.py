"""Только LiteRT-конверсия студентов (ONNX уже экспортирован ранее)."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from gdn_export import ExportWrapper

imgsz = 640
ckpt = "runs/ft6_mix05_full/student.pt"
teacher = "runs/teacher_ft_visdrone/weights/best.pt"
out = Path("runs/export"); out.mkdir(parents=True, exist_ok=True)
x = torch.rand(1, 3, imgsz, imgsz)

import litert_torch
litert_torch.fx_infra.decomp.add_pre_lower_decomp(
    torch.ops.aten.index_select.default,
    lambda xx, dim, index: torch.ops.tfl.gather(xx, index.int(), dim))

for stream in (False, True):
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    m = RTDETR(teacher).model
    patch_rtdetr_aifi(m, mix_softmax=0.5, kernel="gdn")
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(st["model"], strict=False)
    w = ExportWrapper(m, stream=stream)
    tag = "student_stream" if stream else "student_ff"
    g0 = w.gdns[0]
    args = ([torch.zeros(1, g0.n_lin, g0.d, g0.d)] if stream else [])
    print(f"конвертация {tag}...", flush=True)
    with torch.no_grad():
        em = litert_torch.convert(w.eval(), (x, *args))
    em.export(str(out / f"{tag}.tflite"))
    print(f"LITERT DONE {tag}", flush=True)
print("TFLITE DONE", flush=True)
