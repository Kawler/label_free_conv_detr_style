"""Т1.6: аудит гейтов студента после дистилляции – выучили ли гейты длинную retention?

g = logsigmoid(g_linear(value)), beta = sigmoid(beta_linear(value)) по головам.
Инициализация: g bias 4.0 -> g=-0,01815/токен (retention 0,982, half-life 38 токенов);
beta bias 2.0 -> 0,881. Если после дистилляции g остался у инициала, межкадровое
содержимое состояния аннигилирует за 400/1600 токенов кадра – темпоральная память
численно мертва независимо от обучения на клипах.

Запуск: HIP_VISIBLE_DEVICES=1 python scripts/gate_audit.py
"""
from __future__ import annotations
import json, math, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
FT = HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"
CKPT = HERE / "runs" / "ft6_mix05_full" / "student.pt"
MOT = HERE / "data" / "VisDrone-MOT"

def main():
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi, GDNAttention
    from video_pilot import preprocess
    model = RTDETR(str(FT)).model.cuda().eval()
    patch_rtdetr_aifi(model, mix_softmax=0.5, kernel="gdn")
    st = torch.load(CKPT, map_location="cuda", weights_only=False)
    model.load_state_dict(st["model"], strict=False)
    gdn = [m for m in model.modules() if isinstance(m, GDNAttention)][0]

    cap = {}

    def pre(m, a, kw):
        cap.update(value=kw.get("value", a[2] if len(a) > 2 else None))
    gdn.register_forward_pre_hook(pre, with_kwargs=True)
    frames = sorted((MOT / "uav0000086_00000_v").glob("frame*.jpg"))[:20]
    gs, bs = [], []
    for f in frames:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model(preprocess(f, 640))
        with torch.no_grad():
            v = cap["value"].float()
            gs.append(torch.nn.functional.logsigmoid(gdn.g(v))[:, :, :gdn.n_lin].reshape(-1, gdn.n_lin))
            bs.append(torch.sigmoid(gdn.beta(v))[:, :, :gdn.n_lin].reshape(-1, gdn.n_lin))
    g = torch.cat(gs).cpu().numpy(); beta = torch.cat(bs).cpu().numpy()
    init_g = math.log(1 / (1 + math.exp(-4.0)))
    out = {"init": {"g": round(init_g, 5), "retention": round(math.exp(init_g), 5),
                    "half_life_tokens": round(math.log(0.5) / init_g, 1), "beta": round(1 / (1 + math.exp(-2.0)), 3)},
           "heads": []}
    for h in range(gdn.n_lin):
        gm, gmin, gmax = float(g[:, h].mean()), float(g[:, h].min()), float(g[:, h].max())
        out["heads"].append({
            "head": h, "g_mean": round(gm, 5), "g_min": round(gmin, 5), "g_max": round(gmax, 5),
            "retention_per_token": round(math.exp(gm), 5),
            "half_life_tokens": round(math.log(0.5) / gm, 1) if gm < 0 else None,
            "retention_frame_640": round(math.exp(gm * 400), 6),
            "retention_frame_1280": float(f"{math.exp(gm * 1600):.3e}"),
            "beta_mean": round(float(beta[:, h].mean()), 4)})
    p = HERE / "results" / "gate_audit.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
