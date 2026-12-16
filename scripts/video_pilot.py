"""видео-пилот – темпоральная память GDN O(1) против softmax-буфера.

Сцены VisDrone-MOT val (data/VisDrone-MOT/<scene>/frame*.jpg + gt.json,
GT – пиксельные xyxy в оригинальном разрешении). Режимы:
  teacher_ff   – учитель покадрово (базовая линия);
  teacher_bufK – учитель: AIFI softmax по буферу K кадров (потолок темпорального
                 контекста; стоимость растёт с K – квадратичный референс);
  gdn_ff       – студент покадрово (состояние сбрасывается);
  gdn_stream   – студент: состояние AIFI переносится между кадрами (O(1)/кадр).
Метрики: mAP50 (жадное сопоставление IoU>=0.5, AP по всем точкам), латентность
мс/кадр, пик VRAM. --stability: тест fp32-аккумуляции состояния на длинной сцене.

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/video_pilot.py --smoke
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
MOT = HERE / "data" / "VisDrone-MOT"
FT = HERE / "runs" / "teacher_ft_visdrone" / "weights" / "best.pt"

def load_scenes(root=None, n_scenes=None, frame_limit=None):
    out = {}
    for sd in sorted(p for p in (root or MOT).iterdir() if (p / "gt.json").exists()):
        gt = json.loads((sd / "gt.json").read_text())
        frames = []
        for f in sorted(sd.glob("frame*.jpg"))[:frame_limit]:
            k = str(int(f.stem[5:]))
            if k in gt:
                frames.append((f, gt[k]))
        if frames:
            out[sd.name] = frames
    return dict(list(out.items())[:n_scenes]) if n_scenes else out

def preprocess(path, imgsz):
    from ultralytics.data.augment import LetterBox
    im = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)({"img": im})["img"]
    t = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].copy())).permute(2, 0, 1).float().div_(255.0)
    return t[None].cuda()

def gt_letterbox(gt, imgsz):
    """GT xyxy (пиксели оригинала) -> xyxy в letterbox-пространстве imgsz."""
    w, h = gt["wh"]
    s = imgsz / max(h, w)
    dx, dy = (imgsz - w * s) / 2, (imgsz - h * s) / 2
    return np.array([[c, (x1 * s + dx), (y1 * s + dy), (x2 * s + dx), (y2 * s + dy)]
                     for c, x1, y1, x2, y2 in gt["boxes"]], dtype=np.float32) if gt["boxes"] \
        else np.zeros((0, 5), dtype=np.float32)

def aifi_buffer(aifi, frames):
    """Выход AIFI-учителя по буферу K кадров: токены K кадров конкатенируются,
    2D sin-cos pos-эмбеддинг тайлится на каждый кадр; берём срез последнего кадра."""
    _, C, H, W = frames[0].shape
    pos = aifi.build_2d_sincos_position_embedding(W, H, C, like=frames[0]).to(frames[0].dtype)
    src = torch.cat([f.flatten(2).permute(0, 2, 1) for f in frames], dim=1)
    q = k = src + pos.repeat(1, len(frames), 1)
    src2 = aifi.ma(q, k, value=src, need_weights=False)[0]
    src = aifi.norm1(src + src2)
    src = aifi.norm2(src + aifi.fc2(aifi.act(aifi.fc1(src))))
    return src[:, -H * W:].permute(0, 2, 1).view(frames[0].shape).contiguous()

def aifi_kvcache(aifi, x, kv, K):
    """KV-cache скользящее окно softmax: queries текущего кадра против кэшированных
    K·N ключей/значений; чанковый SDPA без полной материализации скоров. Честный
    bounded-memory baseline (O(K) compute/frame, O(K) память), в отличие от
    aifi_buffer, пересчитывающего полный (K·N)^2-attention."""
    import torch.nn.functional as F
    _, C, H, W = x.shape
    N = H * W
    pos = aifi.build_2d_sincos_position_embedding(W, H, C, like=x).to(x.dtype)
    src = x.flatten(2).permute(0, 2, 1)
    ma = aifi.ma
    wq, wk, wv = ma.in_proj_weight.chunk(3)
    b3 = ma.in_proj_bias.chunk(3) if ma.in_proj_bias is not None else (None, None, None)
    q = F.linear(src + pos, wq, b3[0])
    k = F.linear(src + pos, wk, b3[1])
    v = F.linear(src, wv, b3[2])
    h, dh = ma.num_heads, ma.embed_dim // ma.num_heads
    heads = lambda t: t.view(1, N, h, dh).transpose(1, 2)
    qh, kh, vh = heads(q), heads(k), heads(v)
    kv.append((kh.detach(), vh.detach()))
    while len(kv) > K:
        kv.pop(0)
    k_all = torch.cat([t[0] for t in kv], dim=2)
    v_all = torch.cat([t[1] for t in kv], dim=2)
    outs = [F.scaled_dot_product_attention(qh[:, :, s0:s0 + 128], k_all, v_all)
            for s0 in range(0, N, 128)]
    src2 = torch.cat(outs, dim=2).transpose(1, 2).reshape(1, N, ma.embed_dim)
    src2 = ma.out_proj(src2)
    src = aifi.norm1(src + src2)
    src = aifi.norm2(src + aifi.fc2(aifi.act(aifi.fc1(src))))
    return src.permute(0, 2, 1).view(x.shape).contiguous()

def find_aifi(model):
    for m in model.modules():
        if type(m).__name__ == "AIFI":
            return m


def iou_matrix(a, b):
    """a,b: [N,4] xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    sa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); sb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (sa[:, None] + sb[None, :] - inter + 1e-9)

def ap50(preds, gts, nc=10):
    """preds: {frame_key: [N,5] cls,x1,y1,x2,y2,conf}; gts: {frame_key: [M,5]}."""
    aps = []
    for c in range(nc):
        gtd = {k: v[v[:, 0].astype(int) == c][:, 1:] for k, v in gts.items() if len(v)}
        if not any(len(v) for v in gtd.values()):
            continue
        ngt = sum(len(v) for v in gtd.values())
        det = [(p[5], k, p[1:5]) for k, P in preds.items() if len(P)
               for p in P[P[:, 0].astype(int) == c]]
        if not det:
            aps.append(0.0); continue
        det.sort(key=lambda t: -t[0])
        used = {k: np.zeros(len(v), bool) for k, v in gtd.items()}
        tp = np.zeros(len(det)); fp = np.zeros(len(det))
        for i, (conf, k, box) in enumerate(det):
            g = gtd.get(k, np.zeros((0, 4)))
            if len(g):
                m = iou_matrix(box[None], g)[0]
                j = int(m.argmax())
                if m[j] >= 0.5 and not used[k][j]:
                    tp[i] = 1; used[k][j] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        tp_c, fp_c = tp.cumsum(), fp.cumsum()
        rec = tp_c / ngt; prec = tp_c / (tp_c + fp_c + 1e-9)
        m_ = np.concatenate([rec, [0.0]]); p_ = np.concatenate([prec, [0.0]])
        for i in range(len(p_) - 2, -1, -1):
            p_[i] = max(p_[i], p_[i + 1])
        aps.append(float(np.sum((m_[1:] - m_[:-1]) * p_[:-1])))
    return float(np.mean(aps)) if aps else 0.0

def run_mode(model, scenes, mode, imgsz, K=0, mix=None, student=None):
    from gdn_patch import set_stream
    aifi = find_aifi(model)
    buf = deque(maxlen=K or 1)
    kv = deque(maxlen=K or 1)
    orig_fwd = None
    if mode.startswith("teacher_buf"):
        orig_fwd = aifi.forward

        def buf_fwd(m, x):
            buf.append(x)
            return aifi_buffer(m, list(buf))
        aifi.forward = lambda x: buf_fwd(aifi, x)
    elif mode.startswith("teacher_kv"):
        K = int(mode.split("kv")[-1])
        kv = deque(maxlen=K)
        orig_fwd = aifi.forward
        aifi.forward = lambda x: aifi_kvcache(aifi, x, kv, K)
    gdns = [m for m in model.modules() if type(m).__name__ == "GDNAttention"]
    stream = mode in ("gdn_stream", "gdn_zero", "gdn_noreset", "gdn_shuffle")
    if stream:
        set_stream(model, True)
    perm = None
    preds, gts, lat, n = {}, {}, 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    for si, (sname, frames) in enumerate(scenes.items()):
        buf.clear(); kv.clear()
        if stream and not (mode == "gdn_noreset" and si > 0):
            set_stream(model, True)
        for fpath, gt in frames:
            img = preprocess(fpath, imgsz)
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                d = model(img)[0][0].float().cpu().numpy()
            torch.cuda.synchronize(); lat += time.time() - t0; n += 1
            if mode == "gdn_zero":
                for m in gdns:
                    m.state = None
            elif mode == "gdn_shuffle":
                for m in gdns:
                    if m.state is not None:
                        if perm is None or perm.shape[-1] != m.state.shape[-2]:
                            perm = torch.randperm(m.state.shape[-2], device=m.state.device)
                        m.state = m.state[..., perm, :]
            cx, cy, bw, bh = (d[:, i] * imgsz for i in range(4))
            det = np.stack([d[:, 5], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, d[:, 4]], 1)
            det = det[d[:, 4] > 0.001]
            preds[f"{sname}/{fpath.stem}"] = det.astype(np.float32)
            gts[f"{sname}/{fpath.stem}"] = gt_letterbox(gt, imgsz)
    if orig_fwd is not None:
        del aifi.forward
    if stream:
        set_stream(model, False)
    per_scene = {}
    for sname in scenes:
        pre = {k: v for k, v in preds.items() if k.startswith(sname + "/")}
        gte = {k: v for k, v in gts.items() if k.startswith(sname + "/")}
        per_scene[sname] = round(ap50(pre, gte), 4)
    return {"mAP50": round(ap50(preds, gts), 4), "latency_ms": round(lat / n * 1000, 1),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "frames": n,
            "per_scene": per_scene}


def stability(model, scene_frames, imgsz, nfr=120):
    """fp32-аккумуляция состояния: норма состояния по кадрам + дрифт выхода
    стрима против пересчёта с нуля на дальнем кадре."""
    from gdn_patch import set_stream, GDNAttention
    gdn = [m for m in model.modules() if isinstance(m, GDNAttention)][0]
    set_stream(model, True)
    norms, outs = [], None
    last = scene_frames[min(nfr, len(scene_frames)) - 1]
    for i, (fpath, _) in enumerate(scene_frames[:nfr]):
        img = preprocess(fpath, imgsz)
        with torch.no_grad():
            outs = model(img)
        if gdn.state is not None and (i + 1) % 20 == 0:
            norms.append(round(float(gdn.state.norm()), 2))
    y_stream = outs[0][0][:, 4].float()
    set_stream(model, False)
    img = preprocess(last[0], imgsz)
    with torch.no_grad():
        y_fresh = model(img)[0][0][:, 4].float()
    drift = float((y_stream - y_fresh).abs().max())
    return {"state_norms_20fr": norms, "max_drift_vs_scratch": round(drift, 4)}

def long_horizon(model, scene_frames, imgsz, reset_every=0):
    """Long-horizon (весь сегмент, до ~1000 кадров): норма состояния каждые 50
    кадров + дрифт финального кадра против пересчёта с нуля; reset_every – сброс
    раз в N кадров (аблация политики сброса)."""
    from gdn_patch import set_stream, GDNAttention
    gdn = [m for m in model.modules() if isinstance(m, GDNAttention)][0]
    set_stream(model, True)
    norms, outs = [], None
    for i, (fpath, _) in enumerate(scene_frames):
        if reset_every and i and i % reset_every == 0:
            gdn.state = None
        img = preprocess(fpath, imgsz)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            outs = model(img)
        if gdn.state is not None and (i + 1) % 50 == 0:
            norms.append(round(float(gdn.state.norm()), 2))
    y_stream = outs[0][0][:, 4].float()
    set_stream(model, False)
    img = preprocess(scene_frames[-1][0], imgsz)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        y_fresh = model(img)[0][0][:, 4].float()
    drift = float((y_stream - y_fresh).abs().max())
    return {"frames": len(scene_frames), "state_norms_50fr": norms,
            "max_drift_vs_scratch": round(drift, 4), "reset_every": reset_every}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="teacher_ff,teacher_buf4,teacher_buf8,gdn_ff,gdn_stream")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--student-ckpt", default=str(HERE / "runs/ft6_mix05_full/student.pt"))
    ap.add_argument("--g-init", type=float, default=4.0,
                    help="инициализация gate-bias (20 => g~0, бесконечное удержание)")
    ap.add_argument("--scenes", type=int, default=None)
    ap.add_argument("--frames-limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="2 сцены x 60 кадров")
    ap.add_argument("--stability", action="store_true")
    ap.add_argument("--long-horizon", action="store_true",
                    help="самая длинная сцена целиком, стрим с сбросом {0,100,300}")
    ap.add_argument("--data-root", default=str(MOT),
                    help="корень сцен (по умолчанию VisDrone-MOT; для UA-DETRAC – data/UA-DETRAC)")
    ap.add_argument("--teacher", default=str(FT), help="веса учителя")
    ap.add_argument("--tag-prefix", default="mot", help="префикс тегов (detrac_… для UA-DETRAC)")
    args = ap.parse_args()
    if args.smoke:
        args.scenes, args.frames_limit = 2, 60

    scenes = load_scenes(Path(args.data_root), args.scenes, args.frames_limit)
    print("сцены:", {k: len(v) for k, v in scenes.items()})

    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    teacher = RTDETR(args.teacher).model.cuda().eval()
    student = RTDETR(args.teacher).model.cuda().eval()
    patch_rtdetr_aifi(student, mix_softmax=args.mix, kernel="gdn",
                      g_init=args.g_init)
    st = torch.load(args.student_ckpt, map_location="cuda", weights_only=False)
    student.load_state_dict(st["model"], strict=False)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pfx = "" if args.tag_prefix == "mot" else args.tag_prefix + "_"
    expected = sum(len(v) for v in scenes.values())
    done = set()
    vp = out / "video.jsonl"
    if vp.exists():
        for l in vp.read_text().splitlines():
            try:
                r = json.loads(l)
            except Exception:
                continue
            if (r.get("imgsz") == args.imgsz and r.get("frames", 0) >= 0.9 * expected):
                done.add(r.get("tag"))
    for mode in args.modes.split(","):
        if f"{args.tag_prefix}_{mode}" in done:
            print(f"ПРОПУСК {mode}: строка уже в video.jsonl", flush=True)
            continue
        model = student if mode.startswith("gdn") else teacher
        K = int(mode.split("buf")[-1]) if "buf" in mode else 0
        rec = run_mode(model, scenes, mode, args.imgsz, K=K)
        rec.update({"tag": f"{args.tag_prefix}_{mode}", "imgsz": args.imgsz, "mix": args.mix if mode.startswith("gdn") else None})
        with open(out / "video.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("VIDEO", json.dumps(rec), flush=True)

    if args.stability:
        s = max(scenes.items(), key=lambda kv: len(kv[1]))
        rec = stability(student, s[1], args.imgsz)
        rec["tag"] = f"{pfx}stability_gdn_stream"
        with open(out / "video.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("STAB", json.dumps(rec), flush=True)

    if args.long_horizon:
        s = max(scenes.items(), key=lambda kv: len(kv[1]))
        for r in (0, 100, 300):
            rec = long_horizon(student, s[1], args.imgsz, reset_every=r)
            rec.update({"tag": f"{pfx}longhorizon_r{r}", "imgsz": args.imgsz, "scene": s[0],
                        "mix": args.mix})
            with open(out / "video.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("LONGH", json.dumps(rec), flush=True)

if __name__ == "__main__":
    main()
