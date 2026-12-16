"""Clip-адаптация состояния (раунд-3 ревью, финальный open-путь реанимации).

Проба h9 показала: при g~0 (g_init=20) рекуррентное состояние причинно живо
(интервенции расходятся), но точность нейтральна. Оставался вопрос «did you
try»: умеет ли студент НАУЧИТЬСЯ использовать состояние, если дистиллировать
его на клипах (состояние несётся через соседние кадры), а не на независимых
кадрах, как в основном рецепте.

Дизайн (ровно один шаг от эталонного AIFI-рецепта distill_aifi.py):
 - данные: клипы соседних кадров UA-DETRAC TRAIN-последовательностей
   (MVI_39031..MVI_40871). VisDrone-MOT (главный видео-eval) и SODA-D не
   трогаем вовсе; 34 сцены на диске = DETRAC eval-сплит пилота – если
   какие-то попали в адаптацию, DETRAC-оценка вторична с раскрытием;
 - студент: стрим-режим, состояние переносится внутри клипа, .detach() между
   кадрами (TBPTT по одному кадру; градиент состояния через кадр при этом
   живёт: out_t зависит от state_{t-1} как от входа);
 - цель: тот же нормированный MSE по выходу AIFI, что в эталоне (учитель –
   покадрово, без состояния);
 - разморожено: только заменённые GDN-проекции (как в эталоне);
 - гейт: g_init=20 (g~0, удержание бесконечное) – иначе состояние мертво по
   построению и адаптация бессмысленна (показано h9 при g_init=4).

Чтение: gdn_stream после адаптации > ff и > 0.3296 (g20 без адаптации) с
расхождением интервенций => состояние реанимировано обучением (переоткрытие
temporal-секции); паритет/в пределах шума => clip-адаптация тоже не даёт
использовать живое состояние (негатив закрывается полностью).
Методическая поправка по ходу первого прогона: адаптация на DETRAC-клипах
сместила домен (still VisDrone 0.4341 -> 0.3781), так что главный ридинг –
ВНУТРИдоменный: g20ca_gdn_stream vs g20ca_gdn_ff на тех же VisDrone-MOT
сценах (оба режима одного чекпоинта), а не сравнение с чужими базами; при
повторе рассмотреть подмешивание still-кадров VisDrone в клипы (доля ~30%)
для контроля домен-дрейфа.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
DETRAC = HERE / "data" / "UA-DETRAC"


def train_clips(clip_len: int, stride: int, max_clips: int, seed: int):
    """Клипы соседних кадров DETRAC train-сплита (MVI_39031..MVI_40871)."""
    seqs = []
    for sd in sorted(p for p in DETRAC.iterdir() if p.name.startswith("MVI_")):
        num = int(sd.name[4:])
        if num > 40871:
            continue
        frames = sorted(sd.glob("frame*.jpg"))
        if len(frames) >= clip_len:
            seqs.append((sd.name, frames))
    clips = []
    for name, frames in seqs:
        for i in range(0, len(frames) - clip_len + 1, stride):
            clips.append((name, frames[i:i + clip_len]))
        if max_clips and len(clips) >= max_clips:
            break
    rng = random.Random(seed)
    rng.shuffle(clips)
    return clips, {n: len(f) for n, f in seqs}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(HERE / "runs/teacher_ft_visdrone/weights/best.pt"))
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--g-init", type=float, default=20.0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--clip-len", type=int, default=8)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--clips", type=int, default=125, help="клипов на эпоху (125x8x2 ~ 2000 кадров эталона)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-source-clips", type=int, default=2000)
    ap.add_argument("--mix-still", type=float, default=0.0,
                    help="доля still-кадров VisDrone в клипах (против домен-дрейфа; "
                         "0.25 => 8-кадровый клип = 6 кадров DETRAC + 2 still)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="g20_clipadapt")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.clips, args.epochs = 2, 1

    torch.manual_seed(args.seed)
    clips, seqinfo = train_clips(args.clip_len, args.stride, args.max_source_clips, args.seed)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = lambda d: print(json.dumps(d, ensure_ascii=False), flush=True)
    log({"ev": "setup", "seqs": len(seqinfo), "clips_avail": len(clips), "vars": vars(args)})

    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi, set_stream
    from distill_aifi import find_aifi, aifi_output_hook
    from video_pilot import preprocess

    teacher = RTDETR(args.teacher).model.cuda().eval()
    student = RTDETR(args.teacher).model.cuda().train()
    n = patch_rtdetr_aifi(student, mix_softmax=args.mix, kernel="gdn", g_init=args.g_init)
    assert n > 0
    from gdn_patch import GDNAttention
    for mod in student.modules():
        if isinstance(mod, GDNAttention):
            mod.chunk_stream = True
    for p in student.parameters():
        p.requires_grad = False
    n_train = 0
    for name_, p in student.named_parameters():
        if "ma." in name_:
            p.requires_grad = True
            n_train += 1
    t_store = {"teacher": True}
    s_store = {"teacher": False}
    find_aifi(teacher).register_forward_hook(aifi_output_hook(t_store))
    find_aifi(student).register_forward_hook(aifi_output_hook(s_store))

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    per_epoch = min(args.clips, len(clips))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=per_epoch * args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    it = 0
    stills = []
    if args.mix_still > 0:
        vd = HERE / "data" / "VisDrone" / "images" / "train"
        stills = sorted(str(p) for p in vd.glob("*.jpg"))
        rng = random.Random(args.seed + 1)
    for ep in range(args.epochs):
        tot, nb, t0 = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        for ci in range(per_epoch):
            _, frames = clips[(ep * per_epoch + ci) % len(clips)]
            frames = [str(f) for f in frames]
            if stills:
                for j in rng.sample(range(args.clip_len), max(1, round(args.clip_len * args.mix_still))):
                    frames[j] = rng.choice(stills)
            set_stream(student, True)
            lsum = 0.0
            for fpath in frames:
                x = preprocess(fpath, args.imgsz)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    teacher(x)
                with torch.autocast("cuda", dtype=torch.float16):
                    student(x)
                so, to = s_store["y"], t_store["y"]
                lsum = lsum + F.mse_loss(so, to) / (to.pow(2).mean() + 1e-6)
            scaler.scale(lsum / args.clip_len).backward()
            it += 1
            tot += float(lsum) / args.clip_len
            nb += 1
            if it % 10 == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if it % 25 == 0:
                log({"ev": "step", "epoch": ep, "it": it, "loss": tot / nb,
                     "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "t": time.strftime("%H:%M:%S")})
        log({"ev": "epoch", "epoch": ep, "loss": tot / nb, "sec": round(time.time() - t0, 1)})
        torch.save({"model": student.state_dict(), "opt": opt.state_dict(),
                    "args": vars(args)}, out / "student.pt")
    log({"ev": "done"})

if __name__ == "__main__":
    main()
