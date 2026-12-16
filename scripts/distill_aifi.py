"""безразметная дистилляция конверсии RT-DETR (AIFI -> GDN/гибрид).

Учитель (rtdetr-l, заморожен, eval) и студент (тот же чекпоинт, AIFI заменён)
прогоняются на ОДНИХ и тех же безразметных кадрах. Интерфейс по умолчанию –
ВЫХОД AIFI (enhanced-фичи [B,L,E]): в ultralytics 8.4 AIFI – отдельный слой
шейки (model.11), его выход через замороженные FPN/PAN и декодер доходит до
детекций, поэтому согласие на нём и есть нужное условие (аналог feature-level
интерфейса из DiD, arXiv 2608.22368). Выход головы (--interface head) – дурно
обусловленная цель: градиент идёт через весь замороженный декодер, а скор-лосс
тонет в фоновой массе запросов (показано пилотом: mAP падал ниже naive-swap).
Студент целиком в eval-режиме (BN backbone по running-статистикам, как у
учителя), но requires_grad сохранён на заменённых модулях.

Запуск строго на VII: HIP_VISIBLE_DEVICES=1.
Пример: python scripts/distill_aifi.py --mix 0 --kernel gdn --imgsz 1280 --epochs 3
"""
from __future__ import annotations
import argparse, json, math, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from gdn_patch import patch_rtdetr_aifi

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "VisDrone"

def log(out: Path, rec: dict):
    rec["t"] = time.strftime("%H:%M:%S")
    with open(out / "log.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)

class RawImages(Dataset):
    """Безразметные изображения + letterbox к imgsz (дистилляции разметка не нужна)."""

    def __init__(self, img_dir: Path, imgsz: int, limit: int | None = None):
        self.files = sorted(img_dir.glob("*.jpg"))[:limit]
        self.imgsz = imgsz

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from ultralytics.data.augment import LetterBox
        im = Image.open(self.files[i]).convert("RGB")
        im = np.asarray(im)[:, :, ::-1]
        im = LetterBox(new_shape=(self.imgsz, self.imgsz), auto=False)({"img": im})["img"]
        im = im[:, :, ::-1]
        t = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(255.0)
        return t

def find_aifi(model: torch.nn.Module):
    for mod in model.modules():
        if type(mod).__name__ == "AIFI":
            return mod
    raise RuntimeError("AIFI не найден в модели")

def aifi_output_hook(store: dict):
    """forward-hook на модуль AIFI: его выход [B,L,E] – цель дистилляции."""
    def hook(module, inp, out):
        o = (out[0] if isinstance(out, tuple) else out).float()
        store["y"] = o.detach() if store["teacher"] else o
    return hook

def head_output_hook(store: dict):
    """forward-hook на голову. Учитель (eval) возвращает (y, raw); студент с
    head.train() – raw = (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta):
    по слоям и запросам, без topk-переупорядочивания – выровненное сравнение."""
    def hook(module, inp, out):
        raw = out[1] if store["teacher"] else out
        db, ds = raw[0].float(), raw[1].float()
        store["y"] = (db.detach(), ds.detach()) if store["teacher"] else (db, ds)
    return hook

def _iou_pair(a, b):
    """a [n,4], b [m,4] нормализ cxcywh -> матрица IoU [n,m]."""
    inter = (torch.minimum(a[:, None, 0] + a[:, None, 2] / 2, b[None, :, 0] + b[None, :, 2] / 2)
             - torch.maximum(a[:, None, 0] - a[:, None, 2] / 2, b[None, :, 0] - b[None, :, 2] / 2)).clamp(min=0) * \
            (torch.minimum(a[:, None, 1] + a[:, None, 3] / 2, b[None, :, 1] + b[None, :, 3] / 2)
             - torch.maximum(a[:, None, 1] - a[:, None, 3] / 2, b[None, :, 1] - b[None, :, 3] / 2)).clamp(min=0)
    ua = a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter
    return inter / (ua + 1e-9)

def detection_aware_loss(sb, ss, tb, ts, topk: int = 30, bg_w: float = 0.1,
                         pairing: str = "index_full"):
    """Loss по raw-выходу головы [L,B,Q,C]/[L,B,Q,4]. Три режима при фиксированном
    scope (top-K пар, bg_w=0) для лестницы выравнивания (раунд-3 ревью: head_raw
    vs head_match отличались выравниванием, scope И bg-членом сразу - конфаун):

    - "hungarian": слоты студента сопоставляются с top-K учителя венгерским по
      1-IoU (выравнивание оптимально);
    - "random": те же пары (те же студенческие слоты и те же объекты учителя),
      но объекты учителя случайно переставлены по слотам - ПЛАЦЕБО: scope и
      объём лосса идентичны hungarian, сломано только качество выравнивания;
    - "index_monly": top-K учителя против студенческих слотов с теми же
      индексами, matched-only, без bg-члена - выравнивание отсутствует полностью.

    "index_full" – прежний head_raw: top-K по индексам + bg_w по всем запросам.
    bg_w>0 добавляет якорь фона во всех режимах, кроме matched-only клеток."""
    conf = ts.max(dim=-1).values
    k = min(topk, conf.shape[-1])
    idx = conf.topk(k, dim=-1).indices
    if pairing in ("hungarian", "random"):
        from scipy.optimize import linear_sum_assignment
        L, B, Q, _ = tb.shape
        st_, ss_, tb_, sb_ = [], [], [], []
        for l in range(L):
            for b in range(B):
                ti = idx[l, b]
                iou = _iou_pair(tb[l, b, ti].detach(), sb[l, b].detach())
                r, c = linear_sum_assignment((1.0 - iou).float().cpu().numpy())
                rt = torch.as_tensor(r, device=tb.device)
                ct = torch.as_tensor(c, device=tb.device)
                if pairing == "random":
                    rt = rt[torch.randperm(rt.numel(), device=rt.device)]
                st_.append(ts[l, b, ti[rt]]); ss_.append(ss[l, b, ct])
                tb_.append(tb[l, b, ti[rt]]); sb_.append(sb[l, b, ct])
        sel_t = torch.cat(st_); sel_s = torch.cat(ss_)
        sel_tb = torch.cat(tb_); sel_sb = torch.cat(sb_)
        loss = (F.mse_loss(sel_s, sel_t) / (sel_t.pow(2).mean() + 1e-6)
                + F.mse_loss(sel_sb, sel_tb) / (sel_tb.pow(2).mean() + 1e-6)) / 2
        if bg_w > 0:
            loss = loss + bg_w * F.mse_loss(ss, ts) / (ts.pow(2).mean() + 1e-6)
        return loss
    if pairing == "index_monly":
        g = lambda t, d: torch.gather(t, 2, idx[..., None].expand(-1, -1, -1, d))
        sel_s, sel_t, sel_b, sel_tb = g(ss, ss.shape[-1]), g(ts, ts.shape[-1]), \
                                      g(sb, 4), g(tb, 4)
        return (F.mse_loss(sel_s, sel_t) / (sel_t.pow(2).mean() + 1e-6)
                + F.mse_loss(sel_b, sel_tb) / (sel_tb.pow(2).mean() + 1e-6)) / 2
    sel_s = torch.gather(ss, 2, idx[..., None].expand(-1, -1, -1, ss.shape[-1]))
    sel_t = torch.gather(ts, 2, idx[..., None].expand(-1, -1, -1, ts.shape[-1]))
    sel_b = torch.gather(sb, 2, idx[..., None].expand(-1, -1, -1, 4))
    sel_tb = torch.gather(tb, 2, idx[..., None].expand(-1, -1, -1, 4))
    l_det = (F.mse_loss(sel_s, sel_t) / (sel_t.pow(2).mean() + 1e-6)
             + F.mse_loss(sel_b, sel_tb) / (sel_tb.pow(2).mean() + 1e-6)) / 2
    l_bg = F.mse_loss(ss, ts) / (ts.pow(2).mean() + 1e-6)
    return l_det + bg_w * l_bg

def build_pair(args):
    from ultralytics import RTDETR
    teacher = RTDETR(args.teacher).model.cuda().eval()
    student = RTDETR(args.teacher).model.cuda().train()
    n = 0
    if "aifi" in args.targets:
        n += patch_rtdetr_aifi(student, mix_softmax=args.mix, kernel=args.kernel,
                               g_init=args.g_init)
    if "dec_self" in args.targets:
        from gdn_patch import GDNAttention
        for mod in student.modules():
            if type(mod).__name__ == "DecoderLayer" and hasattr(mod, "self_attn"):
                sa = mod.self_attn
                mod.self_attn = GDNAttention(sa, num_heads=sa.num_heads,
                                             mix_softmax=args.mix, kernel=args.kernel,
                                             g_init=args.g_init).cuda()
                n += 1
    assert n > 0, "нет целей для замены"
    keep = ["ma."] + (["self_attn."] if "dec_self" in args.targets else [])
    keep += args.unfreeze_extra.split(",") if args.unfreeze_extra else []
    if args.gates_only:
        keep = ["ma.g.", "ma.beta."] + (["self_attn.g.", "self_attn.beta."]
                                        if "dec_self" in args.targets else [])
    n_train = 0
    for name, p in student.named_parameters():
        p.requires_grad = any(s in name for s in keep)
        n_train += int(p.requires_grad)
    for p in teacher.parameters():
        p.requires_grad = False
    student.eval()
    if args.interface == "head":
        student.model[-1].train()
    return teacher, student, n, n_train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=float, default=0.0, help="доля softmax-голов (0..1)")
    ap.add_argument("--kernel", default="gdn", choices=["gdn", "kda"])
    ap.add_argument("--targets", default="aifi", help="aifi | aifi+dec_self")
    ap.add_argument("--teacher", default=str(HERE / "rtdetr-l.pt"),
                    help="веса учителя (после дообучения – runs/teacher_ft_visdrone/weights/best.pt)")
    ap.add_argument("--interface", default="aifi", choices=["aifi", "head"],
                    help="цель согласия: выход AIFI (по умолч.) | raw-выход головы")
    ap.add_argument("--head-pairing", default="index_full",
                    choices=["index_full", "index_monly", "random", "hungarian"],
                    help="режим сопоставления при head-интерфейсе (лестница "
                         "выравнивания: index_monly/random/hungarian при bg_w=0)")
    ap.add_argument("--head-match", action="store_true",
                    help="алиас --head-pairing hungarian (обратная совместимость)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--topk", type=int, default=30, help="запросов учителя в l_det")
    ap.add_argument("--bg-w", type=float, default=0.1, help="вес фонового MSE")
    ap.add_argument("--gates-only", action="store_true",
                    help="морозить скопированные проекции, учить только гейты g/beta")
    ap.add_argument("--g-init", type=float, default=4.0,
                    help="инициализация гейта decay: g=logσ(g_init) на токен")
    ap.add_argument("--limit", type=int, default=1000, help="кадров на эпоху")
    ap.add_argument("--unfreeze-extra", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--data-root", default=str(DATA),
                    help="корень датасета с images/train (по умолчанию VisDrone)")
    ap.add_argument("--seed", type=int, default=1, help="затравка RNG (порядок shuffle)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    import random
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    name = args.name or f"mix{args.mix}_{args.kernel}_{args.targets}_{args.imgsz}"
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    teacher, student, n_swap, n_train = build_pair(args)
    log(out, {"ev": "setup", "swaps": n_swap, "trainable": n_train, "vars": vars(args)})

    ds = RawImages(Path(args.data_root) / "images" / "train", args.imgsz, args.limit)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    start_epoch = 0
    ckpt = out / "student.pt"
    if args.resume and ckpt.exists():
        st = torch.load(ckpt, map_location="cuda", weights_only=False)
        student.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_epoch = st["epoch"] + 1
        log(out, {"ev": "resume", "epoch": start_epoch})

    t_store, s_store = {"teacher": True}, {"teacher": False}
    if args.interface == "aifi":
        find_aifi(teacher).register_forward_hook(aifi_output_hook(t_store))
        find_aifi(student).register_forward_hook(aifi_output_hook(s_store))
    else:
        student.model[-1].register_forward_hook(head_output_hook(s_store))
        teacher.model[-1].register_forward_hook(head_output_hook(t_store))

    scaler = torch.GradScaler("cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(dl) // args.accum)
    for ep in range(start_epoch, args.epochs):
        t0, tot, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, img in enumerate(dl):
            img = img.cuda(non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                teacher(img)
            with torch.autocast("cuda", dtype=torch.float16):
                student(img)
            if args.interface == "aifi":
                so, to = s_store["y"], t_store["y"]
                loss = F.mse_loss(so, to) / (to.pow(2).mean() + 1e-6)
            else:
                sb, ss = s_store["y"]
                tb, ts = t_store["y"]
                loss = detection_aware_loss(sb, ss, tb, ts, topk=args.topk, bg_w=args.bg_w,
                                            pairing=("hungarian" if args.head_match and
                                                     args.head_pairing == "index_full"
                                                     else args.head_pairing))
            scaler.scale(loss / args.accum).backward()
            if (it + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1
            torch.cuda.reset_peak_memory_stats()
            if (it + 1) % 50 == 0:
                log(out, {"ev": "step", "epoch": ep, "it": it + 1, "loss": round(tot / nb, 5),
                          "lr": round(sched.get_last_lr()[0], 7),
                          "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        torch.save({"model": student.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "args": vars(args)}, ckpt)
        log(out, {"ev": "epoch", "epoch": ep, "loss": round(tot / max(nb, 1), 5),
                  "sec": round(time.time() - t0, 1)})
    log(out, {"ev": "done"})


if __name__ == "__main__":
    main()
