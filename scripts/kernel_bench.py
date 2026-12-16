"""Т1.6: микробенч AIFI-операторов на gfx906 – разделяем FLOP-bound и kernel-bound.

math-SDPA (то, что доступно на gfx906: без flash/mem-efficient) против chunk и
fused-recurrent GDN-ядер при N токенов = 400 (P5@640), 1600 (P5@1280), 6400.
Теория: SDPA ~ 4·h·N²·d FLOP (квадратично), GDN ~ 4·h·N·d² (линейно, d=32).
Вывод: мс/оператор и теоретические GFLOP/s – показывает, что при N≤1600
квадратичный softmax дешёв, а линейное ядро упирается в эффективность скана.

Запуск: HIP_VISIBLE_DEVICES=1 python scripts/kernel_bench.py
"""
from __future__ import annotations
import json, math, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

H, D = 8, 32
G0 = math.log(1 / (1 + math.exp(-4.0)))

def bench(fn, iters=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "kernel_bench.jsonl"))
    args = ap.parse_args()
    dev = torch.cuda.get_device_name(0)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sdpa_guard import attn_variants
    variants = attn_variants()
    rows = []
    for N in (400, 1600, 6400):
        q = torch.randn(1, N, H, D, device="cuda", dtype=torch.float16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        g = torch.full((1, N, H), G0, device="cuda", dtype=torch.float32)
        beta = torch.full((1, N, H), 0.881, device="cuda", dtype=torch.float32)
        f_chunk = lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=beta,
                                                 scale=D**-0.5, use_qk_l2norm_in_kernel=True)
        f_recur = lambda: fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta,
                                                           scale=D**-0.5, use_qk_l2norm_in_kernel=True)
        ms_chunk, ms_recur = bench(f_chunk), bench(f_recur)
        gf_sdpa = 4 * H * N * N * D / 1e9
        gf_gdn = 4 * H * N * D * D / 1e9
        row = {"N": N}
        for name, fn in variants.items():
            ms = bench(lambda: fn(q, k, v))
            row[f"{name}_ms"] = round(ms, 2)
            row[f"{name}_GFLOPs"] = round(gf_sdpa / (ms / 1000), 1)
        row.update({"chunk_ms": round(ms_chunk, 2), "chunk_GFLOPs": round(gf_gdn / (ms_chunk / 1000), 1),
                    "recurrent_ms": round(ms_recur, 2), "recurrent_GFLOPs": round(gf_gdn / (ms_recur / 1000), 1)})
        rows.append(row)
        print(rows[-1], flush=True)
    for r in rows:
        r["device"] = dev
    out = Path(args.out)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

if __name__ == "__main__":
    main()
