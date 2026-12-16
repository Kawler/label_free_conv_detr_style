"""масштабирование softmax-внимания против линейного на разрешениях видеонаблюдения.

Квадратичное внимание растёт как N^2 (N = токенов AIFI = (W/32)(H/32)), линейное –
как N. Точки: 640 (N=400), 1280 (1600), 1920 (3600), 4K-кадр (8040). Отдельно
буфер K=8 (полный softmax по 8N токенов) – на 4K должен не влезть в 16 ГБ, и это
сам по себе результат для статьи про видеонаблюдение. Плюс cross-attention
декодера: 300 запросов против ключей трёх масштабов (8.4k @640 … 170k @4K).

Запуск на VII: HIP_VISIBLE_DEVICES=1 python scripts/attn_scaling_bench.py
(тот же скрипт потом прогоняется на XTX – там ожидается другой SDPA-контур из-за
flash/mem-efficient бэкендов)
"""
from __future__ import annotations
import json, math, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

H, D = 8, 32
G0 = math.log(1 / (1 + math.exp(-4.0)))

def bench(fn, iters=5, warm=2):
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
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "attn_scaling.jsonl"))
    args = ap.parse_args()
    dev = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory // 2**30
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sdpa_guard import attn_variants
    variants = attn_variants()
    out = []
    for tag, N in (("640", 400), ("1280", 1600), ("1920", 3600), ("4K", 8040)):
        q = torch.randn(1, N, H, D, device="cuda", dtype=torch.float16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        g = torch.full((1, N, H), G0, device="cuda")
        beta = torch.full((1, N, H), 0.881, device="cuda")
        r = {"op": "self_attn", "res": tag, "N": N}
        for name, fn in variants.items():
            ms = bench(lambda: fn(q, k, v))
            r[f"{name}_ms"] = round(ms, 1)
            r[f"{name}_tflops"] = round(4 * H * N * N * D / 1e9 / (ms / 1000), 2)
        ms = bench(lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=beta, scale=D**-0.5,
                                                  use_qk_l2norm_in_kernel=True))
        r["gdn_chunk_ms"] = round(ms, 1)
        ms = bench(lambda: fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, scale=D**-0.5,
                                                            use_qk_l2norm_in_kernel=True),
                   iters=3, warm=1)
        r["gdn_stream_ms"] = round(ms, 1)
        N8 = 8 * N
        q8 = torch.randn(1, N8, H, D, device="cuda", dtype=torch.float16)
        k8, v8 = torch.randn_like(q8), torch.randn_like(q8)
        for name, fn in variants.items():
            try:
                ms = bench(lambda: fn(q8, k8, v8), iters=2, warm=1)
                r[f"buf8_{name}_ms"] = round(ms, 1)
            except torch.cuda.OutOfMemoryError:
                r[f"buf8_{name}_ms"] = f"OOM>{vram}GB"
                torch.cuda.empty_cache()
        del q8, k8, v8
        torch.cuda.empty_cache()
        out.append(r); print(r, flush=True)
        del q, k, v, g, beta
        torch.cuda.empty_cache()
    for tag, K in (("640", 8400), ("1920", 42600), ("4K", 170160)):
        q = torch.randn(1, 300, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn(1, K, H, D, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        r = {"op": "cross_attn", "res": tag, "kv": K}
        for name, fn in variants.items():
            ms = bench(lambda: fn(q, k, v), iters=3, warm=1)
            r[f"{name}_ms"] = round(ms, 1)
            r[f"{name}_tflops"] = round(4 * H * 300 * K * D / 1e9 / (ms / 1000), 2)
        out.append(r); print(r, flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    p = Path(args.out)
    with open(p, "w") as f:
        for r in out:
            r["device"] = dev
            f.write(json.dumps(r) + "\n")

if __name__ == "__main__":
    main()
