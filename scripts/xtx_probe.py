"""пробник 7900 XTX (gfx1100) перед XTX-очередью.

Проверяет: 1) на cuda:0 именно XTX (не VII – иначе всё пойдёт не туда);
2) свободная память > 18 ГБ (LLM-движок должен быть убит);
3) какие SDPA-бэкенды реально работают (flash/mem-efficient/math) – это и есть
   предметная граница применимости из статьи;
4) Triton+fla (chunk/fused GDN) считаются;
5) fp16 matmul скорость (RDNA3 имеет матричные ядра, VII – нет).

Запуск: HIP_VISIBLE_DEVICES=0 python scripts/xtx_probe.py
"""
import sys
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import torch

def main():
    ok = True
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"device: {name} | SM {props.gcnArchName} | {props.total_memory / 2**30:.0f} ГБ")
    if "7900" not in name and "gfx1100" not in props.gcnArchName:
        print("FAIL: это не 7900 XTX – проверь HIP_VISIBLE_DEVICES=0"); ok = False
    free, total = torch.cuda.mem_get_info()
    print(f"свободно: {free / 2**30:.1f} ГБ из {total / 2**30:.0f}")
    if free < 18 * 2**30:
        print("FAIL: <18 ГБ свободно – вероятно, LLM-движок ещё жив "
              "(Strata: serve/server.py + strata-vision-hip; порт 8787)")
        ok = False

    import subprocess
    r = subprocess.run(
        [sys.executable, "-c",
         "import warnings; warnings.filterwarnings('ignore'); import torch;"
         "q = torch.randn(1,8,128,32, device='cuda', dtype=torch.float16);"
         "torch.nn.functional.scaled_dot_product_attention(q,q,q); torch.cuda.synchronize()"],
        capture_output=True, text=True, timeout=300)
    print("нативный SDPA:", "работает" if r.returncode == 0 else "СЛОМАН (ожидаемо для rocm10.3 nightly)")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sdpa_guard
    q = torch.randn(1, 8, 512, 32, device="cuda", dtype=torch.float16)
    sdpa_guard.install("math")
    try:
        o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        print("guard math SDPA: ок")
    except Exception as e:
        print(f"FAIL guard math: {e}"); ok = False
    try:
        vs = sdpa_guard.attn_variants()
        o = vs["sdpa_flex"](q.transpose(1, 2).contiguous(), q.transpose(1, 2).contiguous(),
                            q.transpose(1, 2).contiguous())
        torch.cuda.synchronize()
        print("Triton flex_attention: ок (flash-класс доступен)")
    except Exception as e:
        print(f"Triton flex_attention: НЕ РАБОТАЕТ ({type(e).__name__}) – math-контур всё равно годен")

    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        q = torch.randn(1, 128, 8, 32, device="cuda", dtype=torch.float16)
        g = torch.full((1, 128, 8), -0.02, device="cuda")
        b = torch.full((1, 128, 8), 0.9, device="cuda")
        chunk_gated_delta_rule(q, q, q, g=g, beta=b, scale=32 ** -0.5, use_qk_l2norm_in_kernel=True)
        fused_recurrent_gated_delta_rule(q, q, q, g=g, beta=b, scale=32 ** -0.5, use_qk_l2norm_in_kernel=True)
        print("fla chunk+fused: ок")
    except Exception as e:
        print(f"FAIL fla/Triton: {type(e).__name__}: {e}"); ok = False

    a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()
    import time
    t0 = time.time()
    for _ in range(10):
        a @ a
    torch.cuda.synchronize()
    tf = 2 * 8192 ** 3 * 10 / (time.time() - t0) / 1e12
    print(f"fp16 matmul: {tf:.1f} TFLOPS")

    print("PROBE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
