import torch, torch.nn.functional as F
dev = torch.device('cuda:0')
p = torch.cuda.get_device_properties(dev)
print(f"GPU: {p.name}  arch={p.gcnArchName if hasattr(p,'gcnArchName') else '?'}  mem={p.total_memory/2**30:.1f}GB")
print("bf16 supported:", torch.cuda.is_bf16_supported())

q = torch.randn(1, 8, 1024, 64, device=dev, dtype=torch.float16)
for name in ["flash", "mem_efficient", "math"]:
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        be = {"flash": SDPBackend.FLASH_ATTENTION, "mem_efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}[name]
        with sdpa_kernel(be):
            o = F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        print(f"SDPA {name}: OK")
    except Exception as e:
        print(f"SDPA {name}: FAIL ({type(e).__name__}: {str(e)[:100]})")

try:
    from flash_attn import flash_attn_func
    o = flash_attn_func(q.transpose(1,2), q.transpose(1,2), q.transpose(1,2))
    torch.cuda.synchronize(); print("flash_attn pkg: OK")
except Exception as e:
    print(f"flash_attn pkg: FAIL ({type(e).__name__}: {str(e)[:120]})")

try:
    import triton, triton.language as tl
    @triton.jit
    def add_k(x, y, n, B: tl.constexpr):
        i = tl.program_id(0)*B + tl.arange(0, B)
        m = i < n
        tl.store(y+i, tl.load(x+i, mask=m)+1.0, mask=m)
    x = torch.randn(1<<20, device=dev); y = torch.empty_like(x)
    add_k[(1024,)](x, y, x.numel(), B=1024)
    torch.cuda.synchronize(); print("Triton basic: OK")
except Exception as e:
    print(f"Triton basic: FAIL ({type(e).__name__}: {str(e)[:120]})")

try:
    import triton, triton.language as tl
    @triton.jit
    def mm_k(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm*BM + tl.arange(0, BM); rn = pn*BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            av = tl.load(a + rm[:,None]*K + rk[None,:])
            bv = tl.load(b + rk[:,None]*N + rn[None,:])
            acc += tl.dot(av, bv)
        tl.store(c + rm[:,None]*N + rn[None,:], acc.to(tl.float16))
    M=N=K=1024
    a = torch.randn(M,K,device=dev,dtype=torch.float16); b = torch.randn(K,N,device=dev,dtype=torch.float16)
    c = torch.empty(M,N,device=dev,dtype=torch.float16)
    mm_k[(M//64, N//64)](a,b,c,M,N,K,BM=64,BN=64,BK=64)
    torch.cuda.synchronize()
    err = (c.float() - (a.float()@b.float())).abs().max().item()
    print(f"Triton tl.dot fp16: OK (max err {err:.3f})")
except Exception as e:
    print(f"Triton tl.dot fp16: FAIL ({type(e).__name__}: {str(e)[:150]})")
