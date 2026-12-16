import torch, time, warnings; warnings.filterwarnings('ignore')
import torch.nn.functional as F
dev='cuda:0'
print("GPU:", torch.cuda.get_device_properties(0).name)
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.kda import chunk_kda
from fla.ops.gla import chunk_gla
from fla.ops.linear_attn import chunk_linear_attn

def bench(fn,it=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.time()-t0)/it*1000

B,H,D = 4,8,128
for T in [1024, 4096]:
    print(f"\n--- B={B} H={H} D={D} T={T} (fp16, fwd+bwd) ---")
    q = torch.randn(B,T,H,D,device=dev,dtype=torch.float16,requires_grad=True)
    k = torch.randn(B,T,H,D,device=dev,dtype=torch.float16,requires_grad=True)
    v = torch.randn(B,T,H,D,device=dev,dtype=torch.float16,requires_grad=True)
    gd = torch.zeros(B,T,H,D,device=dev,dtype=torch.float16).fill_(-0.1).requires_grad_()
    gh = torch.zeros(B,T,H,device=dev,dtype=torch.float16).fill_(-0.1).requires_grad_()
    beta = torch.rand(B,T,H,device=dev,dtype=torch.float16).sigmoid().requires_grad_()
    def run(fn):
        def step():
            o = fn()[0] if isinstance(fn(),tuple) else fn()
            o.square().mean().backward()
            for t in (q,k,v,gd,gh,beta):
                if t.grad is not None: t.grad=None
        return bench(step)
    tests = {
      'softmax (SDPA math)': lambda: F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2),
      'linear_attn':         lambda: chunk_linear_attn(q,k,v),
      'GatedDeltaNet':       lambda: chunk_gated_delta_rule(q,k,v,g=gh,beta=beta,scale=D**-0.5),
      'GLA':                 lambda: chunk_gla(q,k,v,g=gd),
      'KDA':                 lambda: chunk_kda(q,k,v,g=gd,beta=beta,scale=D**-0.5),
    }
    for name,fn in tests.items():
        try: print(f"{name:22s} {run(fn):8.1f} ms")
        except Exception as e: print(f"{name:22s} FAIL {type(e).__name__}: {str(e)[:90]}")
    print(f"VRAM peak: {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    torch.cuda.reset_peak_memory_stats()
