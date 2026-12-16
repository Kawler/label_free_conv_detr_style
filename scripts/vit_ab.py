import os, torch, time, warnings; warnings.filterwarnings('ignore')
import torch.nn.functional as F, timm
dev='cuda:0'
print("GPU:", torch.cuda.get_device_properties(0).name)

def train_step(m, B, ckpt=False, iters=4):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    amp = torch.GradScaler('cuda')
    if ckpt:
        from torch.utils.checkpoint import checkpoint
        for blk in m.blocks:
            blk._orig_fwd = blk.forward
            blk.forward = (lambda b: lambda *a, **k: checkpoint(b._orig_fwd, *a, use_reentrant=False, **k))(blk)
    x = torch.randn(B,3,640,640, device=dev); y = torch.randint(0,1000,(B,), device=dev)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = F.cross_entropy(m(x), y)
        amp.scale(loss).backward(); amp.step(opt); amp.update()
    step(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(); t0=time.time()
    for _ in range(iters): step()
    torch.cuda.synchronize()
    dt=(time.time()-t0)/iters
    print(f"  B={B} ckpt={ckpt}: {dt:.2f} s/iter, VRAM peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")

m = timm.create_model('vit_base_patch16_224', pretrained=False, img_size=640).to(dev)
print("A) softmax attention (SDPA math):"); train_step(m, 2); del m; torch.cuda.empty_cache()

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
class GDNAttn(torch.nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.h = num_heads; self.d = dim//num_heads
        self.qkv = torch.nn.Linear(dim, dim*3)
        self.g = torch.nn.Linear(dim, num_heads)
        self.beta = torch.nn.Linear(dim, num_heads)
        self.proj = torch.nn.Linear(dim, dim)
    def forward(self, x, **kw):
        B_,N,C = x.shape
        qkv = self.qkv(x).view(B_,N,3,self.h,self.d)
        q,k,v = qkv.unbind(dim=2)
        g = F.logsigmoid(self.g(x)).float()
        beta = self.beta(x).sigmoid().float()
        o,_ = chunk_gated_delta_rule(q,k,v,g=g,beta=beta,scale=self.d**-0.5,
                                     initial_state=None, output_final_state=False,
                                     use_qk_l2norm_in_kernel=True)
        return self.proj(o.reshape(B_,N,C))

m = timm.create_model('vit_base_patch16_224', pretrained=False, img_size=640).to(dev)
DIM = m.blocks[0].attn.qkv.in_features; H = m.blocks[0].attn.num_heads
for blk in m.blocks:
    blk.attn = GDNAttn(DIM, H).to(dev)
print("B) Gated DeltaNet swap (same geometry):"); train_step(m, 2)
train_step(m, 8)
