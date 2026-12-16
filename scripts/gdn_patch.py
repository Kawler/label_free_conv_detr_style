"""Общий код конвертации softmax-внимания RT-DETR в GDN/гибрид.

Используется smoke_aifi_gdn.py и distill_aifi.py. Заменили класс в одном месте
– обе фазы видят одно поведение (важно для воспроизводимости сетки).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

import os as _os
import sdpa_guard as _guard
if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 11:
    _guard.install(_os.environ.get("SDPA_MODE", "math"))
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.kda import chunk_kda

class GDNAttention(nn.Module):
    """Drop-in замена nn.MultiheadAttention (вызов как в AIFI.forward_post:
    ma(q, k, value=src, attn_mask=..., key_padding_mask=...) -> (out, None)).
    q/k/v [B, L, E]; q,k из query/key (с pos-эмбеддингом), v из value.
    q/k/v-проекции и out_proj копируются из учителя; гейты g/beta – новые.

    mix_softmax – доля голов, остающихся точным softmax-вниманием (гибрид
    внутри слоя, «head-mix»). mix=1 эквивалентен учителю, mix=0 – чистый GDN.
    kernel: 'gdn' (Gated DeltaNet) или 'kda' (Kimi Delta Attention)."""

    def __init__(self, teacher: nn.MultiheadAttention, num_heads: int = 8,
                 mix_softmax: float = 0.0, kernel: str = "gdn", g_init: float = 4.0):
        super().__init__()
        E = teacher.embed_dim
        self.h, self.d = num_heads, E // num_heads
        self.mix = float(mix_softmax)
        self.n_sm = int(round(self.h * self.mix))
        self.n_lin = self.h - self.n_sm
        self.kernel = kernel
        w, b = teacher.in_proj_weight.detach(), teacher.in_proj_bias.detach()
        self.q_p = nn.Linear(E, E); self.k_p = nn.Linear(E, E); self.v_p = nn.Linear(E, E)
        with torch.no_grad():
            for i, mod in enumerate((self.q_p, self.k_p, self.v_p)):
                mod.weight.copy_(w[i * E:(i + 1) * E]); mod.bias.copy_(b[i * E:(i + 1) * E])
        self.out_proj = nn.Linear(E, E)
        with torch.no_grad():
            self.out_proj.weight.copy_(teacher.out_proj.weight.detach())
            self.out_proj.bias.copy_(teacher.out_proj.bias.detach())
        if self.n_lin:
            gdim = self.h * self.d if kernel == "kda" else self.h
            self.g = nn.Linear(E, gdim)
            self.beta = nn.Linear(E, self.h)
            with torch.no_grad():
                nn.init.zeros_(self.g.weight); self.g.bias.fill_(g_init)
                nn.init.zeros_(self.beta.weight); self.beta.bias.fill_(2.0)
        self.stream = False
        self.state = None

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, **kw):
        B, L, E = value.shape
        q = self.q_p(query).view(B, L, self.h, self.d)
        k = self.k_p(key).view(B, L, self.h, self.d)
        v = self.v_p(value).view(B, L, self.h, self.d)
        outs = []
        if self.n_lin:
            q1, k1, v1 = q[:, :, :self.n_lin], k[:, :, :self.n_lin], v[:, :, :self.n_lin]
            g = F.logsigmoid(self.g(value)).float()
            if self.kernel == "kda":
                g = g.view(B, L, self.h, self.d)[:, :, :self.n_lin]
            else:
                g = g[:, :, :self.n_lin]
            beta = self.beta(value).sigmoid().float()[:, :, :self.n_lin]
            if self.stream and self.kernel == "gdn" and getattr(self, "chunk_stream", False):
                o1, s = chunk_gated_delta_rule(
                    q1, k1, v1, g=g, beta=beta, scale=self.d**-0.5,
                    initial_state=self.state.to(q1.dtype) if self.state is not None else None,
                    output_final_state=True, use_qk_l2norm_in_kernel=True)
                self.state = s.float()
            elif self.stream and self.kernel == "gdn":
                o1, s = fused_recurrent_gated_delta_rule(
                    q1, k1, v1, g=g, beta=beta, scale=self.d**-0.5,
                    initial_state=self.state.to(q1.dtype) if self.state is not None else None,
                    output_final_state=True, use_qk_l2norm_in_kernel=True)
                self.state = s.float()
            else:
                fn = chunk_gated_delta_rule if self.kernel == "gdn" else chunk_kda
                rev = getattr(self, "scan_reverse", False)
                if rev:
                    q1, k1, v1 = (t.flip(1) for t in (q1, k1, v1))
                    g, beta = g.flip(1), beta.flip(1)
                o1, _ = fn(q1, k1, v1, g=g, beta=beta, scale=self.d**-0.5,
                           use_qk_l2norm_in_kernel=True)
                if rev:
                    o1 = o1.flip(1)
            outs.append(o1)
        if self.n_sm:
            q2, k2, v2 = (t[:, :, self.n_lin:] for t in (q, k, v))
            o2 = F.scaled_dot_product_attention(q2.transpose(1, 2), k2.transpose(1, 2),
                                                v2.transpose(1, 2)).transpose(1, 2)
            outs.append(o2)
        o = torch.cat(outs, dim=2).reshape(B, L, E)
        return self.out_proj(o), None

def patch_rtdetr_aifi(model: nn.Module, num_heads: int = 8, mix_softmax: float = 0.0,
                      kernel: str = "gdn", g_init: float = 4.0) -> int:
    """Меняет ma у AIFI-слоёв на GDNAttention. Возвращает число замен."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "AIFI" and hasattr(mod, "ma"):
            dev = next(mod.ma.parameters()).device
            mod.ma = GDNAttention(mod.ma, num_heads=num_heads,
                                  mix_softmax=mix_softmax, kernel=kernel, g_init=g_init).to(dev)
            n += 1
    return n

def set_stream(model: nn.Module, on: bool):
    """Включить/выключить стриминг видео во всех GDNAttention (со сбросом состояния)."""
    for mod in model.modules():
        if isinstance(mod, GDNAttention):
            mod.stream = on
            mod.state = None

def freeze_all_but(model: nn.Module, keep_substr: tuple[str, ...]) -> int:
    """Заморозить всё, кроме параметров, чьи имена содержат keep_substr.
    Возвращает число размороженных параметров."""
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad = any(s in name for s in keep_substr)
        n += int(p.requires_grad)
    return n
