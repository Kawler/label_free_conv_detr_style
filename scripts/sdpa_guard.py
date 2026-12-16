"""обход сломанного нативного SDPA в torch 2.16+rocm10.3 на gfx1100.

На 7900 XTX этот сборник падает с hipErrorInvalidImage даже на math-бэкенде, а
AOTriton-ядра flash не собраны («No available kernel»). При этом matmul/softmax
и Triton в целом работают. install() подменяет
torch.nn.functional.scaled_dot_product_attention:
  mode="math" – ручной math (matmul+softmax fp32+matmul): численно близок к
                math-SDPA на VII, для прогонов паритета VII<->XTX;
  mode="flex" – torch.compile(flex_attention) – Triton flash-класс, тот самый
                «flash-богатый» контур границы применимости.
На gfx906 (VII) – no-op, нативный math SDPA как всегда.

Явный импорт нужен только бенчам ядер; все основные скрипты получают guard через
gdn_patch.
"""
from __future__ import annotations
import math
import torch

_ORIG = torch.nn.functional.scaled_dot_product_attention
_INSTALLED = None

def _math_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, enable_gqa=False):
    L, S = query.size(-2), key.size(-2)
    scale = scale or 1.0 / math.sqrt(query.size(-1))
    if enable_gqa:
        rep = key.size(-3) // query.size(-3)
        query = query.repeat_interleave(rep, dim=-3)
    attn = (query.float() @ key.float().transpose(-1, -2)) * scale
    if is_causal:
        causal = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=S - L)
        attn = attn.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        attn = attn + (attn_mask.float() if attn_mask.dtype == torch.bool
                       else attn_mask.float())
    attn = torch.softmax(attn, -1).to(query.dtype)
    if dropout_p:
        attn = torch.nn.functional.dropout(attn, dropout_p)
    return attn @ value

def install(mode: str = "math") -> str:
    """Подменить SDPA, если мы на gfx1100+ и нативный сломан. Возвращает режим."""
    global _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 11:
        _INSTALLED = "native"
        return _INSTALLED
    if mode == "flex":
        from torch.nn.attention.flex_attention import flex_attention
        fn = torch.compile(flex_attention)

        def flex_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                      scale=None, enable_gqa=False):
            assert not is_causal and attn_mask is None, "flex-контур: маски не поддерживаются"
            kw = {} if scale is None else {"scale": scale}
            return fn(query, key, value, **kw)
        torch.nn.functional.scaled_dot_product_attention = flex_sdpa
    else:
        torch.nn.functional.scaled_dot_product_attention = _math_sdpa
    _INSTALLED = mode
    return mode

def native_broken() -> bool:
    """Один аккуратный тест нативного SDPA в отдельном… нет – тут он пачкает
    контекст; вызывать только в сонме-процессе пробы."""
    q = torch.randn(1, 8, 128, 32, device="cuda", dtype=torch.float16)
    try:
        _ORIG(q, q, q)
        torch.cuda.synchronize()
        return False
    except Exception:
        return True

_FLEX = None

def attn_variants() -> dict:
    """Варианты softmax-attention для бенчей: на VII нативный SDPA; на gfx1100+
    ручной math и Triton flex (нативный сломан). Ключи – имена колонок."""
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    if cap < 11:
        return {"sdpa": lambda q, k, v: _ORIG(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))}
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX = torch.compile(flex_attention)
    return {
        "sdpa_math": lambda q, k, v: _math_sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)),
        "sdpa_flex": lambda q, k, v: _FLEX(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)),
    }
