"""Экспорт студента на планшет: ONNX/TFLite не видят fla-кернелы (Triton).
Здесь чистый torch-аналог рекуррентного GDN (те же формулы, что fla
fused_recurrent_gated_delta_rule) + обёртка экспорта full-модели:
  student_ff     – состояние обнуляется на каждом кадре (T шагов развёрнуто)
  student_stream – состояние [B,H,D,D] входит/выходит графа тензорами
Запуск: python3 gdn_export.py --parity   (числа против fla-ядра, GPU)"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn as nn
import torch.nn.functional as F

def recurrent_gdn_torch(q, k, v, g, beta, scale, initial_state=None):
    """q,k,v [B,T,H,D]; g [B,T,H] лог-decay; beta [B,T,H] в (0,1).
    Возвращает (o [B,T,H,D], final_state [B,H,D_k,D_v]). Формулы – gated
    delta rule: S <- exp(g)S; v~ = S^T k; S <- S + k (beta(v - v~))^T;
    o = scale * S^T q; q,k L2-нормируются (как use_qk_l2norm_in_kernel)."""
    B, T, H, D = q.shape
    q = F.normalize(q.float(), dim=-1) * scale
    k = F.normalize(k.float(), dim=-1)
    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32) \
        if initial_state is None else initial_state.float()
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        k_t, v_t = k[:, t], v[:, t].float()
        pred = torch.einsum("bhk,bhkv->bhv", k_t, S)
        v_new = (v_t - pred) * beta[:, t][..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", k_t, v_new)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(outs, 1), S

_CONSTS: dict = {}

def _const(name: str, C: int, ref: torch.Tensor):
    """Маски/главная как закэшированные константы (строятся вне трассировки):
    иначе torch.tril/eye понижаются в STABLEHLO_IOTA, который старые рантаймы
    и мобильные плагины не берут."""
    key = (name, C, ref.device, torch.float32)
    if key not in _CONSTS:
        t = {"tri": torch.ones(C, C).tril(),
             "strict": torch.ones(C, C).tril(-1),
             "eye": torch.eye(C)}[name]
        _CONSTS[key] = t.to(ref.device)
    return _CONSTS[key]

def chunked_gdn_torch(q, k, v, g, beta, scale, initial_state=None, C: int = 16):
    """Точная chunked-форма того же gated delta rule (для экспорта в tflite):
    внутри чанка – пакетные matmul (UT-преобразование: (I+L)^{-1} рядом Неймана,
    L строго нижнетреугольна и нильпотентна – ряд обрывается точно за C-1 шагов),
    между чанками – последовательный проход только по состоянию (nC маленьких
    шагов вместо T пошаговых). Измеренный размер ONNX-графа: 11779 → 3894 узлов
    (3.0x; 1200 Einsum → пакетные MatMul) – развёртка монстр для мобильных
    компиляторов, chunked-форма – кандидат в бортовый экспорт."""
    B, T, H, D = q.shape
    q = F.normalize(q.float(), dim=-1) * scale
    k = F.normalize(k.float(), dim=-1)
    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32) \
        if initial_state is None else initial_state.float()
    nC = (T + C - 1) // C
    pad = nC * C - T
    if pad:
        z = (0, 0, 0, 0) if q.dim() == 4 else (0, 0, 0, 0, 0)
        q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
        g, beta = (F.pad(t, (0, 0, 0, pad)) for t in (g, beta))

    def ch(x):
        return x.view(B, nC, C, H, -1).permute(0, 3, 1, 2, 4)

    Q, K, V = ch(q), ch(k), ch(v)
    Gc, Bc = ch(g).squeeze(-1), ch(beta).squeeze(-1)
    Ac = Gc.cumsum(-1)
    a = Ac.exp()
    Adiff = Ac.unsqueeze(-1) - Ac.unsqueeze(-2)
    tri, strict = _const("tri", C, q), _const("strict", C, q)
    Gm = Adiff.exp().masked_fill(~tri.bool(), 0.0)
    KK = K @ K.transpose(-1, -2)
    L = (Bc.unsqueeze(-1) * KK * Gm).masked_fill(~strict.bool(), 0.0)
    eye = _const("eye", C, q).expand_as(L)
    Ai, P = eye.clone(), eye
    for _ in range(C - 1):
        P = (-L) @ P
        Ai = Ai + P
    outs = []
    for c in range(nC):
        bc, ac = Bc[:, :, c], a[:, :, c]
        kc, qc, vc = K[:, :, c], Q[:, :, c], V[:, :, c]
        rhs = bc.unsqueeze(-1) * (vc - ac.unsqueeze(-1) * (kc @ S))
        vn = Ai[:, :, c] @ rhs
        outs.append(ac.unsqueeze(-1) * (qc @ S) + (Gm[:, :, c] * (qc @ kc.transpose(-1, -2))) @ vn)
        tail = (Ac[:, :, c, -1:] - Ac[:, :, c]).exp().unsqueeze(-1)
        S = Ac[:, :, c, -1].exp()[..., None, None] * S + kc.mul(tail).transpose(-1, -2) @ vn
    o = torch.stack(outs, 2)
    o = o.permute(0, 2, 3, 1, 4).reshape(B, nC * C, H, D)[:, :T]
    return o, S

def parity():
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    torch.manual_seed(0)
    B, T, H, D = 2, 64, 8, 64
    q, k, v = (torch.randn(B, T, H, D, device="cuda") for _ in range(3))
    g = F.logsigmoid(torch.randn(B, T, H, device="cuda") + 4.0)
    beta = torch.randn(B, T, H, device="cuda").sigmoid()
    st0 = torch.randn(B, H, D, D, device="cuda") * 0.1
    o_ref, s_ref = fused_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, scale=D**-0.5, initial_state=st0,
        output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_new, s_new = recurrent_gdn_torch(q, k, v, g, beta, D**-0.5, st0)
    eo = (o_new - o_ref.float()).abs().max().item()
    es = (s_new - s_ref.float()).abs().max().item()
    print(f"max|Δo| = {eo:.2e}, max|ΔS| = {es:.2e} "
          f"(шкала o {o_ref.abs().max():.2f}, S {s_ref.abs().max():.2f})")
    assert eo < 2e-3 and es < 2e-3, "расхождение с fla-ядром"
    print("паритет подтверждён")


_CHUNKED = False

def _pure_forward(self, query, key, value, attn_mask=None, key_padding_mask=None, **kw):
    """GDNAttention.forward без fla: рекуррентный GDN чистым torch.
    Стрим-состояние читается из self._in_state и пишется в self._out_state.
    С _CHUNKED - точная chunked-форма (тот же результат, граф в ~10 раз меньше)."""
    B, L, E = value.shape
    q = self.q_p(query).view(B, L, self.h, self.d)
    k = self.k_p(key).view(B, L, self.h, self.d)
    v = self.v_p(value).view(B, L, self.h, self.d)
    outs = []
    if self.n_lin:
        q1, k1, v1 = q[:, :, :self.n_lin], k[:, :, :self.n_lin], v[:, :, :self.n_lin]
        g = F.logsigmoid(self.g(value)).float()[:, :, :self.n_lin]
        beta = self.beta(value).sigmoid().float()[:, :, :self.n_lin]
        o1, s = (_CHUNKED and chunked_gdn_torch or recurrent_gdn_torch)(
            q1, k1, v1, g, beta, self.d**-0.5, getattr(self, "_in_state", None))
        self._out_state = s
        outs.append(o1.to(v.dtype))
    if self.n_sm:
        q2, k2, v2 = (t[:, :, self.n_lin:] for t in (q, k, v))
        outs.append(F.scaled_dot_product_attention(
            q2.transpose(1, 2), k2.transpose(1, 2),
            v2.transpose(1, 2)).transpose(1, 2))
    o = self.out_proj(torch.cat(outs, dim=2).reshape(B, L, E))
    return o, None

def _patch_dead_topk():
    """Обход LiteRT PR #10485:
    TOPK values без потребителей -> на HTP 'No memHandle provided' на первом
    execute. Патченный _get_decoder_input потребляет values множителем
    (1 + vals*1e-30 == 1 в fp32/fp16; множитель – рантайм-тензор, свёртке не
    подлежит), бит-в-бит на CPU. Без патча хед 8.4.191 мёртвый тензор имеет
    всегда, наивный реэкспорт не помогает."""
    from ultralytics.nn.modules.head import RTDETRDecoder, Detect

    def patched(self, feats, shapes, dn_embed=None, dn_bbox=None):
        bs = feats.shape[0]
        if self.dynamic or self.shapes != shapes:
            self.anchors, self.valid_mask = self._generate_anchors(shapes, feats)
            self.shapes = shapes
        features = self.enc_output(self.valid_mask * feats)
        enc_outputs_scores = self.enc_score_head(features)
        groups = 8 if self.export and self.format == "engine" and not self.dynamic else 1
        k = (torch._shape_as_tensor(enc_outputs_scores)[1].clamp(max=self.num_queries)
             if self.dynamic else min(self.num_queries, enc_outputs_scores.shape[1]))
        vals, topk_ind = Detect._grouped_topk(enc_outputs_scores.max(-1).values, k, groups)
        topk_ind = topk_ind.view(-1)
        batch_ind = (torch.arange(end=bs, dtype=topk_ind.dtype)
                     .unsqueeze(-1).repeat(1, k).view(-1))
        top_k_features = features[batch_ind, topk_ind].view(bs, k, -1)
        top_k_features = top_k_features * (1.0 + vals.unsqueeze(-1) * 1e-30)
        top_k_anchors = self.anchors[:, topk_ind].view(bs, k, -1)
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, k, -1)
        embeddings = (self.tgt_embed.weight[:k].unsqueeze(0).repeat(bs, 1, 1)
                      if self.learnt_init_query else top_k_features)
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)
        return embeddings, refer_bbox, enc_bboxes, enc_scores

    RTDETRDecoder._get_decoder_input = patched

class ExportWrapper(nn.Module):
    """Full-модель со студентскими GDN-слоями, посчитанными чистым torch.
    stream=False: ff (состояние с нуля каждый кадр). stream=True: состояния
    всех GDN-слоев – входы/выходы графа (по одному [B,H,D,D] на слой)."""

    def __init__(self, model, stream=False):
        super().__init__()
        from gdn_patch import GDNAttention
        GDNAttention.forward = _pure_forward
        self.model = model.eval()
        head = self.model.model[-1]
        if hasattr(head, "export"):
            head.export = True
        self.stream = stream
        self.gdns = [m for m in model.modules() if isinstance(m, GDNAttention)]
        if stream:
            assert self.gdns, "в модели нет GDNAttention"

    def forward(self, x, *states):
        for i, m in enumerate(self.gdns):
            m._in_state = states[i] if self.stream else None
        det = self.model(x)
        return (det, *[m._out_state for m in self.gdns]) if self.stream else det

def export(imgsz=640, ckpt="runs/ft6_mix05_full/student.pt",
           teacher="runs/teacher_ft_visdrone/weights/best.pt", out_dir="runs/export",
           as_teacher=False, chunked=False):
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    global _CHUNKED
    _CHUNKED = chunked
    _patch_dead_topk()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, imgsz, imgsz)
    for stream in ((False,) if as_teacher else (False, True)):
        m = RTDETR(teacher).model
        if not as_teacher:
            patch_rtdetr_aifi(m, mix_softmax=0.5, kernel="gdn")
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(st["model"], strict=False)
        w = ExportWrapper(m, stream=stream)
        sfx = "_c" if chunked else ""
        tag = ("student_stream" if stream else "student_ff") + sfx if not as_teacher \
            else "teacher_ff4"
        g0 = w.gdns[0] if stream else None
        args = ([torch.zeros(1, g0.n_lin, g0.d, g0.d)] if stream else [])
        with torch.no_grad():
            torch.onnx.export(w, (x, *args), str(out / f"{tag}.onnx"),
                              input_names=["image"] + (["state_in"] if stream else []),
                              output_names=["detections"] + (["state_out"] if stream else []),
                              dynamo=False, opset_version=17)
        print("готово:", tag)
        import litert_torch
        litert_torch.fx_infra.decomp.add_pre_lower_decomp(
            torch.ops.aten.index_select.default,
            lambda x, dim, index: torch.ops.tfl.gather(x, index.int(), dim))
        with torch.no_grad():
            em = litert_torch.convert(w.eval(), (x, *args))
        em.export(str(out / f"{tag}.tflite"))
        print("tflite готово:", tag)

if __name__ == "__main__":
    if "--parity" in sys.argv:
        parity()
    elif "--teacher" in sys.argv:
        export(as_teacher=True)
    elif "--chunked" in sys.argv:
        export(chunked=True)
    else:
        export()
