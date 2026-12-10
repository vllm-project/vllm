# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--monokernel` on a TP8 deployment: one FlyDSL launch a decoder layer.

The launch of layer L runs layer L's post-attention boundary, router, pooler,
top-8, local MXFP4 experts, the all-reduce of the routes, the post-expert
finalize and the unpooler, then layer L+1's input norm, QKV, QK-norm, RoPE,
FP8 KV insert, attention, o-norm / gate, o_proj and its all-reduce. All-reduces
run inside the launch over IPC peer buffers; a wait on a peer is bounded and
leaves a record in the health words that `poll_health` reads.

Layer map of a fused verify step (one request, 8 rows; layers 0 and 61 hold
BF16 experts):
  layer 0 to its route rows (route kernels) -> one launch: layer 0's tail and
  layer 1's attention -> launches of layers 1..60 -> layer 61's FFN stock.

Weights: the pooler, unpooler and QKV weights are repacked in place at attach
(no second copy); their stock path (prefill, other steps) runs on a temporary
unpacked copy (`_StockOnRepacked`). Every rank decides from rank-invariant
inputs only, and attach agrees the verdict over the TP group, because the
launches wait for each other.
"""

from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

from .peer import PeerBuffer

logger = init_logger(__name__)

ROWS, HID, PH, NE, TOPK, NQ, NKV, HD = 8, 8192, 4096, 256, 8, 16, 2, 64
NQKV = 2 * (NQ + NKV) * HD
FUSED = range(1, 61)  # layers whose MXFP4 experts run in a launch
KV_BLOCKS = (16, 32)
# The attention stages <= 65536 page ids a request: block 32 covers 2M keys.
MAX_KEYS_PER_BLOCK = 65536
# Payload buffers whose launch-start content the protocol never reads: the
# layer-1 launch may alias them from the layer launches' workspace.
L1_SHARED = ("PQ", "STT", "STD", "OD", "qkvd", "dbg")
HEALTH_POLL_INTERVAL = 64
_CONFIG = {
    "hidden_size": 8192,
    "moe_hidden_size": 4096,
    "moe_intermediate_size": 4096,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "head_dim": 64,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "num_hidden_layers": 62,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "sliding_window": 2048,
}


def _kernels() -> SimpleNamespace:
    from . import _ensure_writable_flydsl_cache

    _ensure_writable_flydsl_cache()
    from .kernels.fused_layer import (
        bf16_routes,
        layer,
        phase_a,
        phase_b_slabs,
    )

    return SimpleNamespace(
        phase_a=phase_a,
        slabs=phase_b_slabs,
        layer=layer,
        routes=bf16_routes,
    )


# ------------------------------------------------------------ weight layouts
def _pool_pack(K, w):
    a = K.phase_a
    return (
        w.view(32, 8, 16, 8, a.CH, a.KC)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(PH, HID)
    )


def _pool_unpack(K, r):
    a = K.phase_a
    return r.view(32, 8, 8, a.CH, 16, a.KC).permute(0, 2, 4, 1, 3, 5).reshape(PH, HID)


def _unpool_pack(rank, w):
    """The rank's own 1024 rows first, in the sharded unpooler's slab order."""
    own = w[1024 * rank : 1024 * (rank + 1)]
    own = own.view(64, 16, 4, 8, 4, 4, 8).permute(0, 2, 3, 4, 5, 1, 6).reshape(1024, PH)
    return torch.cat([own, w[: 1024 * rank], w[1024 * (rank + 1) :]]).contiguous()


def _unpool_unpack(rank, r):
    own = r[:1024].view(64, 4, 8, 4, 4, 16, 8).permute(0, 5, 1, 2, 3, 4, 6)
    own = own.reshape(1024, PH)
    return torch.cat([r[1024 : 1024 * (rank + 1)], own, r[1024 * (rank + 1) :]])


def _gdense_inverse(K):
    """Slab index map of the QKV weight layout (`phase_b_slabs.repack_w`)."""
    s, kr = K.slabs, 16
    src, dst = [], []
    for g in range(s.TG):
        for k in range(kr):
            for w in range(s.TPG):
                src.append(s.tile_of(g, w) * kr + k)
                dst.append(s.slab_pos("gdense", g, k, w))
    inv = torch.empty(len(src), dtype=torch.long)
    inv[torch.tensor(src)] = torch.tensor(dst)
    return inv


def _qkv_unpack(inv, r):
    ks = HID // 16
    t = r.view(-1, 16, ks).index_select(0, inv)
    return t.view(NQKV // 16, 16, 16, ks).permute(0, 2, 1, 3).reshape(NQKV, HID)


class _StockOnRepacked:
    """quant_method of a linear whose weight was repacked in place: the stock
    path runs the original method on a temporary unpacked copy."""

    def __init__(self, base, unpack):
        self.base, self.unpack = base, unpack

    def apply(self, layer, x, bias=None):
        return self.base.apply(
            SimpleNamespace(weight=self.unpack(layer.weight)), x, bias
        )

    def __getattr__(self, name):
        return getattr(self.base, name)


def _repack(linear, pack, unpack) -> int:
    p = linear.weight
    new = pack(p.data)
    assert new.shape == p.data.shape and new.dtype == p.data.dtype
    p.data.copy_(new)
    del new
    linear.quant_method = _StockOnRepacked(linear.quant_method, unpack)
    return p.numel() * p.element_size()


# ----------------------------------------------------------- IPC peer buffer
class _Sizing:
    """Bump allocator of the peer regions (4-KB aligned, health area first);
    without a buffer it only sizes them."""

    def __init__(self, health_bytes):
        self.top = health_bytes
        self.limit: int | None = None

    def alloc_dwords(self, n):
        off = (self.top + 4095) // 4096 * 4096
        self.top = off + 4 * n
        assert self.limit is None or self.top <= self.limit, (self.top, self.limit)
        return off // 4


class _Peer(PeerBuffer, _Sizing):
    """The kernels' peer buffer: all ones (the sentinel) past the zeroed
    health area."""

    def __init__(self, nbytes, group, health_bytes):
        _Sizing.__init__(self, health_bytes)
        self.limit = nbytes
        PeerBuffer.__init__(self, nbytes, group)
        assert self.local is not None
        self.lib.cudaMemset(self.local, 0xFF, nbytes)
        self.lib.cudaMemset(self.local, 0, health_bytes)
        self.lib.cudaDeviceSynchronize()
        dist.barrier(group=group)

    @property
    def ptrs(self):
        return self.pointers

    def view(self, nwords, dev):
        """int32 view of the first `nwords` words (health word = word 0)."""
        ptr = self.pointers[self.rank]

        class _CAI:
            __cuda_array_interface__ = {
                "shape": (nwords,),
                "typestr": "<i4",
                "data": (ptr, False),
                "version": 2,
            }

        return torch.as_tensor(_CAI(), device=dev)


def _tensor_bytes(obj) -> int:
    seen, n = set(), 0
    for v in vars(obj).values():
        if isinstance(v, torch.Tensor) and v.is_cuda and v.data_ptr() not in seen:
            seen.add(v.data_ptr())
            n += v.numel() * v.element_size()
    return n


# ------------------------------------------------------------------ refusals
def _norm_ok(norm, *, weight, before, eps, size):
    if weight != bool(norm.has_weight) or abs(norm.variance_epsilon - eps) > 1e-12:
        return False
    if not weight:
        return True
    return (
        bool(norm.applies_weight_before_norm) == before
        and norm.fused_gain_center == 1.0
        and norm.variance_size_override is None
        and norm.weight.dtype == torch.bfloat16
        and tuple(norm.weight.shape) == (size,)
        and norm.weight.is_contiguous()
    )


def _gate_ok(conn):
    from vllm.models.muse_spark.common.layers import (
        MuseSparkNormPreservingResidualConnection as Gate,
    )

    return (
        isinstance(conn, Gate)
        and getattr(conn, "_coefficients_ready", False)
        and all(
            isinstance(t, torch.Tensor)
            and t.dtype == torch.float32
            and t.numel() == HID
            and t.is_contiguous()
            for t in (conn.alpha, conn.beta)
        )
    )


def _bf16(t, shape):
    return t.dtype == torch.bfloat16 and tuple(t.shape) == shape and t.is_contiguous()


def _plain_linear(linear, shape):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    return (
        _bf16(linear.weight, shape)
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and getattr(linear, "bias", None) is None
    )


def _experts(layer):
    return getattr(getattr(layer.feed_forward, "experts", None), "routed_experts", None)


def _post_expert_ok(moe):
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

    post = moe.post_expert_norm
    return isinstance(post, MuseSparkRMSNormWithInputScale) and _norm_ok(
        post, weight=True, before=True, eps=1e-8, size=PH
    )


def _moe_refusal(layer) -> str | None:
    """Layer L's half of a launch: post-attention boundary .. experts."""
    from ..muse_moe_runner import MuseSparkQuarkOCPMXFusedMoE

    moe, ex = layer.feed_forward, _experts(layer)
    router = moe.router.weight
    checks = (
        (getattr(layer, "is_moe_layer", False), "dense FFN"),
        (
            _norm_ok(
                layer.post_attn_norm, weight=False, before=False, eps=1e-8, size=HID
            ),
            "post_attn_norm",
        ),
        (_gate_ok(layer.add_attn), "add_attn coefficients"),
        (
            _norm_ok(layer.pre_ffn_norm, weight=True, before=False, eps=1e-5, size=HID),
            "pre_ffn_norm",
        ),
        (
            router.dtype == torch.float32
            and tuple(router.shape) == (NE, HID)
            and router.is_contiguous(),
            "router weight",
        ),
        (
            moe.router_output_multiplier is None
            or getattr(moe, "_router_multiplier_folded", False),
            "router fold",
        ),
        (
            moe.expert_bias.dtype == torch.float32 and moe.expert_bias.numel() == NE,
            "expert bias",
        ),
        (
            moe.top_k == TOPK
            and moe.num_experts == NE
            and not moe.is_sequence_parallel,
            "MoE TP",
        ),
        (_plain_linear(moe.pooler, (PH, HID)), "pooler"),
        (
            moe.pre_expert_norm is not None
            and _norm_ok(
                moe.pre_expert_norm, weight=True, before=False, eps=1e-5, size=PH
            ),
            "pre_expert_norm",
        ),
        (
            ex is not None
            and isinstance(
                getattr(ex, "quant_method", None), MuseSparkQuarkOCPMXFusedMoE
            ),
            "experts not MXFP4 W4A4",
        ),
    )
    for ok, why in checks:
        if not ok:
            return why
    for name, shape in (
        ("w13_weight", (NE, 1024, PH // 2)),
        ("w13_weight_scale", (NE, 1024, PH // 32)),
        ("w2_weight", (NE, PH, 256)),
        ("w2_weight_scale", (NE, PH, 16)),
    ):
        t = getattr(ex, name, None)
        if t is None or tuple(t.shape) != shape or t.element_size() != 1:
            return f"experts {name}"
        if not t.is_contiguous():
            return f"experts {name}"
    if not (
        getattr(ex.w13_weight, "is_shuffled", False)
        and getattr(ex.w2_weight, "is_shuffled", False)
    ):
        return "experts not shuffled"
    return None if _post_expert_ok(moe) else "post_expert_norm"


def _attn_kind(attn):
    """'swa' (window 2048) / 'full' / None."""
    win = getattr(getattr(attn.attn, "impl", None), "sliding_window", None)
    if win == (2047, 0):
        return "swa"
    if win in (None, (-1, -1)):
        return "full"
    return None


def _attn_refusal(layer, prev) -> str | None:
    """Layer `layer`'s half of a launch: unpooler of `prev` .. o_proj."""
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

    attn, moe = layer.self_attn, prev.feed_forward
    rope = attn.rotary_emb
    backend = getattr(getattr(attn.attn, "attn_backend", None), "__name__", None)
    al = attn.attn
    checks = (
        (
            attn.use_qk_norm
            and attn.use_o_norm
            and attn.use_o_gate
            and attn.fuse_o_norm_gate
            and attn.fused_qk_norm_rope_kv_insert
            and not attn.use_attn_temperature_tuning,
            "attention options",
        ),
        (backend == "AiterFlashAttentionBackend", f"attention backend {backend}"),
        (_attn_kind(attn) is not None, "sliding window"),
        ((attn.num_heads, attn.num_kv_heads, attn.head_dim) == (NQ, NKV, HD), "heads"),
        (abs(attn.rms_norm_eps - 1e-5) < 1e-12, "QK / o norm eps"),
        (_plain_linear(attn.qkv_proj, (NQKV, HID)), "qkv_proj"),
        (
            _bf16(attn.o_proj.weight, (HID, NQ * HD)) and attn.o_proj.bias is None,
            "o_proj",
        ),
        (
            rope is None
            or (
                rope.cos_sin_cache.dtype == torch.float32
                and rope.cos_sin_cache.shape[-1] == HD
                and rope.rotary_dim == HD
                and not rope.is_neox_style
            ),
            "RoPE",
        ),
        (
            _norm_ok(
                attn.pre_qkv_proj_norm, weight=True, before=False, eps=1e-5, size=HID
            ),
            "pre_qkv_proj_norm",
        ),
        (
            isinstance(prev.post_ffn_norm, MuseSparkRMSNormWithInputScale)
            and _norm_ok(
                prev.post_ffn_norm, weight=True, before=True, eps=1e-8, size=HID
            ),
            "post_ffn_norm",
        ),
        (_gate_ok(prev.add_ffn), "add_ffn coefficients"),
        (
            al.kv_cache_dtype == "fp8_e4m3"
            and float(al._k_scale) == al._k_scale_float
            and float(al._v_scale) == al._v_scale_float == 1.0,
            "FP8 KV scales (v_scale must be 1.0)",
        ),
        (_plain_linear(moe.unpooler, (HID, PH)), "unpooler"),
    )
    for ok, why in checks:
        if not ok:
            return why
    return None


def _layer0_refusals(ly) -> list[str]:
    """Layer 0's tail + layer 1's attention in one launch."""
    r = []
    if (s := _attn_refusal(ly[1], ly[0])) is not None:
        r.append(f"layer 1: {s}")
    if not _post_expert_ok(ly[0].feed_forward):
        r.append("layer 0 post_expert_norm")
    ex = _experts(ly[0])
    if not (
        ex is not None
        and ex.w13_weight.dtype == ex.w2_weight.dtype == torch.bfloat16
        and ex.w2_weight.dim() == 3
        and tuple(ex.w2_weight.shape[:2]) == (NE, PH)
        and ex.w13_weight.stride(-1) == 1
        and ex.w2_weight.stride(-1) == 1
    ):
        r.append("layer 0 experts (BF16, w2 [256, 4096, I], unit inner stride)")
    return r


def deployment_refusals(lm, tp_size) -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return ["not ROCm"]
    from vllm.platforms.rocm import on_gfx950

    vc, model = lm.vllm_config, lm.model
    r = [] if on_gfx950() else ["not gfx950"]
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    if props.multi_processor_count < 256:
        r.append(f"{props.multi_processor_count} CUs")
    tc = vc.model_config.hf_text_config
    r += [
        f"config.{k}={getattr(tc, k, None)}"
        for k, v in _CONFIG.items()
        if not isinstance(getattr(tc, k, None), (int, float))
        or abs(getattr(tc, k) - v) > 1e-12 * max(1.0, v)
    ]
    par = vc.parallel_config
    if tp_size != 8:
        r.append(f"tensor_parallel_size={tp_size}")
    for name in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(par, name, 1) != 1:
            r.append(f"{name}={getattr(par, name)}")
    spec = vc.speculative_config
    if spec is None or spec.num_speculative_tokens != ROWS - 1:
        r.append("needs speculative decoding with 7 drafts")
    if vc.lora_config is not None:
        r.append("LoRA on")
    if (
        vc.cache_config.cache_dtype != "fp8_e4m3"
        or vc.model_config.dtype != torch.bfloat16
    ):
        r.append("needs --kv-cache-dtype fp8_e4m3 and bf16 activations")
    if current_platform.fp8_dtype() != torch.float8_e4m3fn:
        r.append("FP8 KV needs OCP e4m3")
    if model.ulysses_prefill:
        r.append("ulysses_prefill (copies the QKV / O weights)")
    if (
        model.residual_dtype != torch.float32
        or not model.fuse_across_layers
        or len(model.layers) != 62
    ):
        r.append("model structure")
    return r


# --------------------------------------------------------------------- units
class _St:
    """Between launches: the stream after the attention boundary, the rank's
    64 route rows, top-8 weights and ids."""

    __slots__ = ("stream", "out", "tw", "ids")

    def __init__(self, stream, out, tw, ids):
        self.stream, self.out, self.tw, self.ids = stream, out, tw, ids


def _moe_weights(layers, idx):
    w = {}
    for L in idx:
        ly = layers[L]
        moe, ex = ly.feed_forward, _experts(ly)
        w[L] = SimpleNamespace(
            w={
                "a_attn": ly.add_attn.alpha,
                "b_attn": ly.add_attn.beta,
                "pre_ffn_w": ly.pre_ffn_norm.weight,
                "pre_exp_w": moe.pre_expert_norm.weight,
                "ebias": moe.expert_bias,
            },
            Wp=moe.pooler.weight,
            Wr=moe.router.weight,
            route_scale=float(moe.route_scale),
            wexp={
                "w13": ex.w13_weight,
                "s13": ex.w13_weight_scale,
                "w2": ex.w2_weight,
                "s2": ex.w2_weight_scale,
            },
        )
    return w


def _attn_weights(layers, idx):
    w = {}
    for L in idx:
        ly, pv = layers[L], layers[L - 1]
        a = ly.self_attn
        w[L] = SimpleNamespace(
            wpn=pv.feed_forward.post_expert_norm.weight,
            Wu=pv.feed_forward.unpooler.weight,
            alpha=pv.add_ffn.alpha,
            beta=pv.add_ffn.beta,
            post_w=pv.post_ffn_norm.weight,
            post_eps=float(pv.post_ffn_norm.variance_epsilon),
            pre_w=a.pre_qkv_proj_norm.weight,
            pre_eps=float(a.pre_qkv_proj_norm.variance_epsilon),
            Wg=a.qkv_proj.weight,
            Wo=a.o_proj.weight,
            csc=a.rotary_emb.cos_sin_cache if a.rotary_emb is not None else None,
            swa=_attn_kind(a) == "swa",
            scale=float(a.attn.impl.scale),
            name=a.attn.layer_name,
            ks=float(a.attn._k_scale_float),
            vs=float(a.attn._v_scale_float),
        )
    return w


class _Full:
    """`run_full(L)`: (stream, y) of layer L -> layer L's MoE half and layer
    L+1's attention half in one launch -> (stream, y) of layer L+1."""

    def __init__(self, K, layers, dev, pws, rank):
        self.K, self.rank = K, rank
        self.ws = K.layer.FullWorkspace(dev, pws)
        self.branch = torch.empty(ROWS, HID, dtype=torch.bfloat16, device=dev)
        self.w = _attn_weights(layers, [L + 1 for L in FUSED])
        self.a = _moe_weights(layers, FUSED)

    def bytes(self):
        return _tensor_bytes(self.ws) + self.branch.numel() * 2 + self.ws.am.nbytes()

    def __call__(self, L, positions, s, y, ctx, compile_only=False):
        md, _, kv, slots = ctx
        w, a = self.w[L + 1], self.a[L]
        s_out = torch.empty(ROWS, HID, dtype=torch.float32, device=positions.device)
        y_out = torch.empty(ROWS, HID, dtype=torch.bfloat16, device=positions.device)
        self.K.layer.run_full(
            y, s, a.w, a.Wp, a.Wr, a.wexp, a.route_scale, w.Wu[:1024], w.wpn,
            w.alpha, w.beta, w.post_w, w.pre_w, w.Wg, s_out, kv, slots, positions,
            w.csc, md.block_table, md.seq_lens, w.Wo, y_out, self.branch, self.ws,
            swa=w.swa, scale=w.scale, post_eps=w.post_eps, pre_eps=w.pre_eps,
            kscale=w.ks, vscale=w.vs, drank=self.rank, compile_only=compile_only,
        )  # fmt: skip
        return s_out, y_out


class _L1:
    """`run_layer(1)`: layer 0's 64 route rows (BF16 route kernel) -> layer 0's
    all-reduce, finalize and unpooler -> layer 1's attention half, one launch.
    Own LayerWorkspace (a workspace never serves two builds); the route rows go
    to run_full's MoE buffers, unused between launches."""

    def __init__(self, K, layers, dev, full, pws, rank):
        self.K, self.rank = K, rank
        self.ws = K.layer.LayerWorkspace(dev, pws)
        for nm in L1_SHARED:
            setattr(self.ws, nm, getattr(full.ws, nm))
        self.branch = full.branch
        self.w = _attn_weights(layers, [1])
        self.ly0, self.ex = layers[0], _experts(layers[0])
        ni = self.ex.w2_weight.shape[2]  # the rank's intermediate columns
        assert full.ws.p1.numel() >= ROWS * TOPK * ni
        assert full.ws.mo.shape == (ROWS * TOPK, PH)
        self.inter = full.ws.p1.view(-1)[: ROWS * TOPK * ni].view(ROWS * TOPK, ni)
        self.mo = full.ws.mo
        self.bnd: Any = None  # the boundary P2P launches (fused_bnd_p2p)

    def routes(self, positions, x) -> _St:
        """Layer 0 as its forward runs it, up to the experts' per-route rows."""
        from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

        from ..model import norm_residual_then_norm

        ly, ex = self.ly0, self.ex
        attn_in = ly.self_attn.pre_qkv_proj_norm(x, out_dtype=ly.default_dtype)
        attn_out = ly.self_attn(positions=positions, hidden_states=attn_in)
        ffn_in, s0 = norm_residual_then_norm(
            MuseSparkResidualStream(
                stream=x,
                branch=attn_out,
                post_norm=ly.post_attn_norm,
                connection=ly.add_attn,
            ),
            ly.pre_ffn_norm,
            out_dtype=ly.default_dtype,
        )
        moe = ly.feed_forward
        if self.bnd is not None:
            h, tw, ids = self.bnd.run_pool_route(ly, ffn_in)
        else:
            logits = moe._router_logits(ffn_in)
            h = moe._pool(ffn_in)
            tw, ids = moe.moe_router.select_experts(
                hidden_states=h, router_logits=logits
            )
        self.K.routes.launch_gluon_bf16_moe_routes_decode_gfx950(
            h,
            ex.w13_weight,
            ex.w2_weight,
            ids,
            0,
            self.mo,
            inter=self.inter,
            stock_round=1,
        )
        return _St(s0, self.mo, tw, ids)

    def __call__(self, L, positions, st, ctx, compile_only=False):
        md, _, kv, slots = ctx
        w = self.w[1]
        s_out = torch.empty(ROWS, HID, dtype=torch.float32, device=positions.device)
        y = torch.empty(ROWS, HID, dtype=torch.bfloat16, device=positions.device)
        self.K.layer.run_layer(
            st.out.view(ROWS, TOPK, PH), w.wpn, st.tw, st.stream, w.Wu[:1024],
            self.branch, w.alpha, w.beta, w.post_w, w.pre_w, w.Wg, s_out, kv,
            slots, positions, w.csc, md.block_table, md.seq_lens, w.Wo, y, self.ws,
            swa=w.swa, scale=w.scale, post_eps=w.post_eps, pre_eps=w.pre_eps,
            kscale=w.ks, vscale=w.vs, drank=self.rank, compile_only=compile_only,
        )  # fmt: skip
        return s_out, y


# ------------------------------------------------------------------ the hook
class MuseSparkFusedLayers:
    """Duck-types MuseSparkMono for model.py: try_forward / poll_health /
    refresh_weights / close."""

    def __init__(self, lm, K, group, rank, dev):
        self.K, self.rank, self.dev, self.group = K, rank, dev, group
        self.layers = lm.model.layers
        self.max_model_len = lm.vllm_config.model_config.max_model_len
        from vllm import envs

        self.reduce_dtype = (
            torch.bfloat16
            if envs.VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE == "bf16"
            else torch.float32
        )
        self.attn_names = [
            self.layers[i].self_attn.attn.layer_name for i in range(1, 62)
        ]
        self.gdense_inv = _gdense_inverse(K).to(dev)
        kl = K.layer
        hb = kl.REC_END_BYTES  # health area + the fail-record range
        sz = _Sizing(hb)
        self._region_bytes(sz)  # the layer launches' workspace
        need = self._region_bytes(sz)  # + the layer-1 launch's own workspace
        self.pws = _Peer(need, group, hb)
        self.full = _Full(K, self.layers, dev, self.pws, rank)
        self.l1 = _L1(K, self.layers, dev, self.full, self.pws, rank)
        self.ghealth_view = self.pws.view(8, dev)
        self.repacked = 0
        self.fallbacks: set[str] = set()
        self.engaged = False
        self.steps = 0
        self.event = None
        self.host = torch.zeros(24, dtype=torch.int32).pin_memory()

    def _region_bytes(self, sizing):
        """Peer bytes of one workspace: AR#1, AR#2, the branch all-gather inbox
        and the P1 table."""
        kl = self.K.layer
        for n in (*kl.ar_region_dwords(), *kl.f_region_dwords()):
            sizing.alloc_dwords(n)
        sizing.alloc_dwords(kl.CD.Region.dwords(kl.BAG_KEYS, kl.BAG_NA))
        sizing.alloc_dwords(kl.P1_DWORDS)
        return (sizing.top + 4095) // 4096 * 4096

    def repack_weights(self):
        K, rank, n = self.K, self.rank, 0
        for L in FUSED:
            n += _repack(
                self.layers[L].feed_forward.pooler,
                lambda w: _pool_pack(K, w),
                lambda r: _pool_unpack(K, r),
            )
        for L in range(1, 62):
            n += _repack(
                self.layers[L].self_attn.qkv_proj,
                lambda w: K.slabs.repack_w(w, layout="gdense"),
                lambda r: _qkv_unpack(self.gdense_inv, r),
            )
            n += _repack(
                self.layers[L - 1].feed_forward.unpooler,
                lambda w: _unpool_pack(rank, w),
                lambda r: _unpool_unpack(rank, r),
            )
        self.repacked = n
        torch.accelerator.empty_cache()

    def refresh_weights(self, model):
        raise RuntimeError(
            "--monokernel (TP): weights reloaded after attach are not supported "
            "(the kernels' weight layouts are repacked in place)"
        )

    def moe_tail(self, Lp, st):
        """Stock all-reduce + post-expert finalize + unpooler of layer Lp on the
        route rows (as MuseSparkTopKWeightAndReduce.apply for < 256 tokens)."""
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe.post_expert_norm import (
            fused_post_expert_finalize,
        )

        moe = self.layers[Lp].feed_forward
        norm = moe.post_expert_norm
        rows = tensor_model_parallel_all_reduce(
            st.out.view(ROWS, TOPK, PH).to(self.reduce_dtype)
        )
        out = torch.empty(ROWS, PH, dtype=st.out.dtype, device=st.out.device)
        fused_post_expert_finalize(
            rows, norm.weight if norm.has_weight else None, st.tw,
            norm.variance_epsilon, norm.fused_gain_center,
            norm.applies_weight_before_norm, out,
        )  # fmt: skip
        branch, _ = moe.unpooler(out)
        return branch

    def stream_of(self, L, st):
        """The residual stream after layer L's MoE (stock tail)."""
        from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

        ly = self.layers[L]
        return MuseSparkResidualStream(
            stream=st.stream,
            branch=self.moe_tail(L, st),
            post_norm=ly.post_ffn_norm,
            connection=ly.add_ffn,
        )

    def _step_refusal(self, positions, x):
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )

        if not isinstance(x, torch.Tensor):
            return "input"
        if x.shape[0] != ROWS:
            return f"rows:{x.shape[0]}"
        if (
            positions.dtype != torch.int64
            or tuple(positions.shape) != (ROWS,)
            or not positions.is_contiguous()
        ):
            return "positions"
        fc = get_forward_context()
        if fc.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return f"cudagraph:{fc.cudagraph_runtime_mode.name}"
        mds = fc.attn_metadata
        if not isinstance(mds, dict) or not mds:
            return "attn-metadata"
        seen = set()
        for name in self.attn_names:
            md: Any = mds.get(name)
            if md is None:
                return "attn-metadata"
            if id(md) in seen:
                continue
            seen.add(id(md))
            dec = getattr(md, "decode_metadata", None)
            if (
                getattr(md, "num_prefills", None) != 0
                or getattr(md, "num_extends", None) != 0
                or dec is None
            ):
                return "not-decode"
            if dec.max_query_len != ROWS or md.num_decodes != 1:
                return f"decode {md.num_decodes} x {dec.max_query_len}"
            bt, sl = md.block_table, md.seq_lens
            if (
                bt.dtype != torch.int32
                or bt.dim() != 2
                or bt.stride(-1) != 1
                or sl.dtype != torch.int32
            ):
                return "block table / seq_lens layout"
        for L in range(1, 62):
            w = (self.l1 if L == 1 else self.full).w[L]
            _, al, kv, slots = get_attention_context(w.name)
            if slots is None or kv is None or kv.numel() == 0:
                return "no KV cache bound"
            bs = kv.shape[2] if kv.dim() == 4 else 0
            if not (
                al.kv_cache_dtype == "fp8_e4m3"
                and kv.dtype in (torch.uint8, torch.float8_e4m3fn)
                and bs in KV_BLOCKS
                and tuple(kv.shape[1:]) == (NKV, bs, 2 * HD)
                and tuple(kv.stride()[1:]) == (bs * 2 * HD, 2 * HD, 1)
            ):
                return f"KV cache {kv.dtype} {tuple(kv.shape)} {tuple(kv.stride())}"
            if self.max_model_len > MAX_KEYS_PER_BLOCK * bs:
                return f"max_model_len {self.max_model_len} > {MAX_KEYS_PER_BLOCK * bs}"
            if (
                slots.dtype != torch.int64
                or not slots.is_contiguous()
                or slots.numel() < ROWS
            ):
                return "slot mapping"
        return None

    def try_forward(self, model, positions, x, aux_hidden_states):
        """The residual stream after the last layer, or None for the stock loop."""
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )
        from vllm.models.muse_spark.common.layers import norm_then_gated_residual

        reason = self._step_refusal(positions, x)
        if reason is not None:
            if reason not in self.fallbacks:
                self.fallbacks.add(reason)
                logger.info("Muse Spark fused layers: stock step (%s)", reason)
            return None
        ly, aux = self.layers, model.aux_hidden_state_layers
        if not self.engaged:
            self.engaged = True
            logger.info("Muse Spark fused layers engaged: %d rows", ROWS)
        st = self.l1.routes(positions, x)
        s, y = self.l1(1, positions, st, get_attention_context(self.l1.w[1].name))
        if 1 in aux:
            aux_hidden_states.append(s)
        for L in FUSED:
            ctx = get_attention_context(self.full.w[L + 1].name)
            s, y = self.full(L, positions, s, y, ctx)
            if L + 1 in aux:
                aux_hidden_states.append(s)
        if self.l1.bnd is not None:
            return self._layer61_bnd(model, s, y, 62 in aux, aux_hidden_states)
        out = ly[61].after_attention(s, y)
        if 62 in aux:
            aux_hidden_states.append(norm_then_gated_residual(out))
        return out

    def _layer61_bnd(self, model, s, y, tap62, aux_hidden_states):
        """Layer 61 with the boundary P2P launches (pool + route; unpool +
        gated residual + final norm); the BF16 experts on the route kernels."""
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe.post_expert_norm import (
            fused_post_expert_finalize,
        )
        from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

        from ..model import norm_residual_then_norm
        from ..ops.fused_bnd_p2p import PrecomputedFinalOut

        ly, bnd, l1 = self.layers[61], self.l1.bnd, self.l1
        ffn_in, s61 = norm_residual_then_norm(
            MuseSparkResidualStream(
                stream=s, branch=y, post_norm=ly.post_attn_norm, connection=ly.add_attn
            ),
            ly.pre_ffn_norm,
            out_dtype=ly.default_dtype,
        )
        h, tw, ids = bnd.run_pool_route(ly, ffn_in, is_l61=True)
        ex = _experts(ly)
        self.K.routes.launch_gluon_bf16_moe_routes_decode_gfx950(
            h, ex.w13_weight, ex.w2_weight, ids, 0, l1.mo, inter=l1.inter, stock_round=1
        )
        rows = tensor_model_parallel_all_reduce(
            l1.mo.view(ROWS, TOPK, PH).to(self.reduce_dtype)
        )
        norm = ly.feed_forward.post_expert_norm
        fused_post_expert_finalize(
            rows, norm.weight if norm.has_weight else None, tw,
            norm.variance_epsilon, norm.fused_gain_center,
            norm.applies_weight_before_norm, bnd.l61_fin,
        )  # fmt: skip
        s62, final_out = bnd.run_l61_unpool_norm(ly, model.norm, bnd.l61_fin, s61)
        if tap62:
            aux_hidden_states.append(s62)
        return PrecomputedFinalOut(final_out)

    def attach_tail(self, lm):
        """The fused decode tail (verify, glue, HIP Markov) and the boundary
        P2P launches of layers 0 and 61; every check is rank-invariant."""
        from ..ops import fused_bnd_p2p as fb
        from ..ops import fused_decode_tail

        fused_decode_tail.enable(self.dev.index, self.pws.ptrs, self.pws.rank)
        ly, ex = self.layers, _experts(self.layers[61])
        why = [fb.check_bnd_layer_ok(ly[0])]
        why.append(
            fb.check_bnd_layer_ok(ly[61], need_epilogue=True, final_norm=lm.model.norm)
        )
        if not (
            ex is not None
            and ex.w13_weight.dtype == ex.w2_weight.dtype == torch.bfloat16
            and tuple(ex.w2_weight.shape[:2]) == (NE, PH)
            and ex.w2_weight.shape[2] == self.l1.inter.shape[1]
        ):
            why.append("layer 61 experts")
        if any(why):
            logger.info("Muse Spark decode tail: boundary P2P not used (%s)", why)
            return
        self.l1.bnd = fb.FusedBndP2P(self.group, self.rank, self.dev)
        self.l1.bnd.set_fail(self.pws.ptrs)
        logger.info("Muse Spark decode tail: boundary P2P layers 0 and 61 attached")

    def _health_sources(self):
        a = self.full.ws.am
        return [
            a.hlt[:8],
            a.lc[:1],
            self.full.ws.hlt[:8],
            self.full.ws.lc[:1],
            self.ghealth_view[:1],
        ]

    def poll_health(self):
        """Raise if a launch timed out; never waits for the device."""
        from .decoder import _HEALTH_CHECKS

        if torch.cuda.is_current_stream_capturing():
            return
        for check in _HEALTH_CHECKS.values():
            check()
        if not self.steps:
            n = len(_HEALTH_CHECKS)
            logger.info("Muse Spark fused layers: polling %d other health checks", n)
        self.steps += 1
        h = self.host
        if self.event is not None and self.event.query():
            self.event = None
            a_h, s_h, g_h = int(h[0]), int(h[9]), int(h[18])
            if a_h or s_h or g_h:
                raise RuntimeError(
                    f"Muse Spark fused layers: a launch timed out (rank {self.rank}; "
                    f"MoE health {a_h}, layer {s_h}, global {g_h:#x}); "
                    f"records: {self.records()}"
                )
        if self.event is None and self.steps % HEALTH_POLL_INTERVAL == 0:
            off = 0
            for t in self._health_sources():
                h[off : off + t.numel()].copy_(t, non_blocking=True)
                off += t.numel()
            self.event = torch.cuda.Event()
            self.event.record()

    def records(self):
        return {
            "moe": self.full.ws.ahealth(),
            "layer": self.full.ws.health(),
            "global": self.K.layer.global_health(self.pws),
            "layer1": self.l1.ws.health(),
        }

    def close(self):
        if self.l1.bnd is not None:
            self.l1.bnd.close()
        self.pws.close()


# -------------------------------------------------------------------- attach
def _attach_boundary_moe(lm, K) -> None:
    """Layers 0 and 61 (BF16 experts) at <= 16 tokens: two route kernels (each
    selected expert read once, SwiGLU in stage 1) instead of fill + fused_moe +
    act_and_mul + fused_moe; stock rounding points, fp32 accumulation. Any
    other call runs the stock apply (the `decode_routes` hook of
    MuseSparkTritonExperts). Checked against the stock kernels."""
    import inspect

    import triton.language as tl

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        invoke_fused_moe_triton_kernel,
        try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    bnd, sig = K.routes, inspect.signature(TritonExperts.apply)

    def routes(self, *args, **kw) -> bool:
        b = sig.bind(self, *args, **kw).arguments
        x, w1, w2, ids = b["hidden_states"], b["w1"], b["w2"], b["topk_ids"]
        if (
            x.shape[0] > bnd.MAX_TOKENS
            or b["expert_map"] is not None
            or b["apply_router_weight_on_input"]
            or b["activation"] != MoEActivation.SILU
            or not (x.dtype == w1.dtype == w2.dtype == torch.bfloat16)
            or ids.dtype != torch.int32
            or getattr(self, "_lora_context", None) is not None
            or self.defer_finalize
            or self._uses_post_gemm2_hook(x.shape[0])
            or not (x.is_contiguous() and ids.is_contiguous())
            or w1.stride(-1) != 1
            or w2.stride(-1) != 1
        ):
            return False
        M, topk = ids.shape
        cache3 = _resize_cache(b["workspace2"], (M, topk, w2.shape[1]))
        bnd.launch_gluon_bf16_moe_routes_decode_gfx950(
            x, w1, w2, ids, 0, cache3.view(M * topk, w2.shape[1]),
            inter=_resize_cache(b["workspace13"], (M * topk, w2.shape[2])),
            stock_round=1,
        )  # fmt: skip
        self._finalize_expert_output(cache3, b["output"], ids, b["expert_map"])
        return True

    def stock_routes(x, w1, w2, ids):
        """TritonExperts.apply's decode sequence up to the per-route rows."""
        M, topk = ids.shape
        cfg = try_get_optimal_moe_config(w1.size(), w2.size(), topk, None, M)
        sid, eid, ntp = _prepare_expert_assignment(ids, cfg, M, topk, w1.shape[0], None)
        kw: dict[str, Any] = dict(
            compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False,
            use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
            block_shape=None,
        )  # fmt: skip
        c1 = torch.empty(M, topk, w1.shape[1], dtype=x.dtype, device=x.device)
        c2 = torch.empty(M * topk, w2.shape[2], dtype=x.dtype, device=x.device)
        out = torch.empty(M, topk, w2.shape[1], dtype=x.dtype, device=x.device)
        invoke_fused_moe_triton_kernel(
            x, w1, c1, None, None, None, sid, eid, ntp, False, topk, cfg, **kw
        )
        torch.ops._C.silu_and_mul(c2, c1.view(-1, w1.shape[1]))
        invoke_fused_moe_triton_kernel(
            c2, w2, out, None, None, None, sid, eid, ntp, False, 1, cfg, **kw
        )
        return out.view(M * topk, -1)

    bad = []
    for L in (0, len(lm.model.layers) - 1):
        ex = _experts(lm.model.layers[L])
        fe = ex.quant_method.moe_kernel.fused_experts
        w1, w2 = ex.w13_weight, ex.w2_weight
        g = torch.Generator(device=w1.device).manual_seed(1234 + L)
        x = torch.randn(ROWS, w1.shape[2], device=w1.device, generator=g)
        x = x.to(torch.bfloat16)
        ids = torch.stack(
            [
                torch.randperm(w1.shape[0], device=w1.device, generator=g)[:TOPK]
                for _ in range(ROWS)
            ]
        )
        ids[1:4] = ids[0]  # experts shared across tokens (the leader path)
        ids = ids.to(torch.int32).contiguous()
        ref = stock_routes(x, w1, w2, ids)
        got = torch.empty_like(ref)
        bnd.launch_gluon_bf16_moe_routes_decode_gfx950(
            x, w1, w2, ids, 0, got, stock_round=1
        )
        torch.accelerator.synchronize()
        eq = (ref.view(torch.int16) == got.view(torch.int16)).float().mean().item()
        err = (ref.float() - got.float()).abs().max() / ref.float().pow(2).mean().sqrt()
        logger.info(
            "Muse Spark fused layers: layer %d BF16 route kernels vs stock: "
            "bit-equal %.3f %%, max|d|/rms %.2e",
            L,
            eq * 100,
            err.item(),
        )
        if not (eq > 0.95 and err.item() < 0.05):
            bad.append(f"layer {L}: bit-equal {eq:.4f}, max|d|/rms {err.item():.3g}")
        fe.decode_routes = routes
    from vllm.distributed import get_tp_group

    verdict = torch.tensor([0 if bad else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    if bad or int(verdict.item()) == 0:
        raise ValueError(
            "--monokernel: Muse Spark BF16 route kernels self-check failed: "
            + ("; ".join(bad) or "a peer rank failed")
        )
    torch.accelerator.empty_cache()


def attach(lm) -> None:
    """Attach the fused layers to `lm.model` (every TP rank; eager, after the
    weights are final, before the profile run and any CUDA-graph capture).
    A deployment any rank cannot run raises on every rank."""
    from vllm.distributed import get_tp_group

    from . import fused_layer_check as chk

    group = get_tp_group()
    reasons = deployment_refusals(lm, group.world_size)
    if not reasons:
        ly = lm.model.layers
        reasons = [f"layer {L}: {r}" for L in FUSED if (r := _moe_refusal(ly[L]))]
        reasons += [
            f"layer {L}: {r}"
            for L in range(2, 62)
            if (r := _attn_refusal(ly[L], ly[L - 1]))
        ]
        reasons += _layer0_refusals(ly)
    K = None
    if not reasons:
        try:
            K = _kernels()
        except ImportError as e:
            reasons.append(f"needs FlyDSL, Gluon and AITER's FlyDSL helpers ({e})")
    verdict = torch.tensor([0 if reasons else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if int(verdict.item()) == 0:
        raise ValueError(
            "--monokernel: Muse Spark cannot run the fused layers: "
            + ("; ".join(reasons) or "a peer rank refused the deployment")
        )
    assert K is not None
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    fl = MuseSparkFusedLayers(lm, K, group.cpu_group, group.rank_in_group, dev)
    fl.repack_weights()
    _attach_boundary_moe(lm, K)
    chk.compile_and_check(lm, fl)
    fl.attach_tail(lm)
    torch.accelerator.empty_cache()
    lm.model.mono = fl
    logger.info(
        "Muse Spark fused layers attached: layers 1-60 of 8-row verify steps as one "
        "FlyDSL launch a layer (FP8 KV); %.1f MB of "
        "weights repacked in place; "
        "workspace %d B, peer buffer %d B a rank",
        fl.repacked / 1e6,
        fl.full.bytes() + _tensor_bytes(fl.l1.ws),
        fl.pws.nbytes,
    )
