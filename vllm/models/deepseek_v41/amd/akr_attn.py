# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 attention input on amd_kernels (decode rows).

Routes:
- `dense_gemm`: the fused wq_a + wkv GEMM, and the indexer wq_b on the MXFP8
  input `norm_dual` writes (`gemm.prepare_mxfp8_linear` on the stock linears'
  preshuffled weights).
- `wq_b`: the attention wq_b on `norm_dual`'s MXFP8 rows.
- `norm_dual`: q and kv RMSNorm in one launch, q as MXFP8 that both wq_b
  linears take as it is (`norm.rmsnorm_dual_mxfp8`).
- `kv_score`: the compressor's kv_score GEMM and the indexer's weights_proj in
  one launch (`gemm.bf16_gemm_f32_bf16`). It keeps one split-K scratch per
  device: never two at once.
- `compressor`: pool, norm, RoPE, main-cache insert and the indexer key store
  of a kv-source layer in one launch (`attention.compressor_insert`).
- `rope_insert`: q RoPE + fp8 cast and the KV RoPE + fp8 SWA insert, for a
  plain per-tensor fp8 KV cache (`attention.rope_fp8_kv_insert`).
- `wq_b_rope`: the attention wq_b on `norm_dual`'s MXFP8 rows with the q RoPE +
  fp8 cast in its epilogue, then the KV RoPE + fp8 SWA insert
  (`attention.mxfp8_q_rope_fp8_kv_insert`); replaces `wq_b` + `rope_insert`
  where it serves. `norm_dual` then also writes the scales in the GEMM's
  shuffled layout, carried with its rows (`ShuffledScaleActivation`).

Every function returns None (or False) without any work done where the route
does not serve the call, and the caller runs the stock code.
"""

from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.models.deepseek_v41.amd.akr_routes import (
    ROUTES,
    decode_rows,
    linear_call,
    mxfp8_linear,
    prepared,
    quant_activation,
)

# the routes this module binds; `create` also serves akr_indexer's and akr_mla's
INPUT_ROUTES = (
    "rope_insert",
    "wq_b_rope",
    "norm_dual",
    "compressor",
    "kv_score",
    "dense_gemm",
    "wq_b",
)
_ROUTES = (*INPUT_ROUTES, "indexer", "sparse_mla", "wo_a", "wo_b")


@dataclass(slots=True)
class ShuffledScaleActivation(QuantizedActivation):
    """`norm_dual`'s MXFP8 rows that also carry their E8M0 scales in the
    shuffled layout route `wq_b_rope`'s GEMM reads
    (`[ceil(rows / 32) * 32, K / 32]`). Every other consumer takes it as the
    plain `QuantizedActivation` it is."""

    # keyword-only, so it can follow defaulted fields of QuantizedActivation
    scale_shuffled: torch.Tensor = field(kw_only=True)


class LayerState:
    """`DeepseekV41ROCMAiterMLAAttention.akr`: per-layer state of the attention
    routes (this module's, `akr_indexer`'s and `akr_mla`'s), bound at load."""

    def __init__(self, layer) -> None:
        self.rope_insert = (
            layer._plain_fp8_kv and not layer.use_pcp and ROUTES.on("rope_insert")
        )
        self.wq_b_rope_on = (
            layer._plain_fp8_kv and not layer.use_pcp and ROUTES.on("wq_b_rope")
        )
        self.wq_b_rope: Any = None  # the prepared handle, bound at load
        # both wq_b linears take MXFP8 input (decided on the first call)
        self.norm_dual: bool | None = None
        self.dense_gemm: Any = None  # fused wq_a + wkv
        self.wq_b: Any = None
        self.kv_score: torch.Tensor | None = None
        self.kv_score_n = 0
        self.indexer: Any = None  # akr_indexer
        self.sparse_mla = False  # akr_mla
        self.mla_caches_ok: bool | None = None
        self.wo_a: Any = None  # akr_mla
        self.wo_b: Any = None  # akr_mla
        self.wo_a_bf16: Any = None  # akr_mla: wo_a with bf16 output for wo_b
        self.ragged_fresh = False
        self.want_codes = False
        self.codes: QuantizedActivation | None = None


class CompressorState:
    """`DeepseekCompressor.akr` of a kv-source layer (route `compressor`)."""

    def __init__(self, layer) -> None:
        self.layer = layer
        self.wk: torch.Tensor | None = None


def create(layer) -> LayerState | None:
    """At the end of the attention layer's constructor."""
    if not any(ROUTES.on(r) for r in _ROUTES):
        return None
    comp, ind = layer.compressor, layer.indexer
    if (
        ROUTES.on("compressor")
        and comp is not None
        and ind is not None
        and ind.owns_k
        and ind.use_fp4_kv
        and getattr(ind.k_cache, "rocm_mxfp4", False)
        and layer._plain_fp8_kv
        and not layer.use_pcp
    ):
        comp.akr = CompressorState(layer)
    return LayerState(layer)


# ---------------------------------------------------------------- dense_gemm


def dense_gemm(layer, hidden: torch.Tensor) -> torch.Tensor | None:
    """The fused wq_a + wkv GEMM on the bf16 layer input. None where a seam
    attached the input's MXFP8 copy: the stock GEMM on those codes is faster
    than the entry on bf16 (which quantizes) at every row count."""
    from vllm.models.deepseek_v4.amd.model import mxfp8_input

    gemm = layer.akr.dense_gemm
    if gemm is None or mxfp8_input(hidden) is not None:
        return None
    return linear_call(gemm, hidden)


def indexer_wq_b(indexer, qr) -> torch.Tensor | None:
    """The indexer wq_b on `norm_dual`'s MXFP8 rows."""
    gemm = indexer.akr_dense_gemm
    if gemm is None or not isinstance(qr, QuantizedActivation):
        return None
    return linear_call(gemm, qr)


def wq_b(layer, qr) -> torch.Tensor | None:
    """The attention wq_b on `norm_dual`'s MXFP8 rows, where the entry beats
    AITER's GEMM on the same codes."""
    gemm = layer.akr.wq_b
    if gemm is None or not isinstance(qr, QuantizedActivation):
        return None
    return linear_call(gemm, qr)


# ---------------------------------------------------------------- norm_dual


def norm_dual(layer, qr_kv: torch.Tensor):
    """(MXFP8 qr, bf16 kv) or None."""
    from amd_kernels.norm import rmsnorm_dual_mxfp8, rmsnorm_dual_mxfp8_blocker

    st = layer.akr
    if st.norm_dual is None:
        linears = [layer.wq_b] + ([layer.indexer.wq_b] if layer.indexer else [])
        st.norm_dual = ROUTES.on("norm_dual") and all(
            takes_rocm_mxfp8_input(lin) for lin in linears
        )
    m = qr_kv.shape[0]
    if (
        not st.norm_dual
        or qr_kv.dim() != 2
        or qr_kv.dtype != torch.bfloat16
        or qr_kv.stride(1) != 1
        or not decode_rows(m)
    ):
        return None
    qr, kv = qr_kv.split([layer.q_lora_rank, layer.head_dim], dim=-1)
    args = (qr, kv, layer.q_norm.weight.data, layer.kv_norm.weight.data, layer.eps)
    if not covered("rmsnorm_dual_mxfp8", rmsnorm_dual_mxfp8_blocker(*args)):
        return None
    # The scales as the first rows of a buffer with a multiple of 32 rows, which
    # the wq_b entry moves to its layout in one launch.
    padded = (m + 31) // 32 * 32
    scale = torch.empty(
        (padded, layer.q_lora_rank // 32), dtype=torch.uint8, device=qr_kv.device
    )[:m]
    kw = {}
    if st.wq_b_rope is not None:
        # route `wq_b_rope` reads the scales in its GEMM's shuffled layout
        kw["scale_shuffled"] = torch.empty(
            (padded, layer.q_lora_rank // 32), dtype=torch.uint8, device=qr_kv.device
        )
    codes, scale, kv_out = rmsnorm_dual_mxfp8(*args, scale=scale, **kw)
    qr = quant_activation(codes, scale, qr_kv.dtype)
    if kw:
        qr = ShuffledScaleActivation(
            codes, scale, qr.orig_dtype, qr.orig_shape, qr.quant_key, **kw
        )
    return qr, kv_out


# ---------------------------------------------------------------- kv_score


def kv_score_serves(layer, hidden: torch.Tensor) -> bool:
    from amd_kernels.gemm import bf16_gemm_f32_bf16_blocker

    st = layer.akr
    m = hidden.shape[0]
    if (
        st.kv_score is None
        or hidden.dim() != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not decode_rows(m)
    ):
        return False
    weights = _weights_out(layer, m, "meta")
    reason = bf16_gemm_f32_bf16_blocker(hidden, st.kv_score, None, weights)
    return covered("bf16_gemm_f32_bf16", reason)


def kv_score_weights(
    layer, hidden: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """fp32 `[kv | score]` (None for a layer without a compressor) and the
    indexer's bf16 weights_proj output, in one launch (`kv_score_serves`)."""
    from amd_kernels.gemm import bf16_gemm_f32_bf16

    st = layer.akr
    m = hidden.shape[0]
    kv_score = (
        torch.empty(m, st.kv_score_n, dtype=torch.float32, device=hidden.device)
        if st.kv_score_n
        else None
    )
    weights = _weights_out(layer, m, hidden.device)
    bf16_gemm_f32_bf16(hidden, st.kv_score, kv_score, weights)
    return kv_score, weights


def _weights_out(layer, m: int, device) -> torch.Tensor:
    n = layer.indexer.weights_proj.weight.shape[0]
    return torch.empty(m, n, dtype=torch.bfloat16, device=device)


# ---------------------------------------------------------------- compressor


def compress_insert(compressor, kv_score, positions, md) -> bool:
    """Everything after the compressor GEMM of a kv-source layer in one launch;
    True if it ran."""
    from amd_kernels.attention import compressor_insert, compressor_insert_blocker

    st = compressor.akr
    layer = st.layer
    indexer = layer.indexer
    n = kv_score.shape[0]
    if st.wk is None or not decode_rows(n):
        return False
    main_md = md[compressor.k_cache_prefix]
    idx_md = md[indexer.k_cache.prefix]
    if compressor.compress_ratio == 2:
        state_md = md[compressor.state_cache.prefix]
        ring, ring_slots = compressor.state_cache.kv_cache, state_md.slot_mapping
        query_start_loc = state_md.query_start_loc
        token_to_req = state_md.token_to_req_indices
    else:
        ring, ring_slots = None, main_md.slot_mapping
        query_start_loc = token_to_req = None
    # padded rows past the slot mappings carry no group boundary
    n = min(n, main_md.slot_mapping.numel(), idx_md.slot_mapping.numel())
    n = min(n, ring_slots.numel())
    main_slots, idx_slots = main_md.slot_mapping[:n], idx_md.slot_mapping[:n]
    if any(
        t.dtype != torch.int64 or not t.is_contiguous()
        for t in (positions, ring_slots, main_slots, idx_slots)
    ):
        return False
    args = (
        kv_score[:n],
        positions[:n],
        ring,
        ring_slots[:n],
        query_start_loc,
        None if token_to_req is None else token_to_req[:n],
        compressor.norm.weight.data,
        compressor.rms_norm_eps,
        layer.kv_cache,
        main_slots,
        layer.rotary_emb.cos_sin_cache,
        layer._flashinfer_fp8_kv_scale,
        st.wk,
        indexer.k_norm.weight.data,
        indexer.k_norm.variance_epsilon,
        indexer.k_cache.kv_cache,
        idx_slots,
        layer.indexer_rotary_emb.cos_sin_cache,
        compressor.compress_ratio,
    )
    if not covered("compressor_insert", compressor_insert_blocker(*args)):
        return False
    compressor_insert(*args)
    return True


# ---------------------------------------------------------------- rope_insert


def rope_insert(layer, q, kv, positions, attn_metadata) -> torch.Tensor | None:
    """fp8 q `[T, H, D]`, having inserted the fp8 KV rows; None for the stock
    kernel."""
    from amd_kernels.attention import rope_fp8_kv_insert, rope_fp8_kv_insert_blocker

    if not layer.akr.rope_insert or not decode_rows(q.shape[0]):
        return None
    swa_md = attn_metadata.get(layer.swa_cache_layer.prefix)
    cache = layer.swa_cache_layer.kv_cache
    if (
        swa_md is None
        or cache.dtype != torch.float8_e4m3fn
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or not kv.is_contiguous()
        or swa_md.slot_mapping.numel() < q.shape[0]
        or swa_md.slot_mapping.dtype != torch.int64
    ):
        return None
    q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    args = (
        q,
        kv,
        q_fp8,
        cache,
        swa_md.slot_mapping,
        positions,
        layer.rotary_emb.cos_sin_cache,
        layer._flashinfer_fp8_kv_scale,
        layer._flashinfer_fp8_q_scale_inv,
    )
    if not covered("rope_fp8_kv_insert", rope_fp8_kv_insert_blocker(*args)):
        return None
    rope_fp8_kv_insert(*args)
    return q_fp8


# ---------------------------------------------------------------- wq_b_rope


def wq_b_rope_insert(layer, qr, kv, positions, attn_metadata) -> torch.Tensor | None:
    """fp8 q `[T, H, D]` from `norm_dual`'s MXFP8 rows, having inserted the fp8
    KV rows; None for the stock wq_b + `_fused_qnorm_rope_kv_insert`."""
    handle = layer.akr.wq_b_rope
    if (
        handle is None
        or not isinstance(qr, ShuffledScaleActivation)
        or not decode_rows(qr.data.shape[0])
    ):
        return None
    m = qr.data.shape[0]
    swa_md = attn_metadata.get(layer.swa_cache_layer.prefix)
    cache = layer.swa_cache_layer.kv_cache
    if (
        swa_md is None
        or cache.dtype != torch.float8_e4m3fn
        or not kv.is_contiguous()
        or swa_md.slot_mapping.numel() < m
        or swa_md.slot_mapping.dtype != torch.int64
    ):
        return None
    q_fp8 = torch.empty(
        (m, layer.n_local_heads, layer.head_dim),
        dtype=torch.float8_e4m3fn,
        device=kv.device,
    )
    args = (
        qr.data,
        qr.scale_shuffled,
        kv,
        q_fp8,
        cache,
        swa_md.slot_mapping,
        positions,
        layer.rotary_emb.cos_sin_cache,
        layer._flashinfer_fp8_kv_scale,
        layer._flashinfer_fp8_q_scale_inv,
    )
    if not covered("mxfp8_q_rope_fp8_kv_insert", handle.blocker(*args)):
        return None
    handle(*args)
    return q_fp8


# ---------------------------------------------------------------- load


def post_load(model, draft: bool) -> None:
    from amd_kernels.attention import compressor_shuffle_wk
    from amd_kernels.gemm import (
        bf16_gemm_f32_bf16_shapes,
        bf16_gemm_f32_bf16_shuffle_weight,
    )
    from amd_kernels.norm import warmup_rmsnorm_dual_mxfp8

    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    layers: list[Any] = [
        m
        for m in model.modules()
        if isinstance(m, DeepseekV41ROCMAiterMLAAttention) and m.akr is not None
    ]
    for layer in layers:
        st, ind, comp = layer.akr, layer.indexer, layer.compressor
        if ROUTES.on("wq_b"):
            refill_derived(st, "wq_b", prepared("wq_b", mxfp8_linear(layer.wq_b)))
        if st.wq_b_rope_on:
            refill_derived(
                st, "wq_b_rope", prepared("wq_b_rope", _prepare_wq_b_rope(layer))
            )
        if ROUTES.on("dense_gemm"):
            refill_derived(
                st,
                "dense_gemm",
                prepared("dense_gemm", mxfp8_linear(layer.fused_wqa_wkv)),
            )
            if ind is not None:
                refill_derived(
                    ind,
                    "akr_dense_gemm",
                    prepared("dense_gemm", mxfp8_linear(ind.wq_b)),
                )
        if ROUTES.on("kv_score") and ind is not None and not layer.use_pcp:
            comp_mod = (
                None
                if comp is None
                else getattr(comp.fused_wkv_wgate, "base_layer", comp.fused_wkv_wgate)
            )
            wb_mod = getattr(ind.weights_proj, "base_layer", ind.weights_proj)
            wkv = None if comp_mod is None else comp_mod.weight.data
            wb = wb_mod.weight.data
            if (
                (wb.shape[1], wb.shape[0]) in bf16_gemm_f32_bf16_shapes()
                and wb.dtype == torch.bfloat16
                and (wkv is None or wkv.dtype == wb.dtype)
            ):
                # kv_score (fp32 columns) and weights_proj (bf16) as one weight
                refill_derived(
                    st, "kv_score", bf16_gemm_f32_bf16_shuffle_weight(wkv, wb)
                )
                st.kv_score_n = 0 if wkv is None else wkv.shape[0]
        if comp is not None and comp.akr is not None:
            wk_mod = getattr(ind.wk, "base_layer", ind.wk)
            refill_derived(comp.akr, "wk", compressor_shuffle_wk(wk_mod.weight.data))
    if layers and ROUTES.on("norm_dual"):
        layer = layers[0]
        # the variant that also writes route `wq_b_rope`'s shuffled scales
        shuffled = any(lay.akr.wq_b_rope is not None for lay in layers)
        warmup_rmsnorm_dual_mxfp8(
            layer.q_lora_rank,
            layer.head_dim,
            layer.q_norm.weight.device,
            **({"shuffled": True} if shuffled else {}),
        )


def _prepare_wq_b_rope(layer) -> Any:
    """`attention.prepare_mxfp8_q_rope_fp8_kv_insert` on the stock wq_b's
    MXFP8 weight (its preshuffled weight as is): the handle or the reason."""
    from vllm.models.deepseek_v41.amd.akr_routes import stock_mxfp8

    try:
        from amd_kernels.attention import prepare_mxfp8_q_rope_fp8_kv_insert
    except ImportError:
        return "amd_kernels has no mxfp8_q_rope_fp8_kv_insert"
    stock = stock_mxfp8(layer.wq_b)
    if stock is None:
        return "wq_b is not a ROCm MXFP8 linear"
    w, scale, shuffled = stock
    return prepare_mxfp8_q_rope_fp8_kv_insert(
        w,
        scale,
        heads=layer.n_local_heads,
        rotary_dim=layer.rotary_emb.cos_sin_cache.shape[1],
        weight_preshuffled=shuffled,
    )
